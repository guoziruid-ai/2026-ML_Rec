from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from movie_ncf.data import (
    FeatureProcessor,
    attach_metadata,
    load_raw_data,
    make_dataset,
    per_user_temporal_split,
    split_diagnostics,
)
from movie_ncf.model import HybridNeuMF
from movie_ncf.trainer import Trainer
from movie_ncf.utils import choose_device, configure_torch_threads, set_seed
from movie_ncf.hcf_mfgb import (
    HCFMetaFeatureBuilder,
    assign_temporal_folds,
    fit_svdpp,
    predict_svdpp,
)


def read_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def train_ncf_predict(
    train_frame: pd.DataFrame,
    target_frame: pd.DataFrame,
    users_meta: pd.DataFrame,
    items_meta: pd.DataFrame,
    cfg: dict,
    device: torch.device,
    seed: int,
) -> np.ndarray:
    """Train an EXP062-style MF+Residual model without LOO target leakage.

    Historical aggregates are handled by the causal meta-feature builder. The
    NCF branch therefore uses history_mode=none; it retains user/item IDs,
    demographics, item genres/year embeddings and day context.
    """
    if train_frame.empty:
        raise ValueError("NCF requires a non-empty training prefix")
    set_seed(seed)
    preprocessing = {"history_mode": "none"}
    processor = FeatureProcessor(preprocessing).fit(train_frame, users_meta, items_meta)
    train_ds = make_dataset(train_frame, processor, training=True)
    target_ds = make_dataset(target_frame.drop(columns=["rating"], errors="ignore"), processor)

    ncf_cfg = cfg["ncf"]
    train_loader = DataLoader(
        train_ds,
        batch_size=int(ncf_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(ncf_cfg.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )
    target_loader = DataLoader(
        target_ds,
        batch_size=int(ncf_cfg["eval_batch_size"]),
        shuffle=False,
        num_workers=int(ncf_cfg.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )

    model_cfg = dict(ncf_cfg["model"])
    model_cfg["hidden_dims"] = tuple(model_cfg["hidden_dims"])
    model_cfg["preprocessing"] = preprocessing
    model_cfg["global_mean"] = float(train_frame["rating"].mean())
    model = HybridNeuMF(processor.cardinalities, **model_cfg)
    trainer = Trainer(
        model,
        device,
        learning_rate=float(ncf_cfg["learning_rate"]),
        weight_decay=float(ncf_cfg.get("weight_decay", 1e-5)),
        grad_clip=float(ncf_cfg.get("grad_clip", 5.0)),
        embedding_l2=float(ncf_cfg.get("embedding_l2", 0.05)),
        bias_l2=float(ncf_cfg.get("bias_l2", 0.0)),
    )
    print(
        f"    NCF prefix rows={len(train_frame):,}, target rows={len(target_frame):,}, "
        f"parameters={sum(p.numel() for p in model.parameters()):,}"
    )
    trainer.fit_fixed_epochs(train_loader, int(ncf_cfg["epochs"]))
    prediction = trainer.predict(target_loader)
    del trainer, model, processor, train_ds, target_ds, train_loader, target_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return prediction.astype(np.float32)


def train_svdpp_predict(
    train_frame: pd.DataFrame,
    target_frame: pd.DataFrame,
    users_meta: pd.DataFrame,
    items_meta: pd.DataFrame,
    cfg: dict,
    device: torch.device,
    seed: int,
) -> np.ndarray:
    svd_cfg = cfg["svdpp"]
    fitted = fit_svdpp(
        train_frame=train_frame,
        users_meta=users_meta,
        items_meta=items_meta,
        device=device,
        factors=int(svd_cfg["factors"]),
        epochs=int(svd_cfg["epochs"]),
        learning_rate=float(svd_cfg["learning_rate"]),
        regularization=float(svd_cfg["regularization"]),
        seed=seed,
        log_every=int(svd_cfg.get("log_every", 5)),
    )
    prediction = predict_svdpp(
        fitted,
        target_frame,
        batch_size=int(svd_cfg.get("predict_batch_size", 32768)),
    )
    del fitted
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return prediction.astype(np.float32)


def make_temporal_meta_train(
    frame: pd.DataFrame,
    users_meta: pd.DataFrame,
    items_meta: pd.DataFrame,
    feature_builder: HCFMetaFeatureBuilder,
    cfg: dict,
    device: torch.device,
    seed: int,
):
    """Create temporal out-of-fold predictions on the latest 1/K block.

    The meta learner is trained only on rows whose NCF/SVD++ predictions were
    produced by models fitted on earlier user-day folds. This is deliberately
    a rolling-origin holdout rather than random K-fold CV.
    """
    n_folds = int(cfg["stacking"]["oof_folds"])
    folds = assign_temporal_folds(frame.reset_index(drop=True), n_folds=n_folds)
    target_fold = n_folds - 1
    prefix = frame.loc[folds < target_fold].reset_index(drop=True)
    target = frame.loc[folds == target_fold].reset_index(drop=True)
    if prefix.empty or target.empty:
        raise RuntimeError(
            f"Temporal OOF split is empty: prefix={len(prefix)}, target={len(target)}. "
            "Check day granularity or reduce stacking.oof_folds."
        )
    if target["id"].isin(prefix["id"]).any():
        raise AssertionError("Temporal OOF train/target IDs overlap")
    boundary = pd.concat(
        [
            prefix.groupby("user_id")["day"].max().rename("prefix_max"),
            target.groupby("user_id")["day"].min().rename("target_min"),
        ],
        axis=1,
    ).dropna()
    violations = int((boundary["prefix_max"] >= boundary["target_min"]).sum())
    if violations:
        raise AssertionError(
            f"Temporal OOF has {violations} same-day or reversed user boundaries"
        )

    print(
        f"Temporal OOF: prefix={len(prefix):,}, meta_train={len(target):,}, "
        f"coverage={len(target)/len(frame):.1%}, folds={n_folds}"
    )
    ncf_pred = train_ncf_predict(
        prefix, target, users_meta, items_meta, cfg, device, seed + 101
    )
    svdpp_pred = train_svdpp_predict(
        prefix, target, users_meta, items_meta, cfg, device, seed + 202
    )
    X = feature_builder.transform(
        prefix, target, ncf_pred, svdpp_pred,
        alpha=float(cfg["features"].get("genre_smoothing_alpha", 20.0)),
        user_bias_reg=float(cfg["features"].get("user_bias_reg", 25.0)),
        item_bias_reg=float(cfg["features"].get("item_bias_reg", 25.0)),
    )
    y = target["rating"].to_numpy(np.float32)
    ids = target["id"].to_numpy()
    return X, y, ids, {
        "prefix_rows": int(len(prefix)),
        "meta_train_rows": int(len(target)),
        "coverage": float(len(target) / len(frame)),
        "prefix_max_day": int(prefix["day"].max()),
        "target_min_day": int(target["day"].min()),
    }


def make_validation_features(
    fit_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    users_meta: pd.DataFrame,
    items_meta: pd.DataFrame,
    feature_builder: HCFMetaFeatureBuilder,
    cfg: dict,
    device: torch.device,
    seed: int,
):
    print(
        f"Fit final validation base models: fit={len(fit_frame):,}, "
        f"validation={len(val_frame):,}"
    )
    ncf_pred = train_ncf_predict(
        fit_frame, val_frame, users_meta, items_meta, cfg, device, seed + 303
    )
    svdpp_pred = train_svdpp_predict(
        fit_frame, val_frame, users_meta, items_meta, cfg, device, seed + 404
    )
    X_val = feature_builder.transform(
        fit_frame, val_frame, ncf_pred, svdpp_pred,
        alpha=float(cfg["features"].get("genre_smoothing_alpha", 20.0)),
        user_bias_reg=float(cfg["features"].get("user_bias_reg", 25.0)),
        item_bias_reg=float(cfg["features"].get("item_bias_reg", 25.0)),
    )
    return X_val, ncf_pred, svdpp_pred


def make_xgb(cfg: dict, n_estimators: int | None = None, early_stopping: bool = True):
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise RuntimeError(
            "xgboost is required. Install with: pip install -r requirements_hcf_mfgb.txt"
        ) from exc
    meta = cfg["meta"]
    kwargs = dict(
        objective="reg:squarederror",
        n_estimators=int(n_estimators or meta["n_estimators"]),
        max_depth=int(meta["max_depth"]),
        learning_rate=float(meta["learning_rate"]),
        subsample=float(meta["subsample"]),
        colsample_bytree=float(meta["colsample_bytree"]),
        min_child_weight=float(meta.get("min_child_weight", 10.0)),
        reg_lambda=float(meta.get("reg_lambda", 5.0)),
        reg_alpha=float(meta.get("reg_alpha", 0.0)),
        max_bin=int(meta.get("max_bin", 256)),
        tree_method="hist",
        n_jobs=int(meta.get("n_jobs", 4)),
        random_state=int(cfg["seed"]),
        eval_metric="rmse",
    )
    if early_stopping:
        kwargs["early_stopping_rounds"] = int(meta.get("early_stopping_rounds", 50))
    return XGBRegressor(**kwargs)


def train_meta_model(X_train, y_train, cfg, X_val=None, y_val=None, n_estimators=None):
    model = make_xgb(cfg, n_estimators=n_estimators, early_stopping=X_val is not None)
    if X_val is not None:
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=int(cfg["meta"].get("verbose", 50)),
        )
    else:
        model.fit(X_train, y_train, verbose=int(cfg["meta"].get("verbose", 50)))
    return model


def save_feature_importance(model, feature_names, path: Path):
    values = getattr(model, "feature_importances_", np.zeros(len(feature_names)))
    report = pd.DataFrame({"feature": feature_names, "importance": values})
    report = report.sort_values("importance", ascending=False)
    report.to_csv(path, index=False)
    return report


def run_validate(cfg: dict, device: torch.device):
    raw = load_raw_data(cfg["paths"]["data_dir"])
    all_train = attach_metadata(raw["train"], raw["users"], raw["items"])
    fit_frame, val_frame = per_user_temporal_split(
        all_train,
        val_ratio=float(cfg["split"]["val_ratio"]),
        seed=int(cfg["split"]["seed"]),
    )
    diagnostics = split_diagnostics(fit_frame, val_frame)
    print("Split summary:", json.dumps(diagnostics, ensure_ascii=False))

    out_dir = Path(cfg["paths"]["outputs_dir"])
    art_dir = Path(cfg["paths"]["artifacts_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    feature_builder = HCFMetaFeatureBuilder(
        raw["users"], raw["items"],
        n_clusters=int(cfg["features"]["n_clusters"]),
        seed=int(cfg["seed"]),
    )
    X_train, y_train, oof_ids, oof_info = make_temporal_meta_train(
        fit_frame, raw["users"], raw["items"], feature_builder,
        cfg, device, int(cfg["seed"]),
    )
    X_val, ncf_val, svdpp_val = make_validation_features(
        fit_frame, val_frame, raw["users"], raw["items"], feature_builder,
        cfg, device, int(cfg["seed"]),
    )
    y_val = val_frame["rating"].to_numpy(np.float32)

    print(f"Meta features: train={X_train.shape}, validation={X_val.shape}")
    # Residual stacking: XGBoost learns the correction to the simple two-model
    # mean, rather than relearning the full rating scale from scratch.
    y_train_residual = y_train - X_train["base_prediction_mean"].to_numpy(np.float32)
    y_val_residual = y_val - X_val["base_prediction_mean"].to_numpy(np.float32)
    model = train_meta_model(X_train, y_train_residual, cfg, X_val, y_val_residual)
    residual_correction = model.predict(X_val)
    pred = np.clip(X_val["base_prediction_mean"].to_numpy() + residual_correction, 1.0, 5.0)
    ncf_rmse, svdpp_rmse = rmse(y_val, ncf_val), rmse(y_val, svdpp_val)
    mean_blend_rmse = rmse(y_val, X_val["base_prediction_mean"].to_numpy())
    meta_rmse, meta_mae = rmse(y_val, pred), mae(y_val, pred)

    pd.DataFrame({
        "id": val_frame["id"].to_numpy(),
        "rating_true": y_val,
        "rating_pred": pred,
    }).to_csv(out_dir / "hcf_mfgb_val_predictions.csv", index=False)
    pd.DataFrame({
        "id": val_frame["id"].to_numpy(),
        "rating_pred": ncf_val,
    }).to_csv(out_dir / "ncf_base_val_predictions.csv", index=False)
    pd.DataFrame({
        "id": val_frame["id"].to_numpy(),
        "rating_pred": svdpp_val,
    }).to_csv(out_dir / "svdpp_base_val_predictions.csv", index=False)
    pd.DataFrame({
        "id": oof_ids,
        "rating_true": y_train,
    }).to_csv(out_dir / "hcf_mfgb_oof_index.csv", index=False)
    oof_base = X_train[[
        "ncf_prediction", "svdpp_prediction", "base_prediction_mean",
        "base_prediction_gap",
    ]].copy()
    oof_base.insert(0, "id", oof_ids)
    oof_base.to_csv(out_dir / "hcf_mfgb_oof_base_predictions.csv", index=False)

    model.save_model(str(art_dir / "hcf_mfgb_xgb_validation.json"))
    importance = save_feature_importance(
        model, X_train.columns.tolist(), out_dir / "hcf_mfgb_feature_importance.csv"
    )
    best_iteration = int(getattr(model, "best_iteration", cfg["meta"]["n_estimators"] - 1))
    reference_rmse = cfg["features"].get("reference_exp062_rmse")
    metrics = {
        "experiment": "exp080_hcf_mfgb",
        "model": "HCF-MFGB-NCF",
        "validation_rmse": meta_rmse,
        "validation_mae": meta_mae,
        "reference_exp062_rmse": reference_rmse,
        "gain_vs_exp062": (
            float(reference_rmse - meta_rmse) if reference_rmse is not None else None
        ),
        "improvement_pct_vs_exp062": (
            float((reference_rmse - meta_rmse) / reference_rmse * 100.0)
            if reference_rmse is not None else None
        ),
        "ncf_validation_rmse": ncf_rmse,
        "svdpp_validation_rmse": svdpp_rmse,
        "simple_mean_blend_validation_rmse": mean_blend_rmse,
        "best_iteration": best_iteration,
        "n_meta_train_rows": int(len(y_train)),
        "n_validation_rows": int(len(y_val)),
        "n_features": int(X_train.shape[1]),
        "oof": oof_info,
        "device": str(device),
        "base_models": {
            "ncf_architecture": cfg["ncf"]["model"]["architecture"],
            "ncf_epochs": int(cfg["ncf"]["epochs"]),
            "svdpp_factors": int(cfg["svdpp"]["factors"]),
            "svdpp_epochs": int(cfg["svdpp"]["epochs"]),
            "svdpp_regularization": float(cfg["svdpp"]["regularization"]),
        },
        "top_features": importance.head(20).to_dict(orient="records"),
    }
    (out_dir / "hcf_mfgb_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n===== HCF-MFGB Validation =====")
    print(f"NCF base RMSE : {ncf_rmse:.6f}")
    print(f"SVD++ RMSE    : {svdpp_rmse:.6f}")
    print(f"Mean blend    : {mean_blend_rmse:.6f}")
    print(f"HCF-MFGB RMSE : {meta_rmse:.6f}")
    print(f"HCF-MFGB MAE  : {meta_mae:.6f}")
    print(f"Best XGB iter : {best_iteration}")
    print(f"Metrics       : {out_dir / 'hcf_mfgb_metrics.json'}")
    print(f"Top features  : {out_dir / 'hcf_mfgb_feature_importance.csv'}")


def run_full(cfg: dict, device: torch.device):
    raw = load_raw_data(cfg["paths"]["data_dir"])
    full_train = attach_metadata(raw["train"], raw["users"], raw["items"])
    test_frame = attach_metadata(raw["test"], raw["users"], raw["items"])
    out_dir = Path(cfg["paths"]["outputs_dir"])
    art_dir = Path(cfg["paths"]["artifacts_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    feature_builder = HCFMetaFeatureBuilder(
        raw["users"], raw["items"],
        n_clusters=int(cfg["features"]["n_clusters"]),
        seed=int(cfg["seed"]),
    )
    X_train, y_train, oof_ids, oof_info = make_temporal_meta_train(
        full_train, raw["users"], raw["items"], feature_builder,
        cfg, device, int(cfg["seed"]) + 1000,
    )

    print("Fit full-data base models for test inference")
    ncf_test = train_ncf_predict(
        full_train, test_frame, raw["users"], raw["items"], cfg, device,
        int(cfg["seed"]) + 1303,
    )
    svdpp_test = train_svdpp_predict(
        full_train, test_frame, raw["users"], raw["items"], cfg, device,
        int(cfg["seed"]) + 1404,
    )
    X_test = feature_builder.transform(
        full_train, test_frame, ncf_test, svdpp_test,
        alpha=float(cfg["features"].get("genre_smoothing_alpha", 20.0)),
        user_bias_reg=float(cfg["features"].get("user_bias_reg", 25.0)),
        item_bias_reg=float(cfg["features"].get("item_bias_reg", 25.0)),
    )

    validation_metrics_path = out_dir / "hcf_mfgb_metrics.json"
    if validation_metrics_path.exists():
        val_metrics = json.loads(validation_metrics_path.read_text(encoding="utf-8"))
        n_estimators = max(1, int(val_metrics.get("best_iteration", cfg["meta"]["n_estimators"] - 1)) + 1)
    else:
        n_estimators = int(cfg["meta"]["n_estimators"])
    y_train_residual = y_train - X_train["base_prediction_mean"].to_numpy(np.float32)
    oof_base = X_train[[
        "ncf_prediction", "svdpp_prediction", "base_prediction_mean",
        "base_prediction_gap",
    ]].copy()
    oof_base.insert(0, "id", oof_ids)
    oof_base.to_csv(out_dir / "hcf_mfgb_full_oof_base_predictions.csv", index=False)
    model = train_meta_model(
        X_train, y_train_residual, cfg, n_estimators=n_estimators
    )
    residual_correction = model.predict(X_test)
    prediction = np.clip(
        X_test["base_prediction_mean"].to_numpy() + residual_correction, 1.0, 5.0
    )

    pd.DataFrame({
        "id": test_frame["id"].to_numpy(),
        "rating_pred": ncf_test,
    }).to_csv(out_dir / "ncf_base_test_predictions.csv", index=False)
    pd.DataFrame({
        "id": test_frame["id"].to_numpy(),
        "rating_pred": svdpp_test,
    }).to_csv(out_dir / "svdpp_base_test_predictions.csv", index=False)

    pred_frame = pd.DataFrame({
        "id": test_frame["id"].to_numpy(),
        "rating_pred": prediction,
    })
    pred_frame.to_csv(out_dir / "hcf_mfgb_test_predictions.csv", index=False)

    sample = raw["sample_submission"].copy()
    if "id" not in sample.columns:
        raise ValueError("sample_submission.csv must contain an id column")
    target_col = next((c for c in sample.columns if c != "id"), None)
    if target_col is None:
        raise ValueError("sample_submission.csv must contain a prediction column")
    merged = sample[["id"]].merge(
        pred_frame, on="id", how="left", validate="one_to_one", sort=False
    )
    if merged["rating_pred"].isna().any() or len(merged) != len(sample):
        raise ValueError("Submission IDs do not align with sample_submission.csv")
    submission = sample.copy()
    submission[target_col] = merged["rating_pred"].to_numpy(np.float32)
    submission.to_csv(out_dir / "submission.csv", index=False)

    model.save_model(str(art_dir / "hcf_mfgb_xgb_full.json"))
    save_feature_importance(
        model, X_train.columns.tolist(), out_dir / "hcf_mfgb_full_feature_importance.csv"
    )
    full_summary = {
        "experiment": "exp080_hcf_mfgb",
        "mode": "full",
        "n_train_rows": int(len(full_train)),
        "n_test_rows": int(len(test_frame)),
        "n_meta_train_rows": int(len(y_train)),
        "n_features": int(X_train.shape[1]),
        "xgb_estimators": int(n_estimators),
        "oof": oof_info,
        "device": str(device),
        "submission": str(out_dir / "submission.csv"),
    }
    (out_dir / "hcf_mfgb_full_metrics.json").write_text(
        json.dumps(full_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n===== HCF-MFGB Test Prediction =====")
    print(f"Predictions : {len(prediction):,}")
    print(f"Range       : {prediction.min():.4f} .. {prediction.max():.4f}")
    print(f"Submission  : {out_dir / 'submission.csv'}")
    print(f"OOF rows    : {len(y_train):,}; coverage={oof_info['coverage']:.1%}")


def main():
    parser = argparse.ArgumentParser(description="HCF-MFGB reproduction for MovieLens rating prediction")
    parser.add_argument("--config", default="configs/experiments/exp080_hcf_mfgb.yaml")
    parser.add_argument("--mode", choices=["validate", "full"], default="validate")
    args = parser.parse_args()
    cfg = read_config(args.config)
    set_seed(int(cfg["seed"]))
    configure_torch_threads(int(cfg["training"].get("num_threads", 4)))
    device = choose_device(cfg["training"].get("device", "auto"))
    print(f"Experiment: exp080_hcf_mfgb | mode={args.mode} | device={device}")
    print("Meta learner: XGBoost CPU histogram; base learners: PyTorch")
    if args.mode == "validate":
        run_validate(cfg, device)
    else:
        run_full(cfg, device)


if __name__ == "__main__":
    main()
