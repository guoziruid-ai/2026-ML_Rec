from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from movie_ncf.data import (
    attach_metadata,
    load_raw_data,
    per_user_temporal_split,
    split_diagnostics,
)
from movie_ncf.hcf_mfgb_paper import (
    PAPER_FEATURE_COLUMNS,
    PaperMetaClusters,
    build_paper_features,
    build_temporal_oof_features,
    fit_torch_svdpp,
    fit_xgboost_direct,
    predict_torch_svdpp,
    regression_metrics,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_cfg(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run(mode: str, cfg: dict):
    set_seed(int(cfg.get("seed", 42)))
    training_cfg = cfg["training"]
    torch.set_num_threads(int(training_cfg.get("num_threads", 4)))
    device_name = training_cfg.get("device", "cuda")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    device = torch.device(device_name)
    print(f"Experiment: exp082_hcf_mfgb_paper | mode={mode} | device={device}")
    print("Architecture: PyTorch SVD++ -> paper features -> XGBoost direct rating")

    raw = load_raw_data(cfg["paths"]["data_dir"])
    users = raw["users"].drop_duplicates("user_id").reset_index(drop=True)
    items = raw["items"].drop_duplicates("item_id").reset_index(drop=True)
    all_train = attach_metadata(raw["train"], users, items)

    if mode == "validate":
        fit_df, val_df = per_user_temporal_split(
            all_train,
            val_ratio=float(cfg["split"].get("val_ratio", 0.2)),
            seed=int(cfg["split"].get("seed", 42)),
        )
        print("Split summary:", json.dumps(split_diagnostics(fit_df, val_df), ensure_ascii=False))
        query_df = val_df
        base_df = fit_df
    else:
        base_df = all_train
        query_df = attach_metadata(raw["test"], users, items)

    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    outputs_dir = Path(cfg["paths"]["outputs_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    clusters = PaperMetaClusters(
        n_clusters=int(cfg["kmeans"].get("n_clusters", 5)),
        random_state=int(cfg["kmeans"].get("random_state", 42)),
    ).fit(users, items)

    svdpp_cfg = {
        "factors": int(cfg["svdpp"].get("factors", 200)),
        "epochs": int(cfg["svdpp"].get("epochs", 80)),
        "learning_rate": float(cfg["svdpp"].get("learning_rate", 0.003)),
        "regularization": float(cfg["svdpp"].get("regularization", 0.005)),
        "batch_size": int(cfg["svdpp"].get("batch_size", 65536)),
        "log_every": int(cfg["svdpp"].get("log_every", 10)),
    }

    print("\n===== Temporal OOF feature generation =====")
    oof_x, oof_rows = build_temporal_oof_features(
        base_df.reset_index(drop=True),
        users,
        items,
        clusters,
        device=device,
        svdpp_cfg=svdpp_cfg,
        n_folds=int(cfg["oof"].get("n_folds", 5)),
    )
    oof_y = base_df.reset_index(drop=True).iloc[oof_rows]["rating"].to_numpy(dtype=np.float32)
    oof_x.to_csv(outputs_dir / "hcf_paper_oof_features.csv", index=False)
    coverage = len(oof_rows) / max(1, len(base_df))
    print(
        f"OOF meta train rows={len(oof_x):,}/{len(base_df):,}; "
        f"coverage={coverage:.1%}; feature_dim={oof_x.shape[1]}"
    )

    print("\n===== Fit final SVD++ on all available training rows =====")
    final_svdpp = fit_torch_svdpp(base_df, device=device, **svdpp_cfg)
    svd_pred = predict_torch_svdpp(final_svdpp, query_df)
    query_x = build_paper_features(
        base_df, query_df, users, items, clusters, svd_pred
    )
    query_x.to_csv(outputs_dir / "hcf_paper_query_features.csv", index=False)

    print("\n===== Fit XGBoost (direct rating target) =====")
    xgb = fit_xgboost_direct(
        oof_x[PAPER_FEATURE_COLUMNS].to_numpy(dtype=np.float32),
        oof_y,
        cfg["xgboost"],
    )
    pred = np.clip(
        xgb.predict(query_x[PAPER_FEATURE_COLUMNS].to_numpy(dtype=np.float32)),
        1.0,
        5.0,
    )

    if mode == "validate":
        y_true = query_df["rating"].to_numpy(dtype=np.float32)
        metrics = regression_metrics(y_true, pred)
        metrics.update({
            "experiment": "exp082_hcf_mfgb_paper",
            "architecture": "paper_svdpp_similarity_kmeans_xgboost_direct",
            "best_val_rmse": metrics["rmse"],
            "best_val_mae": metrics["mae"],
            "device": str(device),
            "svdpp": svdpp_cfg,
            "xgboost": cfg["xgboost"],
            "kmeans": cfg["kmeans"],
            "oof_rows": int(len(oof_rows)),
            "oof_coverage": float(coverage),
            "feature_columns": PAPER_FEATURE_COLUMNS,
            "train_rows": int(len(base_df)),
            "validation_rows": int(len(query_df)),
        })
        save_json(metrics, outputs_dir / "hcf_paper_validation_metrics.json")
        pd.DataFrame({
            "id": query_df["id"].to_numpy(),
            "rating_true": y_true,
            "rating_pred": pred,
        }).to_csv(outputs_dir / "hcf_paper_val_predictions.csv", index=False)
        print("\n===== Paper HCF-MFGB Validation =====")
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
    else:
        sample = raw["sample_submission"].copy()
        pred_frame = pd.DataFrame({
            "id": query_df["id"].to_numpy(),
            "rating": pred,
        })
        submission = sample.drop(columns=["rating"], errors="ignore").merge(
            pred_frame, on="id", how="left", validate="one_to_one"
        )
        if submission["rating"].isna().any():
            raise ValueError("Some sample_submission IDs did not receive predictions")
        submission[["id", "rating"]].to_csv(outputs_dir / "submission_exp082_hcf_mfgb_paper.csv", index=False)
        print(
            "Saved submission:",
            outputs_dir / "submission_exp082_hcf_mfgb_paper.csv",
            "| rows:",
            len(submission),
        )

    xgb.save_model(str(artifacts_dir / "hcf_paper_xgboost.json"))
    torch.save({
        "model_state_dict": final_svdpp.model.state_dict(),
        "user_map": final_svdpp.user_map,
        "item_map": final_svdpp.item_map,
        "global_mean": final_svdpp.global_mean,
        "factors": svdpp_cfg["factors"],
        "history_matrix": final_svdpp.model.history_matrix.cpu(),
        "history_sqrt_count": final_svdpp.model.history_sqrt_count.cpu(),
    }, artifacts_dir / "hcf_paper_svdpp.pt")

    try:
        importance = pd.DataFrame({
            "feature": PAPER_FEATURE_COLUMNS,
            "importance": xgb.feature_importances_,
        }).sort_values("importance", ascending=False)
        importance.to_csv(outputs_dir / "hcf_paper_feature_importance.csv", index=False)
        print("\nFeature importance:")
        print(importance.to_string(index=False))
    except Exception as exc:
        print("Feature importance export warning:", exc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["validate", "full"], default="validate")
    parser.add_argument(
        "--config",
        default="configs/experiments/exp082_hcf_mfgb_paper.yaml",
    )
    args = parser.parse_args()
    cfg = load_cfg(args.config)
    run(args.mode, cfg)


if __name__ == "__main__":
    main()
