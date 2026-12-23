from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from movie_ncf.data import FeatureProcessor, attach_metadata, load_raw_data, make_dataset, per_user_temporal_split, split_diagnostics
from movie_ncf.model import HybridNeuMF
from movie_ncf.trainer import Trainer
from movie_ncf.utils import choose_device, configure_torch_threads, count_parameters, load_config, save_json, set_seed


MF_PREFIXES = (
    "user_mlp.", "item_mlp.", "user_bias.", "item_bias.",
    "global_time_bias.", "user_drift.", "item_time_bias.",
)


def build_loaders(cfg, processor, fit_df, val_df, device):
    train_ds = make_dataset(fit_df, processor, training=True)
    val_ds = make_dataset(val_df, processor)
    train_loader = DataLoader(
        train_ds, batch_size=int(cfg["training"]["batch_size"]), shuffle=True,
        num_workers=int(cfg["training"].get("num_workers", 0)), pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=int(cfg["training"]["eval_batch_size"]), shuffle=False,
        num_workers=int(cfg["training"].get("num_workers", 0)), pin_memory=(device.type == "cuda"),
    )
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description="MF pretraining + residual warm-up + joint fine-tuning")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    staged = cfg.get("staged_training", {})
    if not staged:
        raise ValueError("Config must define staged_training")
    set_seed(int(cfg["seed"]))
    configure_torch_threads(int(cfg["training"].get("num_threads", 4)))
    device = choose_device(cfg["training"].get("device", "auto"))
    data_dir = Path(cfg["paths"]["data_dir"])
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    outputs_dir = Path(cfg["paths"]["outputs_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw_data(data_dir)
    all_train = attach_metadata(raw["train"], raw["users"], raw["items"])
    fit_df, val_df = per_user_temporal_split(
        all_train, val_ratio=float(cfg["split"]["val_ratio"]), seed=int(cfg["split"]["seed"])
    )
    diagnostics = split_diagnostics(fit_df, val_df)
    save_json(diagnostics, outputs_dir / "split_summary.json")
    pd.concat([
        fit_df[["id"]].assign(split="fit"), val_df[["id"]].assign(split="val"),
    ], ignore_index=True).to_csv(outputs_dir / "internal_split_ids.csv", index=False)

    target_cfg = cfg["model"].copy()
    temporal_cfg = target_cfg.get("temporal_bias", {})
    preprocessing = cfg.get("preprocessing", {})
    processor = FeatureProcessor(preprocessing, temporal_bias=temporal_cfg).fit(
        fit_df, raw["users"], raw["items"]
    )
    processor.save(artifacts_dir / "feature_processor_validation.json")
    train_loader, val_loader = build_loaders(cfg, processor, fit_df, val_df, device)
    target_cfg["preprocessing"] = preprocessing
    target_cfg["hidden_dims"] = tuple(target_cfg.get("hidden_dims", (128, 64, 32)))
    target_cfg["global_mean"] = float(fit_df.rating.mean())
    target_architecture = target_cfg.get("architecture", "mf_residual")
    if target_architecture not in ("mf_residual", "gated_mf_residual", "nfm_bi_residual"):
        raise ValueError("Staged residual fine-tuning requires an MF-residual target architecture")

    common_trainer_args = dict(
        weight_decay=float(cfg["training"].get("weight_decay", 1e-5)),
        grad_clip=float(cfg["training"].get("grad_clip", 5.0)),
        embedding_l2=float(cfg["training"].get("embedding_l2", 0.0)),
        bias_l2=float(cfg["training"].get("bias_l2", 0.0)),
        temporal_l2=float(cfg["training"].get("temporal_l2", 0.0)),
    )

    # Stage 1: fit a pure MF + temporal-bias backbone.
    pretrain_cfg = dict(target_cfg)
    pretrain_cfg["architecture"] = "mf_only"
    pretrain_model = HybridNeuMF(processor.cardinalities, **pretrain_cfg)
    pretrain_trainer = Trainer(
        pretrain_model, device,
        learning_rate=float(staged.get("pretrain_learning_rate", cfg["training"].get("learning_rate", 1e-3))),
        **common_trainer_args,
    )
    pretrain_path = artifacts_dir / "ncf_mf_pretrain.pt"
    pretrain_result = pretrain_trainer.fit(
        train_loader, val_loader,
        epochs=int(staged.get("pretrain_epochs", 60)),
        patience=int(staged.get("pretrain_patience", 8)),
        min_delta=float(cfg["training"].get("min_delta", 1e-5)),
        checkpoint_path=pretrain_path,
    )
    pretrain_val_rmse, _, _ = pretrain_trainer.evaluate(val_loader)
    print(f"[stage 1] MF pretraining best validation RMSE={pretrain_val_rmse:.6f}")

    # Stage 2: copy the MF state, freeze it, and learn only the residual branch.
    residual_model = HybridNeuMF(processor.cardinalities, **target_cfg)
    pretrained_state = pretrain_model.state_dict()
    residual_state = residual_model.state_dict()
    copied = []
    for key, value in pretrained_state.items():
        if key in residual_state and residual_state[key].shape == value.shape:
            residual_state[key] = value
            copied.append(key)
    residual_model.load_state_dict(residual_state)
    if not any(name.startswith("user_mlp.") for name in copied) or not any(name.startswith("item_mlp.") for name in copied):
        raise RuntimeError("MF user/item embeddings were not transferred to the residual model")

    for name, parameter in residual_model.named_parameters():
        if name.startswith(MF_PREFIXES):
            parameter.requires_grad_(False)
    warmup_trainer = Trainer(
        residual_model, device,
        learning_rate=float(staged.get("residual_learning_rate", 1e-3)),
        **common_trainer_args,
    )
    warmup_path = artifacts_dir / "ncf_residual_warmup.pt"
    warmup_result = warmup_trainer.fit(
        train_loader, val_loader,
        epochs=int(staged.get("residual_warmup_epochs", 12)),
        patience=int(staged.get("warmup_patience", 5)),
        min_delta=float(cfg["training"].get("min_delta", 1e-5)),
        checkpoint_path=warmup_path,
    )
    warmup_val_rmse, _, _ = warmup_trainer.evaluate(val_loader)
    print(f"[stage 2] frozen-MF residual warm-up RMSE={warmup_val_rmse:.6f}")

    # Stage 3: unfreeze MF with a smaller LR while the residual branch uses a larger LR.
    for parameter in residual_model.parameters():
        parameter.requires_grad_(True)
    lr_overrides = {prefix: float(staged.get("mf_learning_rate", 1e-4)) for prefix in MF_PREFIXES}
    finetune_trainer = Trainer(
        residual_model, device,
        learning_rate=float(staged.get("residual_learning_rate", 1e-3)),
        parameter_lr_overrides=lr_overrides,
        **common_trainer_args,
    )
    finetune_path = artifacts_dir / "ncf_residual_finetune.pt"
    finetune_result = finetune_trainer.fit(
        train_loader, val_loader,
        epochs=int(staged.get("finetune_epochs", cfg["training"].get("epochs", 100))),
        patience=int(staged.get("finetune_patience", cfg["training"].get("patience", 10))),
        min_delta=float(cfg["training"].get("min_delta", 1e-5)),
        checkpoint_path=finetune_path,
    )
    finetune_val_rmse, _, _ = finetune_trainer.evaluate(val_loader)
    print(f"[stage 3] joint fine-tuning RMSE={finetune_val_rmse:.6f}")

    # Keep the best residual checkpoint from stages 2 and 3.
    if warmup_val_rmse < finetune_val_rmse:
        selected = torch.load(warmup_path, map_location=device, weights_only=False)
        residual_model.load_state_dict(selected["model_state_dict"])
        selected_stage = "residual_warmup"
        selected_epoch = int(warmup_result["best_epoch"])
        selected_rmse = float(warmup_val_rmse)
    else:
        selected_stage = "joint_finetune"
        selected_epoch = int(finetune_result["best_epoch"])
        selected_rmse = float(finetune_val_rmse)

    eval_trainer = Trainer(residual_model, device, learning_rate=float(staged.get("residual_learning_rate", 1e-3)), **common_trainer_args)
    val_rmse, val_pred, val_true = eval_trainer.evaluate(val_loader)
    pd.DataFrame({
        "id": val_df["id"].to_numpy(), "rating_true": val_true, "rating_pred": val_pred,
    }).to_csv(outputs_dir / "ncf_val_predictions.csv", index=False)

    history_rows = []
    for stage_name, result in (
        ("mf_pretrain", pretrain_result),
        ("residual_warmup", warmup_result),
        ("joint_finetune", finetune_result),
    ):
        history_rows.extend([{**row, "stage": stage_name} for row in result["history"]])
    pd.DataFrame(history_rows).to_csv(outputs_dir / "ncf_training_history.csv", index=False)

    model_config_for_ckpt = {
        "embedding_dim": int(cfg["model"]["embedding_dim"]),
        "hidden_dims": list(cfg["model"].get("hidden_dims", [128, 64, 32])),
        "dropout": float(cfg["model"]["dropout"]),
        "id_dropout": float(cfg["model"].get("id_dropout", 0.0)),
        "preprocessing": preprocessing,
        "architecture": target_architecture,
        "output_mode": residual_model.output_mode,
        "embedding_init_std": residual_model.embedding_init_std,
        "temporal_bias": temporal_cfg,
    }
    torch.save({
        "model_state_dict": residual_model.state_dict(),
        "best_epoch": selected_epoch,
        "best_val_rmse": val_rmse,
        "model_config": model_config_for_ckpt,
        "cardinalities": processor.cardinalities,
        "global_mean": float(fit_df.rating.mean()),
        "seed": int(cfg["seed"]),
        "training_strategy": "mf_pretrain_residual_finetune",
        "selected_stage": selected_stage,
    }, artifacts_dir / "ncf_best_validation.pt")

    metrics = {
        "best_epoch": selected_epoch,
        "best_val_rmse": float(val_rmse),
        "device": str(device),
        "trainable_parameters": count_parameters(residual_model),
        "cardinalities": processor.cardinalities,
        "global_mean_fit": float(fit_df.rating.mean()),
        "architecture": target_architecture,
        "output_mode": residual_model.output_mode,
        "temporal_bias": temporal_cfg,
        "temporal_l2": float(cfg["training"].get("temporal_l2", 0.0)),
        "training_strategy": "mf_pretrain_residual_finetune",
        "mf_pretrain_val_rmse": float(pretrain_val_rmse),
        "residual_warmup_val_rmse": float(warmup_val_rmse),
        "joint_finetune_val_rmse": float(finetune_val_rmse),
        "selected_stage": selected_stage,
        "transferred_parameter_tensors": copied,
    }
    save_json(metrics, outputs_dir / "ncf_validation_metrics.json")
    save_json({
        "mf_pretrain": {"best_epoch": pretrain_result["best_epoch"], "best_val_rmse": pretrain_val_rmse},
        "residual_warmup": {"best_epoch": warmup_result["best_epoch"], "best_val_rmse": warmup_val_rmse},
        "joint_finetune": {"best_epoch": finetune_result["best_epoch"], "best_val_rmse": finetune_val_rmse},
        "selected_stage": selected_stage,
    }, outputs_dir / "staged_training_metrics.json")
    print(f"Selected stage: {selected_stage}; validation RMSE={val_rmse:.6f}")
    print(f"Saved validation checkpoint: {artifacts_dir / 'ncf_best_validation.pt'}")


if __name__ == "__main__":
    main()
