from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from movie_ncf.data import (
    FeatureProcessor, attach_metadata, load_raw_data, make_dataset,
    per_user_temporal_split, split_diagnostics,
)
from movie_ncf.model import HybridNeuMF
from movie_ncf.trainer import Trainer
from movie_ncf.utils import choose_device, configure_torch_threads, count_parameters, load_config, save_json, set_seed


def main():
    parser = argparse.ArgumentParser(description="Train and validate Hybrid NeuMF")
    parser.add_argument("--config", default="configs/ncf.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    num_threads = int(cfg["training"].get("num_threads", 4))
    configure_torch_threads(num_threads)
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
    split_ids = pd.concat([
        fit_df[["id"]].assign(split="fit"), val_df[["id"]].assign(split="val"),
    ], ignore_index=True)
    split_ids.to_csv(outputs_dir / "internal_split_ids.csv", index=False)
    print("Split summary:", json.dumps(diagnostics, ensure_ascii=False))

    model_cfg = cfg["model"].copy()
    temporal_cfg = model_cfg.get("temporal_bias", {})
    processor = FeatureProcessor(cfg.get("preprocessing", {}), temporal_bias=temporal_cfg).fit(
        fit_df, raw["users"], raw["items"]
    )
    processor.save(artifacts_dir / "feature_processor_validation.json")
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

    model_cfg["preprocessing"] = cfg.get("preprocessing", {})
    model_cfg["hidden_dims"] = tuple(model_cfg.get("hidden_dims", (128, 64, 32)))
    model_cfg["global_mean"] = float(fit_df.rating.mean())
    model = HybridNeuMF(cardinalities=processor.cardinalities, **model_cfg)
    print(f"Device: {device}; trainable parameters: {count_parameters(model):,}")

    trainer = Trainer(
        model, device,
        learning_rate=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
        grad_clip=float(cfg["training"].get("grad_clip", 5.0)),
        embedding_l2=float(cfg["training"].get("embedding_l2", 0.0)),
        bias_l2=float(cfg["training"].get("bias_l2", 0.0)),
        temporal_l2=float(cfg["training"].get("temporal_l2", 0.0)),
    )
    checkpoint_path = artifacts_dir / "ncf_best_validation.pt"
    result = trainer.fit(
        train_loader, val_loader,
        epochs=int(cfg["training"]["epochs"]),
        patience=int(cfg["training"]["patience"]),
        min_delta=float(cfg["training"].get("min_delta", 1e-5)),
        checkpoint_path=checkpoint_path,
    )
    val_rmse, val_pred, val_true = trainer.evaluate(val_loader)
    pd.DataFrame({
        "id": val_df["id"].to_numpy(), "rating_true": val_true, "rating_pred": val_pred,
    }).to_csv(outputs_dir / "ncf_val_predictions.csv", index=False)

    torch.save({
        "model_state_dict": trainer.model.state_dict(),
        "best_epoch": int(result["best_epoch"]),
        "best_val_rmse": float(val_rmse),
        "model_config": {
            "embedding_dim": int(cfg["model"]["embedding_dim"]),
            "hidden_dims": list(cfg["model"].get("hidden_dims", [128, 64, 32])),
            "dropout": float(cfg["model"]["dropout"]),
            "id_dropout": float(cfg["model"].get("id_dropout", 0.0)),
            "preprocessing": cfg.get("preprocessing", {}),
            "architecture": model.architecture,
            "output_mode": model.output_mode,
            "embedding_init_std": model.embedding_init_std,
            "temporal_bias": temporal_cfg,
        },
        "cardinalities": processor.cardinalities,
        "global_mean": float(fit_df.rating.mean()),
        "seed": int(cfg["seed"]),
    }, checkpoint_path)

    pd.DataFrame(result["history"]).to_csv(outputs_dir / "ncf_training_history.csv", index=False)
    save_json({
        "best_epoch": int(result["best_epoch"]),
        "best_val_rmse": float(val_rmse),
        "device": str(device),
        "trainable_parameters": count_parameters(trainer.model),
        "cardinalities": processor.cardinalities,
        "global_mean_fit": float(fit_df.rating.mean()),
        "architecture": model.architecture,
        "output_mode": model.output_mode,
        "embedding_init_std": model.embedding_init_std,
        "embedding_l2": float(cfg["training"].get("embedding_l2", 0.0)),
        "temporal_l2": float(cfg["training"].get("temporal_l2", 0.0)),
        "temporal_bias": temporal_cfg,
    }, outputs_dir / "ncf_validation_metrics.json")
    print(f"Best epoch: {result['best_epoch']}; Validation RMSE: {val_rmse:.6f}")
    print(f"Saved validation predictions: {outputs_dir / 'ncf_val_predictions.csv'}")


if __name__ == "__main__":
    main()
