from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from movie_ncf.data import FeatureProcessor, attach_metadata, load_raw_data, make_dataset
from movie_ncf.model import HybridNeuMF
from movie_ncf.trainer import Trainer
from movie_ncf.utils import choose_device, configure_torch_threads, load_config, save_json, set_seed


def main():
    parser = argparse.ArgumentParser(description="Retrain on all train.csv and predict test.csv")
    parser.add_argument("--config", default="configs/ncf.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    configure_torch_threads(int(cfg["training"].get("num_threads", 4)))
    device = choose_device(cfg["training"].get("device", "auto"))
    data_dir = Path(cfg["paths"]["data_dir"])
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    outputs_dir = Path(cfg["paths"]["outputs_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw_data(data_dir)
    full_train = attach_metadata(raw["train"], raw["users"], raw["items"])
    test_frame = attach_metadata(raw["test"], raw["users"], raw["items"])
    val_checkpoint_path = artifacts_dir / "ncf_best_validation.pt"
    if args.epochs is not None:
        epochs = int(args.epochs)
    elif cfg.get("final_training", {}).get("epochs") is not None:
        epochs = int(cfg["final_training"]["epochs"])
    elif val_checkpoint_path.exists():
        checkpoint = torch.load(val_checkpoint_path, map_location="cpu", weights_only=False)
        epochs = int(checkpoint["best_epoch"])
    else:
        raise FileNotFoundError("Run scripts/train_validate.py first, or pass --epochs to set final training epochs.")
    if epochs < 1:
        raise ValueError("Final training epochs must be >= 1")

    model_cfg = cfg["model"].copy()
    temporal_cfg = model_cfg.get("temporal_bias", {})
    processor = FeatureProcessor(cfg.get("preprocessing", {}), temporal_bias=temporal_cfg).fit(
        full_train, raw["users"], raw["items"]
    )
    processor.save(artifacts_dir / "feature_processor_full.json")
    train_ds = make_dataset(full_train, processor, training=True)
    test_ds = make_dataset(test_frame, processor)
    train_loader = DataLoader(
        train_ds, batch_size=int(cfg["training"]["batch_size"]), shuffle=True,
        num_workers=int(cfg["training"].get("num_workers", 0)), pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds, batch_size=int(cfg["training"]["eval_batch_size"]), shuffle=False,
        num_workers=int(cfg["training"].get("num_workers", 0)), pin_memory=(device.type == "cuda"),
    )
    model_cfg["preprocessing"] = cfg.get("preprocessing", {})
    model_cfg["hidden_dims"] = tuple(model_cfg.get("hidden_dims", (128, 64, 32)))
    model_cfg["global_mean"] = float(full_train.rating.mean())
    model = HybridNeuMF(processor.cardinalities, **model_cfg)
    trainer = Trainer(
        model, device,
        learning_rate=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
        grad_clip=float(cfg["training"].get("grad_clip", 5.0)),
        embedding_l2=float(cfg["training"].get("embedding_l2", 0.0)),
        bias_l2=float(cfg["training"].get("bias_l2", 0.0)),
        temporal_l2=float(cfg["training"].get("temporal_l2", 0.0)),
    )
    history = trainer.fit_fixed_epochs(train_loader, epochs)
    test_pred = trainer.predict(test_loader)
    prediction_path = outputs_dir / "ncf_test_predictions.csv"
    pd.DataFrame({"id": test_frame["id"].to_numpy(), "rating_pred": test_pred}).to_csv(prediction_path, index=False)
    torch.save({
        "model_state_dict": trainer.model.state_dict(),
        "epochs": epochs,
        "global_mean": float(full_train.rating.mean()),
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
        "seed": int(cfg["seed"]),
    }, artifacts_dir / "ncf_full.pt")
    save_json({"epochs": epochs, "train_rmse_by_epoch": history, "device": str(device)}, outputs_dir / "ncf_full_training.json")
    print(f"Saved {len(test_pred)} predictions to {prediction_path}")
    print("These are NCF base-model predictions; join by id before blending with Bias/KNN/SVD.")


if __name__ == "__main__":
    main()
