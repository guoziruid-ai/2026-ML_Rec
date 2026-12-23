from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

from .metrics import rmse


class Trainer:
    def __init__(self, model, device, learning_rate=1e-3, weight_decay=1e-5, grad_clip=5.0,
                 embedding_l2=0.0, bias_l2=0.0, temporal_l2=0.0,
                 parameter_lr_overrides: dict[str, float] | None = None):
        self.model = model.to(device)
        self.device = device
        self.grad_clip = float(grad_clip)
        self.embedding_l2 = float(embedding_l2)
        self.bias_l2 = float(bias_l2)
        self.temporal_l2 = float(temporal_l2)
        if not (math.isfinite(self.embedding_l2) and math.isfinite(self.bias_l2)
                and math.isfinite(self.temporal_l2)
                and self.embedding_l2 >= 0 and self.bias_l2 >= 0 and self.temporal_l2 >= 0):
            raise ValueError("L2 coefficients must be finite and nonnegative")

        overrides = dict(parameter_lr_overrides or {})
        for prefix, lr in overrides.items():
            if not math.isfinite(float(lr)) or float(lr) <= 0:
                raise ValueError(f"Invalid learning rate override for {prefix}: {lr}")
        grouped: dict[float, list[torch.nn.Parameter]] = {}
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            lr = float(learning_rate)
            matching = [prefix for prefix in overrides if name.startswith(prefix)]
            if matching:
                prefix = max(matching, key=len)
                lr = float(overrides[prefix])
            grouped.setdefault(lr, []).append(parameter)
        if not grouped:
            raise ValueError("No trainable parameters were provided to Trainer")
        param_groups = [{"params": params, "lr": lr} for lr, params in grouped.items()]
        self.optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-5
        )

    def _move_batch(self, batch):
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

    def train_epoch(self, loader) -> float:
        self.model.train()
        sum_squared_error = 0.0
        count = 0
        for batch in loader:
            batch = self._move_batch(batch)
            target = batch.pop("rating")
            self.optimizer.zero_grad(set_to_none=True)
            prediction = self.model(batch)
            if prediction.shape != target.shape:
                raise ValueError(f"Prediction/target shape mismatch: {prediction.shape} vs {target.shape}")
            loss = F.mse_loss(prediction, target)
            if self.embedding_l2 or self.bias_l2:
                emb_penalty, bias_penalty = self.model.id_l2_penalties(batch)
                loss = loss + self.embedding_l2 * emb_penalty + self.bias_l2 * bias_penalty
            if self.temporal_l2 and hasattr(self.model, "temporal_l2_penalty"):
                loss = loss + self.temporal_l2 * self.model.temporal_l2_penalty(batch)
            loss.backward()
            if self.grad_clip > 0:
                clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            sum_squared_error += torch.sum((prediction.detach() - target) ** 2).item()
            count += target.numel()
        return math.sqrt(sum_squared_error / max(count, 1))

    @torch.inference_mode()
    def evaluate(self, loader) -> tuple[float, np.ndarray, np.ndarray]:
        self.model.eval()
        preds, targets = [], []
        for batch in loader:
            batch = self._move_batch(batch)
            target = batch.pop("rating")
            prediction = self.model(batch).clamp(1.0, 5.0)
            preds.append(prediction.cpu().numpy())
            targets.append(target.cpu().numpy())
        y_pred = np.concatenate(preds)
        y_true = np.concatenate(targets)
        return rmse(y_true, y_pred, clip=False), y_pred, y_true

    def fit(self, train_loader, val_loader, epochs=40, patience=6, min_delta=1e-5,
            checkpoint_path="artifacts/ncf_best.pt"):
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        best_rmse = float("inf")
        best_epoch = 0
        bad_epochs = 0
        history = []

        for epoch in range(1, int(epochs) + 1):
            lr_used = [float(group["lr"]) for group in self.optimizer.param_groups]
            train_rmse = self.train_epoch(train_loader)
            val_rmse, _, _ = self.evaluate(val_loader)
            if not math.isfinite(train_rmse) or not math.isfinite(val_rmse):
                raise FloatingPointError("Non-finite training or validation RMSE")
            self.scheduler.step(val_rmse)
            lr_next = [float(group["lr"]) for group in self.optimizer.param_groups]
            history.append({
                "epoch": epoch,
                "train_rmse_unclipped": train_rmse,
                "val_rmse_clipped": val_rmse,
                "learning_rate": lr_next[0],  # legacy field: next epoch LR
                "learning_rate_used": lr_used[0],
                "learning_rates_used": ";".join(f"{x:.8g}" for x in lr_used),
                "learning_rates_next": ";".join(f"{x:.8g}" for x in lr_next),
            })
            print(
                f"Epoch {epoch:03d}/{epochs} | train RMSE={train_rmse:.5f} "
                f"| val RMSE={val_rmse:.5f} | lr_used={lr_used} | lr_next={lr_next}"
            )

            if val_rmse < best_rmse - min_delta:
                best_rmse = val_rmse
                best_epoch = epoch
                bad_epochs = 0
                torch.save({
                    "model_state_dict": self.model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_val_rmse": best_rmse,
                }, checkpoint_path)
            else:
                bad_epochs += 1

            if bad_epochs >= patience:
                print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}")
                break

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        return {"best_epoch": best_epoch, "best_val_rmse": best_rmse, "history": history}

    def fit_fixed_epochs(self, train_loader, epochs: int) -> list[float]:
        history = []
        for epoch in range(1, int(epochs) + 1):
            train_rmse = self.train_epoch(train_loader)
            history.append(train_rmse)
            print(f"Full-data epoch {epoch:03d}/{epochs} | train RMSE={train_rmse:.5f}")
        return history

    @torch.inference_mode()
    def predict(self, loader) -> np.ndarray:
        self.model.eval()
        predictions = []
        for batch in loader:
            batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
            prediction = self.model(batch).clamp(1.0, 5.0)
            predictions.append(prediction.cpu().numpy())
        return np.concatenate(predictions)
