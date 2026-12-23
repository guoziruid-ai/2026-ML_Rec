from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity


PAPER_FEATURE_COLUMNS = [
    "svdpp_pred",
    "item_avg",
    "user_avg",
    "global_avg",
    "item_cluster",
    "user_cluster",
]


def _key(value: Any) -> str:
    return str(value)


def _id_map(values) -> dict[str, int]:
    return {_key(v): i + 1 for i, v in enumerate(sorted({_key(x) for x in values}))}


class TorchSVDPP(nn.Module):
    """SVD++ implemented in PyTorch.

    r_hat(u,i) = mu + b_u + b_i + q_i^T(p_u + |N(u)|^-1/2 sum_j y_j)

    The implicit history matrix is built only from the prefix interactions used
    to fit this model. Index 0 is reserved for unknown users/items.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_factors: int,
        history_indices: torch.Tensor,
        history_values: torch.Tensor,
        history_counts: torch.Tensor,
        global_mean: float,
    ):
        super().__init__()
        self.user_factors = nn.Embedding(n_users + 1, n_factors, padding_idx=0)
        self.item_factors = nn.Embedding(n_items + 1, n_factors, padding_idx=0)
        self.implicit_factors = nn.Embedding(n_items + 1, n_factors, padding_idx=0)
        self.user_bias = nn.Embedding(n_users + 1, 1, padding_idx=0)
        self.item_bias = nn.Embedding(n_items + 1, 1, padding_idx=0)

        hist = torch.sparse_coo_tensor(
            history_indices,
            history_values,
            size=(n_users + 1, n_items + 1),
            dtype=torch.float32,
        ).coalesce()
        self.register_buffer("history_matrix", hist)
        self.register_buffer(
            "history_sqrt_count",
            torch.sqrt(history_counts.float().clamp_min(1.0)).unsqueeze(1),
        )
        self.register_buffer("global_mean", torch.tensor(float(global_mean), dtype=torch.float32))

        self.reset_parameters()

    def reset_parameters(self):
        for emb in (self.user_factors, self.item_factors, self.implicit_factors):
            nn.init.normal_(emb.weight, mean=0.0, std=0.1)
            with torch.no_grad():
                emb.weight[0].zero_()
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        implicit_sum = torch.sparse.mm(self.history_matrix, self.implicit_factors.weight)
        implicit_user = implicit_sum / self.history_sqrt_count
        p_u = self.user_factors(user_ids)
        q_i = self.item_factors(item_ids)
        y_u = implicit_user[user_ids]
        interaction = ((p_u + y_u) * q_i).sum(dim=-1)
        return (
            self.global_mean
            + self.user_bias(user_ids).squeeze(-1)
            + self.item_bias(item_ids).squeeze(-1)
            + interaction
        )


@dataclass
class FittedSVDPP:
    model: TorchSVDPP
    user_map: dict[str, int]
    item_map: dict[str, int]
    device: torch.device
    global_mean: float


def _build_svdpp_history(prefix: pd.DataFrame, user_map, item_map):
    pairs = prefix[["user_id", "item_id"]].drop_duplicates()
    rows = pairs["user_id"].astype(str).map(user_map).to_numpy(dtype=np.int64)
    cols = pairs["item_id"].astype(str).map(item_map).to_numpy(dtype=np.int64)
    valid = (rows > 0) & (cols > 0)
    rows, cols = rows[valid], cols[valid]

    indices = torch.tensor(np.vstack([rows, cols]), dtype=torch.long)
    values = torch.ones(len(rows), dtype=torch.float32)
    counts = np.bincount(rows, minlength=len(user_map) + 1).astype(np.float32)
    return indices, values, torch.from_numpy(counts)


def fit_torch_svdpp(
    prefix: pd.DataFrame,
    device: torch.device,
    factors: int = 200,
    epochs: int = 80,
    learning_rate: float = 0.003,
    regularization: float = 0.005,
    batch_size: int = 65536,
    log_every: int = 10,
) -> FittedSVDPP:
    if len(prefix) == 0:
        raise ValueError("SVD++ prefix cannot be empty")
    if not {"user_id", "item_id", "rating"}.issubset(prefix.columns):
        raise ValueError("SVD++ prefix requires user_id, item_id and rating")

    user_map = _id_map(prefix["user_id"].unique())
    item_map = _id_map(prefix["item_id"].unique())
    history_indices, history_values, history_counts = _build_svdpp_history(
        prefix, user_map, item_map
    )
    global_mean = float(prefix["rating"].mean())

    model = TorchSVDPP(
        n_users=len(user_map),
        n_items=len(item_map),
        n_factors=int(factors),
        history_indices=history_indices,
        history_values=history_values,
        history_counts=history_counts,
        global_mean=global_mean,
    ).to(device)

    user_ids = prefix["user_id"].astype(str).map(user_map).to_numpy(dtype=np.int64)
    item_ids = prefix["item_id"].astype(str).map(item_map).to_numpy(dtype=np.int64)
    ratings = prefix["rating"].to_numpy(dtype=np.float32)

    u = torch.as_tensor(user_ids, dtype=torch.long, device=device)
    i = torch.as_tensor(item_ids, dtype=torch.long, device=device)
    y = torch.as_tensor(ratings, dtype=torch.float32, device=device)

    # Keep the existing PyTorch Adam optimizer family; paper's ML-1M
    # learning-rate and regularization values are used in this reproduction.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(learning_rate),
        weight_decay=float(regularization),
    )

    model.train()
    batch_size = max(1, int(batch_size))
    for epoch in range(1, int(epochs) + 1):
        permutation = torch.randperm(len(y), device=device)
        squared_error = 0.0
        seen = 0
        for batch_indices in permutation.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(u[batch_indices], i[batch_indices])
            target = y[batch_indices]
            loss = F.mse_loss(prediction, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite SVD++ loss")
            loss.backward()
            optimizer.step()
            squared_error += torch.sum((prediction.detach() - target) ** 2).item()
            seen += int(target.numel())

        if epoch == 1 or epoch % max(1, int(log_every)) == 0 or epoch == int(epochs):
            rmse = math.sqrt(squared_error / max(1, seen))
            print(f"    SVD++ epoch {epoch:03d}/{epochs} | train RMSE={rmse:.5f}")

    model.eval()
    return FittedSVDPP(
        model=model,
        user_map=user_map,
        item_map=item_map,
        device=device,
        global_mean=global_mean,
    )


@torch.inference_mode()
def predict_torch_svdpp(fitted: FittedSVDPP, query: pd.DataFrame) -> np.ndarray:
    user_ids = (
        query["user_id"].astype(str).map(fitted.user_map).fillna(0).to_numpy(dtype=np.int64)
    )
    item_ids = (
        query["item_id"].astype(str).map(fitted.item_map).fillna(0).to_numpy(dtype=np.int64)
    )
    u = torch.as_tensor(user_ids, dtype=torch.long, device=fitted.device)
    i = torch.as_tensor(item_ids, dtype=torch.long, device=fitted.device)
    pred = fitted.model(u, i).detach().cpu().numpy()
    return np.clip(pred, 1.0, 5.0).astype(np.float32)


class PaperMetaClusters:
    """K-Means clusters over paper-style user demographics and item genres."""

    def __init__(self, n_clusters: int = 5, random_state: int = 42):
        self.n_clusters = int(n_clusters)
        self.random_state = int(random_state)
        self.user_cluster_map: dict[str, int] = {}
        self.item_cluster_map: dict[str, int] = {}
        self.fitted = False

    @staticmethod
    def _categorical_onehot(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
        parts = []
        for col in columns:
            values = frame[col].fillna("UNK").astype(str).to_numpy()
            categories = sorted(set(values.tolist()))
            mapping = {v: i for i, v in enumerate(categories)}
            mat = np.zeros((len(frame), max(1, len(categories))), dtype=np.float32)
            if categories:
                mat[np.arange(len(frame)), np.asarray([mapping[v] for v in values])] = 1.0
            parts.append(mat)
        return np.concatenate(parts, axis=1) if parts else np.zeros((len(frame), 1), np.float32)

    @staticmethod
    def _genre_onehot(items: pd.DataFrame) -> np.ndarray:
        values = items["genres"].fillna("").astype(str).to_numpy()
        genres = sorted({g for value in values for g in value.split("|") if g})
        if not genres:
            return np.zeros((len(items), 1), dtype=np.float32)
        mapping = {g: i for i, g in enumerate(genres)}
        matrix = np.zeros((len(items), len(genres)), dtype=np.float32)
        for row, value in enumerate(values):
            for genre in value.split("|"):
                if genre in mapping:
                    matrix[row, mapping[genre]] = 1.0
        return matrix

    def fit(self, users: pd.DataFrame, items: pd.DataFrame):
        users = users.drop_duplicates("user_id").reset_index(drop=True)
        items = items.drop_duplicates("item_id").reset_index(drop=True)

        demo_cols = [c for c in ("gender", "age_group", "occupation") if c in users.columns]
        if "age" in users.columns and "age_group" not in users.columns:
            age = pd.to_numeric(users["age"], errors="coerce")
            median = float(age.median()) if age.notna().any() else 0.0
            demo = self._categorical_onehot(users, [c for c in ("gender", "occupation") if c in users.columns])
            demo = np.concatenate(
                [demo, age.fillna(median).to_numpy(dtype=np.float32).reshape(-1, 1)],
                axis=1,
            )
        else:
            demo = self._categorical_onehot(users, demo_cols)

        genre = self._genre_onehot(items)
        user_k = min(self.n_clusters, max(1, len(users)))
        item_k = min(self.n_clusters, max(1, len(items)))

        user_model = KMeans(n_clusters=user_k, random_state=self.random_state, n_init=10)
        item_model = KMeans(n_clusters=item_k, random_state=self.random_state, n_init=10)
        user_labels = user_model.fit_predict(demo)
        item_labels = item_model.fit_predict(genre)

        self.user_cluster_map = {
            _key(k): int(v) for k, v in zip(users["user_id"].tolist(), user_labels)
        }
        self.item_cluster_map = {
            _key(k): int(v) for k, v in zip(items["item_id"].tolist(), item_labels)
        }
        self.fitted = True
        return self

    def transform(self, query: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("PaperMetaClusters must be fitted first")
        return pd.DataFrame({
            "user_cluster": query["user_id"].map(lambda x: self.user_cluster_map.get(_key(x), -1)).to_numpy(dtype=np.float32),
            "item_cluster": query["item_id"].map(lambda x: self.item_cluster_map.get(_key(x), -1)).to_numpy(dtype=np.float32),
        })


def build_similarity_averages(
    prefix: pd.DataFrame,
    query: pd.DataFrame,
    users: pd.DataFrame,
    items: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Paper-style Item_Avg and U_Avg using cosine similarities.

    Operational definition (the paper does not fully specify the aggregation):
      Item_Avg(u,i) = sum_j sim(i,j) r(u,j) / sum_j sim(i,j) I(u,j)
      U_Avg(u,i)    = sum_v sim(u,v) r(v,i) / sum_v sim(u,v) I(v,i)

    Similarities and averages are computed from prefix ratings only. The query
    rows are never inserted into the rating matrix.
    """
    if len(prefix) == 0:
        raise ValueError("Similarity prefix cannot be empty")

    user_meta = users.drop_duplicates("user_id")
    item_meta = items.drop_duplicates("item_id")
    user_ids = [_key(x) for x in user_meta["user_id"].tolist()]
    item_ids = [_key(x) for x in item_meta["item_id"].tolist()]
    user_map = {v: i for i, v in enumerate(user_ids)}
    item_map = {v: i for i, v in enumerate(item_ids)}

    grouped = (
        prefix.assign(_u=prefix["user_id"].map(_key), _i=prefix["item_id"].map(_key))
        .groupby(["_u", "_i"], as_index=False)["rating"].mean()
    )
    rows = grouped["_u"].map(user_map).fillna(-1).to_numpy(dtype=np.int64)
    cols = grouped["_i"].map(item_map).fillna(-1).to_numpy(dtype=np.int64)
    ratings = grouped["rating"].to_numpy(dtype=np.float32)
    valid = (rows >= 0) & (cols >= 0)
    rating_matrix = coo_matrix(
        (ratings[valid], (rows[valid], cols[valid])),
        shape=(len(user_ids), len(item_ids)),
        dtype=np.float32,
    ).tocsr()

    global_avg = float(prefix["rating"].mean())
    if rating_matrix.nnz == 0:
        return (
            np.full(len(query), global_avg, dtype=np.float32),
            np.full(len(query), global_avg, dtype=np.float32),
            global_avg,
        )

    user_sim = cosine_similarity(rating_matrix, dense_output=True).astype(np.float32)
    item_sim = cosine_similarity(rating_matrix.T, dense_output=True).astype(np.float32)
    np.fill_diagonal(user_sim, 0.0)
    np.fill_diagonal(item_sim, 0.0)

    rating_dense = rating_matrix.toarray().astype(np.float32, copy=False)
    mask_dense = (rating_matrix != 0).toarray().astype(np.float32)

    # Similar-item ratings for every (user, target-item) pair.
    item_num = item_sim @ rating_dense.T
    item_den = item_sim @ mask_dense.T

    # Similar-user ratings for every (user, target-item) pair.
    user_num = user_sim @ rating_dense
    user_den = user_sim @ mask_dense

    q_u = query["user_id"].map(lambda x: user_map.get(_key(x), -1)).to_numpy(dtype=np.int64)
    q_i = query["item_id"].map(lambda x: item_map.get(_key(x), -1)).to_numpy(dtype=np.int64)

    item_avg = np.full(len(query), global_avg, dtype=np.float32)
    user_avg = np.full(len(query), global_avg, dtype=np.float32)
    valid_q = (q_u >= 0) & (q_i >= 0)
    qrows = np.flatnonzero(valid_q)

    if len(qrows):
        item_d = item_den[q_i[qrows], q_u[qrows]]
        item_n = item_num[q_i[qrows], q_u[qrows]]
        user_d = user_den[q_u[qrows], q_i[qrows]]
        user_n = user_num[q_u[qrows], q_i[qrows]]

        ok_item = item_d > 1e-8
        ok_user = user_d > 1e-8
        item_avg[qrows[ok_item]] = item_n[ok_item] / item_d[ok_item]
        user_avg[qrows[ok_user]] = user_n[ok_user] / user_d[ok_user]

    item_avg = np.clip(item_avg, 1.0, 5.0)
    user_avg = np.clip(user_avg, 1.0, 5.0)
    return item_avg, user_avg, global_avg


def build_paper_features(
    prefix: pd.DataFrame,
    query: pd.DataFrame,
    users: pd.DataFrame,
    items: pd.DataFrame,
    clusters: PaperMetaClusters,
    svdpp_pred: np.ndarray,
) -> pd.DataFrame:
    item_avg, user_avg, global_avg = build_similarity_averages(prefix, query, users, items)
    cluster_df = clusters.transform(query)
    result = pd.DataFrame({
        "svdpp_pred": np.asarray(svdpp_pred, dtype=np.float32),
        "item_avg": item_avg,
        "user_avg": user_avg,
        "global_avg": np.full(len(query), global_avg, dtype=np.float32),
        "item_cluster": cluster_df["item_cluster"].to_numpy(dtype=np.float32),
        "user_cluster": cluster_df["user_cluster"].to_numpy(dtype=np.float32),
    })
    result = result[PAPER_FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    result = result.fillna(global_avg)
    return result.astype(np.float32)


def assign_user_temporal_folds(frame: pd.DataFrame, n_folds: int = 5) -> np.ndarray:
    """Assign whole user-day groups to chronological folds (same-day ties stay together)."""
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    work = pd.DataFrame({
        "_row": np.arange(len(frame), dtype=np.int64),
        "_user": frame["user_id"].astype(str).to_numpy(),
        "_day": pd.to_numeric(frame["day"], errors="coerce").fillna(-1).to_numpy(),
    })
    work = work.sort_values(["_user", "_day", "_row"], kind="stable")
    work["_day_rank"] = work.groupby("_user", sort=False)["_day"].rank(method="dense").astype(np.int64) - 1
    work["_n_days"] = work.groupby("_user", sort=False)["_day"].transform("nunique").astype(np.int64)
    denom = work["_n_days"].clip(lower=1).to_numpy()
    fold = np.floor(work["_day_rank"].to_numpy() * n_folds / denom).astype(np.int64)
    fold = np.clip(fold, 0, n_folds - 1)
    result = np.empty(len(frame), dtype=np.int64)
    result[work["_row"].to_numpy()] = fold
    return result


def build_temporal_oof_features(
    frame: pd.DataFrame,
    users: pd.DataFrame,
    items: pd.DataFrame,
    clusters: PaperMetaClusters,
    device: torch.device,
    svdpp_cfg: dict,
    n_folds: int = 5,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Forward-chaining OOF by each user's chronological day groups.

    Fold 0 is warm-up. For fold k, SVD++ and similarity features use only rows
    assigned to earlier folds. This yields up to (n_folds-1)/n_folds coverage.
    """
    fold_ids = assign_user_temporal_folds(frame, n_folds=n_folds)
    feature_parts = []
    row_parts = []

    for fold in range(1, n_folds):
        target_idx = np.flatnonzero(fold_ids == fold)
        prefix_idx = np.flatnonzero(fold_ids < fold)
        if len(target_idx) == 0:
            print(f"OOF fold {fold}: no target rows; skipped")
            continue
        if len(prefix_idx) < 2:
            print(f"OOF fold {fold}: prefix too small ({len(prefix_idx)}); skipped")
            continue

        prefix = frame.iloc[prefix_idx].reset_index(drop=True)
        target = frame.iloc[target_idx].reset_index(drop=True)
        print(
            f"OOF fold {fold}/{n_folds-1}: "
            f"prefix={len(prefix):,}, target={len(target):,}"
        )
        fitted = fit_torch_svdpp(prefix, device=device, **svdpp_cfg)
        svd_pred = predict_torch_svdpp(fitted, target)
        features = build_paper_features(
            prefix, target, users, items, clusters, svd_pred
        )
        feature_parts.append(features)
        row_parts.append(target_idx)

    if not feature_parts:
        raise RuntimeError("No OOF features were generated; inspect temporal folds")
    oof_features = pd.concat(feature_parts, ignore_index=True)
    oof_rows = np.concatenate(row_parts)
    order = np.argsort(oof_rows)
    return oof_features.iloc[order].reset_index(drop=True), oof_rows[order]


def fit_xgboost_direct(x_train, y_train, cfg: dict):
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise ImportError(
            "xgboost is required. Install it in py312 with: pip install xgboost"
        ) from exc

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=int(cfg.get("n_estimators", 800)),
        learning_rate=float(cfg.get("learning_rate", 0.015)),
        max_depth=int(cfg.get("max_depth", 7)),
        subsample=float(cfg.get("subsample", 0.9)),
        colsample_bytree=float(cfg.get("colsample_bytree", 0.9)),
        reg_alpha=float(cfg.get("reg_alpha", 0.01)),
        reg_lambda=float(cfg.get("reg_lambda", 0.05)),
        gamma=float(cfg.get("gamma", 0.1)),
        min_child_weight=float(cfg.get("min_child_weight", 3)),
        random_state=int(cfg.get("random_state", 42)),
        n_jobs=int(cfg.get("n_jobs", 1)),
        tree_method=str(cfg.get("tree_method", "hist")),
        eval_metric="rmse",
    )
    model.fit(x_train, y_train, verbose=False)
    return model


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), 1.0, 5.0)
    return {
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
    }
