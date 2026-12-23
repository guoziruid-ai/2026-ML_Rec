from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F


def _key(value) -> str:
    if pd.isna(value):
        return "UNK"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _safe_name(value) -> str:
    value = re.sub(r"[^0-9A-Za-z_]+", "_", str(value)).strip("_")
    return value or "unknown"


def _year_key(value) -> str:
    if pd.isna(value):
        return "UNK"
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return str(value)


def assign_temporal_folds(frame: pd.DataFrame, n_folds: int = 5) -> np.ndarray:
    """Assign whole user-day groups to chronological folds.

    A user's rows from the same day are never split across folds. Fold 0 is the
    initial history prefix; folds 1..K-1 are predicted by models trained only on
    earlier folds for each user.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    required = {"user_id", "day"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(frame.columns))}")
    work = frame[["user_id", "day"]].copy()
    work["_pos"] = np.arange(len(work), dtype=np.int64)
    day_counts = (
        work.groupby(["user_id", "day"], sort=False, as_index=False)
        .size()
        .sort_values(["user_id", "day"], kind="stable")
    )
    day_counts["_before"] = (
        day_counts.groupby("user_id", sort=False)["size"].cumsum()
        - day_counts["size"]
    )
    totals = day_counts.groupby("user_id", sort=False)["size"].transform("sum")
    fold = np.floor(day_counts["_before"].to_numpy() / np.maximum(totals.to_numpy(), 1) * n_folds)
    day_counts["_fold"] = np.minimum(fold.astype(np.int64), n_folds - 1)
    mapping = day_counts.set_index(["user_id", "day"])["_fold"]
    keys = pd.MultiIndex.from_frame(work[["user_id", "day"]])
    result = mapping.reindex(keys).to_numpy(dtype=np.int64)
    if np.any((result < 0) | (result >= n_folds)):
        raise AssertionError("Invalid temporal fold assignment")
    return result


class TorchSVDPP(nn.Module):
    """Full-batch PyTorch SVD++ with sparse user-history aggregation."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        history_matrix: torch.Tensor,
        user_degree: torch.Tensor,
        user_seen: torch.Tensor,
        item_seen: torch.Tensor,
        global_mean: float,
        factors: int = 32,
        init_std: float = 0.05,
    ):
        super().__init__()
        self.user_factors = nn.Embedding(n_users, factors)
        self.item_factors = nn.Embedding(n_items, factors)
        self.implicit_factors = nn.Embedding(n_items, factors)
        self.user_bias = nn.Embedding(n_users, 1)
        self.item_bias = nn.Embedding(n_items, 1)
        nn.init.normal_(self.user_factors.weight, std=init_std)
        nn.init.normal_(self.item_factors.weight, std=init_std)
        nn.init.normal_(self.implicit_factors.weight, std=init_std)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)
        self.register_buffer("history_matrix", history_matrix.coalesce())
        self.register_buffer("user_degree", user_degree.float())
        self.register_buffer("user_seen", user_seen.float())
        self.register_buffer("item_seen", item_seen.float())
        self.register_buffer("global_mean", torch.tensor(float(global_mean), dtype=torch.float32))

    def history_vectors(self) -> torch.Tensor:
        summed = torch.sparse.mm(self.history_matrix, self.implicit_factors.weight)
        scale = self.user_degree.clamp_min(1.0).sqrt().unsqueeze(1)
        return summed / scale

    def forward_with_history(
        self, users: torch.Tensor, items: torch.Tensor, history_vectors: torch.Tensor
    ) -> torch.Tensor:
        u_mask = self.user_seen[users].unsqueeze(1)
        i_mask = self.item_seen[items].unsqueeze(1)
        pu = self.user_factors(users) * u_mask
        qi = self.item_factors(items) * i_mask
        bu = self.user_bias(users).squeeze(-1) * self.user_seen[users]
        bi = self.item_bias(items).squeeze(-1) * self.item_seen[items]
        implicit = history_vectors[users]
        return self.global_mean + bu + bi + (qi * (pu + implicit)).sum(dim=1)

    def forward(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        return self.forward_with_history(users, items, self.history_vectors())


@dataclass
class SVDPPFitResult:
    model: TorchSVDPP
    user_to_index: dict[str, int]
    item_to_index: dict[str, int]
    device: torch.device


def fit_svdpp(
    train_frame: pd.DataFrame,
    users_meta: pd.DataFrame,
    items_meta: pd.DataFrame,
    device: torch.device,
    factors: int = 32,
    epochs: int = 30,
    learning_rate: float = 0.005,
    regularization: float = 0.05,
    seed: int = 42,
    log_every: int = 5,
) -> SVDPPFitResult:
    """Fit SVD++ on a prefix. Item/user vocabularies come from metadata only."""
    if train_frame.empty:
        raise ValueError("SVD++ needs a non-empty training prefix")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    user_values = sorted({_key(v) for v in users_meta["user_id"].tolist()})
    item_values = sorted({_key(v) for v in items_meta["item_id"].tolist()})
    user_to_index = {v: i + 1 for i, v in enumerate(user_values)}
    item_to_index = {v: i + 1 for i, v in enumerate(item_values)}
    n_users, n_items = len(user_to_index) + 1, len(item_to_index) + 1

    u = train_frame["user_id"].map(lambda x: user_to_index.get(_key(x), 0)).to_numpy(np.int64)
    i = train_frame["item_id"].map(lambda x: item_to_index.get(_key(x), 0)).to_numpy(np.int64)
    y = train_frame["rating"].to_numpy(np.float32)
    if np.any(u == 0) or np.any(i == 0):
        raise ValueError("Training IDs are absent from metadata vocabularies")

    unique_pairs = pd.DataFrame({"u": u, "i": i}).drop_duplicates()
    hist_u = unique_pairs["u"].to_numpy(np.int64)
    hist_i = unique_pairs["i"].to_numpy(np.int64)
    indices = torch.tensor(np.vstack([hist_u, hist_i]), dtype=torch.long, device=device)
    values = torch.ones(len(hist_u), dtype=torch.float32, device=device)
    history_matrix = torch.sparse_coo_tensor(
        indices, values, size=(n_users, n_items), device=device
    ).coalesce()
    user_degree = torch.bincount(
        torch.tensor(hist_u, dtype=torch.long, device=device), minlength=n_users
    ).float()
    user_seen = (user_degree > 0).float()
    item_seen = torch.zeros(n_items, dtype=torch.float32, device=device)
    item_seen[torch.tensor(hist_i, dtype=torch.long, device=device)] = 1.0

    model = TorchSVDPP(
        n_users=n_users,
        n_items=n_items,
        history_matrix=history_matrix,
        user_degree=user_degree,
        user_seen=user_seen,
        item_seen=item_seen,
        global_mean=float(np.mean(y)),
        factors=factors,
    ).to(device)

    users_t = torch.tensor(u, dtype=torch.long, device=device)
    items_t = torch.tensor(i, dtype=torch.long, device=device)
    ratings_t = torch.tensor(y, dtype=torch.float32, device=device)
    active_users = torch.unique(users_t)
    active_items = torch.unique(items_t)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    model.train()
    for epoch in range(1, int(epochs) + 1):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(users_t, items_t)
        mse = F.mse_loss(prediction, ratings_t)
        reg = (
            model.user_factors(active_users).square().sum(dim=1).mean()
            + model.item_factors(active_items).square().sum(dim=1).mean()
            + model.implicit_factors(active_items).square().sum(dim=1).mean()
            + model.user_bias(active_users).square().mean()
            + model.item_bias(active_items).square().mean()
        )
        loss = mse + regularization * reg
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite SVD++ loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if log_every and (epoch == 1 or epoch % log_every == 0 or epoch == epochs):
            rmse = float(torch.sqrt(mse.detach()).cpu())
            print(f"    SVD++ epoch {epoch:02d}/{epochs} | train RMSE={rmse:.5f}")

    return SVDPPFitResult(model, user_to_index, item_to_index, device)


@torch.inference_mode()
def predict_svdpp(
    fitted: SVDPPFitResult, frame: pd.DataFrame, batch_size: int = 32768
) -> np.ndarray:
    model = fitted.model
    model.eval()
    users = frame["user_id"].map(lambda x: fitted.user_to_index.get(_key(x), 0)).to_numpy(np.int64)
    items = frame["item_id"].map(lambda x: fitted.item_to_index.get(_key(x), 0)).to_numpy(np.int64)
    users_t = torch.tensor(users, dtype=torch.long, device=fitted.device)
    items_t = torch.tensor(items, dtype=torch.long, device=fitted.device)
    history = model.history_vectors()
    outputs = []
    for start in range(0, len(frame), batch_size):
        end = min(start + batch_size, len(frame))
        pred = model.forward_with_history(users_t[start:end], items_t[start:end], history)
        outputs.append(pred.clamp(1.0, 5.0).cpu().numpy())
    return np.concatenate(outputs) if outputs else np.empty(0, dtype=np.float32)


class HCFMetaFeatureBuilder:
    """Static HCF features plus strictly earlier-than-target temporal statistics."""

    USER_CATEGORICAL = ("gender", "age_group", "occupation")

    def __init__(self, users: pd.DataFrame, items: pd.DataFrame, n_clusters: int = 5, seed: int = 42):
        from sklearn.cluster import KMeans

        self.seed = int(seed)
        self.n_clusters = int(n_clusters)
        self.user_categories = {
            c: sorted(users[c].fillna("UNK").astype(str).unique().tolist())
            for c in self.USER_CATEGORICAL
        }
        self.year_categories = sorted(items["year"].map(_year_key).unique().tolist())
        genre_set = set()
        for value in items["genres"].fillna("").astype(str):
            genre_set.update(g for g in value.split("|") if g)
        self.genre_names = sorted(genre_set)
        self.genre_to_index = {g: j for j, g in enumerate(self.genre_names)}
        self.decade_categories = sorted(
            {str((int(float(v)) // 10) * 10) for v in items["year"].dropna().tolist()}
        )

        user_matrix = self._user_static_matrix(users)
        item_matrix = self._genre_matrix(items["genres"].fillna("").astype(str).to_numpy())
        self.user_cluster = self._fit_clusters(users["user_id"].tolist(), user_matrix, KMeans)
        self.item_cluster = self._fit_clusters(items["item_id"].tolist(), item_matrix, KMeans)
        self.user_ids = {_key(v) for v in users["user_id"].tolist()}
        self.item_ids = {_key(v) for v in items["item_id"].tolist()}

    def _user_static_matrix(self, frame: pd.DataFrame) -> np.ndarray:
        blocks = []
        for col in self.USER_CATEGORICAL:
            values = frame[col].fillna("UNK").astype(str).to_numpy()
            cats = self.user_categories[col]
            blocks.append(np.column_stack([(values == c).astype(np.float32) for c in cats]))
        return np.concatenate(blocks, axis=1).astype(np.float32)

    def _genre_matrix(self, values: np.ndarray) -> np.ndarray:
        out = np.zeros((len(values), len(self.genre_names)), dtype=np.float32)
        for row, value in enumerate(values):
            for genre in str(value).split("|"):
                idx = self.genre_to_index.get(genre)
                if idx is not None:
                    out[row, idx] = 1.0
        return out

    def _fit_clusters(self, ids, matrix: np.ndarray, kmeans_cls) -> dict[str, int]:
        if len(matrix) == 0:
            return {}
        unique_rows = np.unique(matrix, axis=0)
        k = min(self.n_clusters, len(unique_rows), len(matrix))
        if k <= 1:
            labels = np.zeros(len(matrix), dtype=np.int64)
        else:
            km = kmeans_cls(n_clusters=k, random_state=self.seed, n_init=10)
            labels = km.fit_predict(matrix).astype(np.int64)
        return {_key(v): int(label) for v, label in zip(ids, labels)}

    def transform(
        self,
        prefix: pd.DataFrame,
        target: pd.DataFrame,
        ncf_prediction: np.ndarray,
        svdpp_prediction: np.ndarray,
        alpha: float = 20.0,
        user_bias_reg: float = 25.0,
        item_bias_reg: float = 25.0,
    ) -> pd.DataFrame:
        if len(target) != len(ncf_prediction) or len(target) != len(svdpp_prediction):
            raise ValueError("Base predictions must align exactly with target rows")
        prefix = prefix.reset_index(drop=True)
        target = target.reset_index(drop=True)
        n = len(target)
        global_mean_vec, global_second_vec = self._global_prior(prefix, target)
        features: dict[str, np.ndarray] = {}

        # Base model outputs and their disagreement.
        ncf = np.asarray(ncf_prediction, dtype=np.float32)
        svdpp = np.asarray(svdpp_prediction, dtype=np.float32)
        features["ncf_prediction"] = ncf
        features["svdpp_prediction"] = svdpp
        features["base_prediction_mean"] = (ncf + svdpp) / 2.0
        features["base_prediction_gap"] = ncf - svdpp
        features["base_prediction_abs_gap"] = np.abs(ncf - svdpp)

        # Static demographic features (one-hot, not ordinal codes).
        for col, cats in self.user_categories.items():
            values = target[col].fillna("UNK").astype(str).to_numpy()
            for cat in cats:
                features[f"user_{col}_{_safe_name(cat)}"] = (values == cat).astype(np.float32)

        # Static item year is categorical, not a linear numeric variable.
        year_values = target["year"].map(_year_key).to_numpy()
        for year in self.year_categories:
            features[f"item_year_{_safe_name(year)}"] = (year_values == year).astype(np.float32)
        decade_values = np.asarray([
            str((int(float(v)) // 10) * 10) if pd.notna(v) else "UNK"
            for v in target["year"].tolist()
        ])
        for decade in self.decade_categories:
            features[f"item_decade_{_safe_name(decade)}"] = (decade_values == decade).astype(np.float32)

        target_genres = self._genre_matrix(target["genres"].fillna("").astype(str).to_numpy())
        for j, genre in enumerate(self.genre_names):
            features[f"item_genre_{_safe_name(genre)}"] = target_genres[:, j]

        u_cluster = np.asarray([self.user_cluster.get(_key(v), -1) for v in target["user_id"]])
        i_cluster = np.asarray([self.item_cluster.get(_key(v), -1) for v in target["item_id"]])
        for c in range(self.n_clusters):
            features[f"user_cluster_{c}"] = (u_cluster == c).astype(np.float32)
            features[f"item_cluster_{c}"] = (i_cluster == c).astype(np.float32)
        features["user_cluster_unknown"] = (u_cluster < 0).astype(np.float32)
        features["item_cluster_unknown"] = (i_cluster < 0).astype(np.float32)

        day = target["day"].to_numpy(np.float32)
        features["target_day"] = day
        features["target_log_day"] = np.log1p(np.clip(day, 0, None))

        # Causal per-user statistics. Same-day history is deliberately excluded:
        # source data only has day-level timestamps, not an intra-day order.
        user_stats, user_genre_pref, user_genre_count, target_affinity = self._entity_stats(
            prefix, target, "user_id", target_genres, with_genres=True,
            global_mean=global_mean_vec, global_second=global_second_vec, alpha=alpha,
        )
        item_stats, _, _, _ = self._entity_stats(
            prefix, target, "item_id", None, with_genres=False,
            global_mean=global_mean_vec, global_second=global_second_vec, alpha=alpha,
        )
        for name, values in user_stats.items():
            features[f"user_{name}"] = values
        for name, values in item_stats.items():
            features[f"item_{name}"] = values
        features["user_count_log"] = np.log1p(user_stats["count"])
        features["item_count_log"] = np.log1p(item_stats["count"])
        features["user_target_genre_affinity"] = target_affinity
        for j, genre in enumerate(self.genre_names):
            features[f"user_genre_mean_{_safe_name(genre)}"] = user_genre_pref[:, j]
            features[f"user_genre_count_{_safe_name(genre)}"] = np.log1p(user_genre_count[:, j])

        u_count = user_stats["count"]
        i_count = item_stats["count"]
        u_mean = user_stats["mean"]
        i_mean = item_stats["mean"]
        u_bias = (u_mean - global_mean_vec) * u_count / (u_count + float(user_bias_reg))
        i_bias = (i_mean - global_mean_vec) * i_count / (i_count + float(item_bias_reg))
        features["prefix_global_mean"] = global_mean_vec
        features["baseline_bias_prediction"] = global_mean_vec + u_bias + i_bias
        features["user_item_bias_interaction"] = u_bias * i_bias

        result = pd.DataFrame(features).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        result = result.astype(np.float32)
        if not np.isfinite(result.to_numpy()).all():
            raise ValueError("HCF feature matrix contains non-finite values")
        return result

    def _global_prior(self, prefix: pd.DataFrame, target: pd.DataFrame):
        """Global mean/second moment using only days strictly before each target day."""
        n = len(target)
        if prefix.empty:
            return (
                np.full(n, 3.5, dtype=np.float32),
                np.full(n, 12.25, dtype=np.float32),
            )
        daily = prefix.groupby("day", sort=True)["rating"].agg(["count", "sum"])
        daily["sum_sq"] = prefix.assign(_y2=prefix["rating"].astype(float) ** 2).groupby("day")["_y2"].sum()
        days = daily.index.to_numpy(np.float64)
        c_count = np.concatenate([[0.0], np.cumsum(daily["count"].to_numpy(np.float64))])
        c_sum = np.concatenate([[0.0], np.cumsum(daily["sum"].to_numpy(np.float64))])
        c_sum_sq = np.concatenate([[0.0], np.cumsum(daily["sum_sq"].to_numpy(np.float64))])
        target_days = target["day"].to_numpy(np.float64)
        cut = np.searchsorted(days, target_days, side="left")
        count = c_count[cut]
        mean = np.divide(c_sum[cut], count, out=np.full(n, 3.5), where=count > 0)
        second = np.divide(c_sum_sq[cut], count, out=np.full(n, 12.25), where=count > 0)
        return mean.astype(np.float32), second.astype(np.float32)

    def _entity_stats(
        self,
        prefix: pd.DataFrame,
        target: pd.DataFrame,
        key: str,
        target_genres: np.ndarray | None,
        with_genres: bool,
        global_mean: np.ndarray,
        global_second: np.ndarray,
        alpha: float,
    ):
        n = len(target)
        names = (
            ["count", "mean", "std", "last_rating", "recent5_mean", "recent20_mean",
             "trend", "days_since_last", "has_history"]
            if key == "user_id"
            else ["count", "mean", "std", "last_rating", "recent5_mean",
                  "days_since_last", "has_history"]
        )
        stats = {name: np.zeros(n, dtype=np.float32) for name in names}
        prior_mean = np.asarray(global_mean, dtype=np.float32)
        prior_second = np.asarray(global_second, dtype=np.float32)
        stats["mean"] = prior_mean.copy()
        stats["std"] = np.sqrt(np.maximum(prior_second - prior_mean**2, 0.0)).astype(np.float32)
        stats["last_rating"] = prior_mean.copy()
        stats["recent5_mean"] = prior_mean.copy()
        if key == "user_id":
            stats["recent20_mean"] = prior_mean.copy()

        genre_pref = np.repeat(prior_mean[:, None], len(self.genre_names), axis=1)
        genre_count = np.zeros((n, len(self.genre_names)), dtype=np.float32)
        affinity = prior_mean.copy()

        prefix_groups = {
            _key(k): g.sort_values(["day", "id"], kind="stable").reset_index(drop=True)
            for k, g in prefix.groupby(key, sort=False)
        }
        target_groups = target.groupby(key, sort=False).indices
        for entity, positions in target_groups.items():
            pos_idx = np.asarray(positions, dtype=np.int64)
            hist = prefix_groups.get(_key(entity))
            if hist is None or hist.empty:
                continue
            hist_days = hist["day"].to_numpy(np.float64)
            hist_y = hist["rating"].to_numpy(np.float64)
            target_days = target.iloc[pos_idx]["day"].to_numpy(np.float64)
            # side='left' enforces strict day < target_day, excluding ambiguous ties.
            cut = np.searchsorted(hist_days, target_days, side="left")
            cum = np.concatenate([[0.0], np.cumsum(hist_y)])
            cum2 = np.concatenate([[0.0], np.cumsum(hist_y * hist_y)])
            count = cut.astype(np.float64)
            sums = cum[cut]
            prior = prior_mean[pos_idx].astype(np.float64)
            prior2 = prior_second[pos_idx].astype(np.float64)
            means = np.divide(sums, count, out=prior.copy(), where=count > 0)
            second = np.divide(cum2[cut], count, out=prior2.copy(), where=count > 0)
            std = np.sqrt(np.maximum(second - means**2, 0.0))
            last_idx = np.maximum(cut - 1, 0)
            last = np.where(cut > 0, hist_y[last_idx], prior)
            start5 = np.maximum(cut - 5, 0)
            recent5_count = cut - start5
            recent5 = np.divide(
                cum[cut] - cum[start5], recent5_count,
                out=prior.copy(), where=recent5_count > 0,
            )
            stats["count"][pos_idx] = count.astype(np.float32)
            stats["mean"][pos_idx] = means.astype(np.float32)
            stats["std"][pos_idx] = std.astype(np.float32)
            stats["last_rating"][pos_idx] = last.astype(np.float32)
            stats["recent5_mean"][pos_idx] = recent5.astype(np.float32)
            stats["has_history"][pos_idx] = (cut > 0).astype(np.float32)
            if key == "user_id":
                start20 = np.maximum(cut - 20, 0)
                recent20_count = cut - start20
                recent20 = np.divide(
                    cum[cut] - cum[start20], recent20_count,
                    out=prior.copy(), where=recent20_count > 0,
                )
                stats["recent20_mean"][pos_idx] = recent20.astype(np.float32)
                stats["trend"][pos_idx] = (recent5 - means).astype(np.float32)
            last_day = np.where(cut > 0, hist_days[last_idx], target_days)
            stats["days_since_last"][pos_idx] = np.maximum(target_days - last_day, 0).astype(np.float32)

            if with_genres and target_genres is not None:
                hist_genres = self._genre_matrix(hist["genres"].fillna("").astype(str).to_numpy()).astype(np.float64)
                gcum = np.vstack([np.zeros((1, hist_genres.shape[1])), np.cumsum(hist_genres, axis=0)])
                gsum = np.vstack([
                    np.zeros((1, hist_genres.shape[1])),
                    np.cumsum(hist_genres * hist_y[:, None], axis=0),
                ])
                g_count = gcum[cut]
                g_sum = gsum[cut]
                pref = (g_sum + alpha * prior[:, None]) / (g_count + alpha)
                genre_pref[pos_idx] = pref.astype(np.float32)
                genre_count[pos_idx] = g_count.astype(np.float32)
                row_genres = target_genres[pos_idx]
                denom = np.maximum(row_genres.sum(axis=1), 1.0)
                affinity[pos_idx] = ((pref * row_genres).sum(axis=1) / denom).astype(np.float32)

        return stats, genre_pref, genre_count, affinity
