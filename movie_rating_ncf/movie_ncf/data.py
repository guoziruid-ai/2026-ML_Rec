from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from .dataset import RatingDataset
from .history import HistoryFeatures


def load_raw_data(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load the five CSV files supplied with the course task."""
    data_dir = Path(data_dir)
    required = ["train.csv", "test.csv", "users.csv", "items.csv", "sample_submission.csv"]
    missing = [name for name in required if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing files in {data_dir}: {missing}")
    return {
        "train": pd.read_csv(data_dir / "train.csv"),
        "test": pd.read_csv(data_dir / "test.csv"),
        "users": pd.read_csv(data_dir / "users.csv"),
        "items": pd.read_csv(data_dir / "items.csv"),
        "sample_submission": pd.read_csv(data_dir / "sample_submission.csv"),
    }


def attach_metadata(
    interactions: pd.DataFrame,
    users: pd.DataFrame,
    items: pd.DataFrame,
) -> pd.DataFrame:
    """Attach user/item metadata while preserving interaction row order."""
    frame = interactions.copy()
    frame["_row_order"] = np.arange(len(frame), dtype=np.int64)
    frame = frame.merge(users, on="user_id", how="left", validate="many_to_one")
    frame = frame.merge(items, on="item_id", how="left", validate="many_to_one")
    frame = frame.sort_values("_row_order", kind="stable").drop(columns="_row_order")
    if frame[["gender", "age_group", "occupation", "year", "genres"]].isna().any().any():
        missing = frame[["gender", "age_group", "occupation", "year", "genres"]].isna().sum()
        raise ValueError(f"Metadata join produced missing values:\n{missing}")
    return frame.reset_index(drop=True)


def per_user_temporal_split(
    frame: pd.DataFrame,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split each user chronologically; shuffle only ties sharing the same day."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1")
    required = {"id", "user_id", "day", "rating"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Input must contain columns: {sorted(required)}")
    work = frame.copy()
    rng = np.random.default_rng(seed)
    work["_tie_breaker"] = rng.random(len(work))
    work = work.sort_values(["user_id", "day", "_tie_breaker"], kind="stable")
    grouped = work.groupby("user_id", sort=False)
    counts = grouped["day"].transform("size").to_numpy()
    ranks = grouped.cumcount().to_numpy()
    val_counts = np.rint(counts * val_ratio).astype(np.int64)
    val_counts = np.where(counts >= 2, np.minimum(np.maximum(val_counts, 1), counts - 1), 0)
    train_counts = counts - val_counts
    train_mask = ranks < train_counts
    train_df = work.loc[train_mask].drop(columns="_tie_breaker").reset_index(drop=True)
    val_df = work.loc[~train_mask].drop(columns="_tie_breaker").reset_index(drop=True)
    return train_df, val_df


def split_diagnostics(train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict:
    """Summarize and assert the important properties of the internal split."""
    train_ids = set(train_df["id"])
    val_ids = set(val_df["id"])
    if train_ids.intersection(val_ids):
        raise AssertionError("Train/validation IDs overlap")
    train_users = set(train_df["user_id"])
    val_users = set(val_df["user_id"])
    unseen_users = val_users - train_users
    train_max_day = train_df.groupby("user_id")["day"].max()
    val_min_day = val_df.groupby("user_id")["day"].min()
    boundary = pd.concat([
        train_max_day.rename("train_max_day"), val_min_day.rename("val_min_day")
    ], axis=1).dropna()
    temporal_violations = int((boundary["train_max_day"] > boundary["val_min_day"]).sum())
    if temporal_violations:
        raise AssertionError(f"Found {temporal_violations} user-level temporal violations")
    train_items = set(train_df["item_id"])
    cold_item_mask = ~val_df["item_id"].isin(train_items)
    cold_item_ids = val_df.loc[cold_item_mask, "item_id"].nunique()
    return {
        "train_rows": int(len(train_df)), "val_rows": int(len(val_df)),
        "train_users": int(train_df["user_id"].nunique()),
        "val_users": int(val_df["user_id"].nunique()),
        "unseen_val_users": int(len(unseen_users)),
        "train_items": int(train_df["item_id"].nunique()),
        "unseen_val_items": int(cold_item_ids),
        "cold_item_rows": int(cold_item_mask.sum()),
        "cold_item_ratio": float(cold_item_mask.mean()),
        "temporal_boundary_users_checked": int(len(boundary)),
        "temporal_violations": temporal_violations,
        "train_day_min": int(train_df["day"].min()),
        "train_day_max": int(train_df["day"].max()),
        "val_day_min": int(val_df["day"].min()),
        "val_day_max": int(val_df["day"].max()),
    }


class FeatureProcessor:
    """Fit feature vocabularies/statistics on fit rows only, then transform queries.

    Temporal-bias metadata (time-bin edges and per-user mean day) is also fit only
    on the fitting interactions. Validation/test timestamps are clipped to the
    fitted time range and never participate in fitting those statistics.
    """

    CATEGORICAL_COLUMNS = ("gender", "age_group", "occupation", "year")

    def __init__(self, preprocessing: dict | None = None, temporal_bias: dict | None = None):
        self.preprocessing = dict(preprocessing or {})
        self.temporal_bias = dict(temporal_bias or {})
        allowed = {
            "categorical_encoding": {"embedding", "onehot"},
            "year_encoding": {"embedding", "numeric", "both", "none", "onehot", "decade", "decade_embedding", "year_decade"},
            "day_transform": {"log_zscore", "zscore", "minmax"},
            "genre_encoding": {"projection", "direct"},
            "id_mode": {"both", "user", "item", "none"},
            "side_mode": {"all", "none"},
            "history_mode": {"none", "counts", "stats", "genre"},
        }
        for key, value in self.preprocessing.items():
            if key not in allowed or value not in allowed[key]:
                raise ValueError(f"Invalid preprocessing option: {key}={value}")
        self.temporal_enabled = bool(self.temporal_bias.get("enabled", False))
        self.temporal_num_bins = int(self.temporal_bias.get("num_bins", 12))
        self.temporal_scale_days = float(self.temporal_bias.get("scale_days", 365.0))
        self.temporal_beta = float(self.temporal_bias.get("beta", 0.5))
        if self.temporal_enabled:
            if self.temporal_num_bins < 1:
                raise ValueError("temporal_bias.num_bins must be >= 1")
            if not np.isfinite(self.temporal_scale_days) or self.temporal_scale_days <= 0:
                raise ValueError("temporal_bias.scale_days must be finite and positive")
            if not np.isfinite(self.temporal_beta) or self.temporal_beta <= 0:
                raise ValueError("temporal_bias.beta must be finite and positive")

        self.year_mean, self.year_std = 0.0, 1.0
        self.history = None
        self.decade_map = {}
        self.user_id_map: dict[str, int] = {}
        self.item_id_map: dict[str, int] = {}
        self.category_maps: dict[str, dict[str, int]] = {}
        self.genre_to_index: dict[str, int] = {}
        self.day_mean: float = 0.0
        self.day_std: float = 1.0
        self.time_bin_edges: list[float] = []
        self.user_mean_day: dict[str, float] = {}
        self.global_mean_day: float = 0.0
        self.fitted: bool = False

    @staticmethod
    def _make_map(values) -> dict[str, int]:
        vals = sorted({str(v) for v in values if pd.notna(v)})
        return {value: idx + 1 for idx, value in enumerate(vals)}

    @staticmethod
    def _normalise_year(value) -> str:
        if pd.isna(value):
            return "UNK"
        try:
            return str(int(value))
        except (TypeError, ValueError):
            return str(value)

    def fit(self, fit_frame: pd.DataFrame, users: pd.DataFrame, items: pd.DataFrame) -> "FeatureProcessor":
        self.history = None
        self.user_id_map = self._make_map(fit_frame["user_id"])
        self.item_id_map = self._make_map(fit_frame["item_id"])
        self.category_maps = {
            "gender": self._make_map(users["gender"].astype(str)),
            "age_group": self._make_map(users["age_group"].astype(str)),
            "occupation": self._make_map(users["occupation"].astype(str)),
            "year": self._make_map(items["year"].map(self._normalise_year)),
        }
        genres = set()
        for value in items["genres"].fillna("").astype(str):
            genres.update(g for g in value.split("|") if g)
        self.genre_to_index = {g: i for i, g in enumerate(sorted(genres))}

        day = self._day_values(fit_frame)
        if self.preprocessing.get("day_transform") == "minmax":
            self.day_mean = float(day.min())
            self.day_std = float(day.max() - day.min())
        else:
            self.day_mean = float(day.mean())
            self.day_std = float(day.std())
        year = fit_frame["year"].to_numpy(dtype=np.float32)
        self.year_mean = float(year.mean())
        self.year_std = max(float(year.std()), 1e-8)
        if self.day_std < 1e-8:
            self.day_std = 1.0
        self.decade_map = self._make_map((items["year"].astype(int) // 10) * 10)

        if self.temporal_enabled:
            raw_days = fit_frame["day"].to_numpy(dtype=np.float64)
            min_day, max_day = float(raw_days.min()), float(raw_days.max())
            # Equal-width bins are based only on fit timestamps. The right edge is
            # exclusive and future validation/test days are clamped to the last bin.
            if self.temporal_num_bins > 1:
                self.time_bin_edges = np.linspace(
                    min_day, max_day + max(1e-8, abs(max_day) * 1e-10),
                    self.temporal_num_bins + 1,
                )[1:-1].astype(float).tolist()
            else:
                self.time_bin_edges = []
            grouped_days = fit_frame.groupby("user_id", sort=False)["day"].mean()
            self.user_mean_day = {str(k): float(v) for k, v in grouped_days.items()}
            self.global_mean_day = float(raw_days.mean())

        self.fitted = True
        mode = self.preprocessing.get("history_mode", "none")
        if mode != "none":
            genres = self.transform(fit_frame)["genres"]
            self.history = HistoryFeatures(mode).fit(fit_frame, genres)
        return self

    def _day_values(self, frame):
        day = frame["day"].to_numpy(dtype=np.float32)
        if self.preprocessing.get("day_transform", "log_zscore") == "log_zscore":
            return np.log1p(np.clip(day, 0, None))
        return day

    @property
    def cardinalities(self) -> dict[str, int]:
        if not self.fitted:
            raise RuntimeError("FeatureProcessor must be fitted first")
        return {
            "user_id": len(self.user_id_map) + 1,
            "item_id": len(self.item_id_map) + 1,
            "gender": len(self.category_maps["gender"]) + 1,
            "age_group": len(self.category_maps["age_group"]) + 1,
            "occupation": len(self.category_maps["occupation"]) + 1,
            "year": len(self.category_maps["year"]) + 1,
            "genres": len(self.genre_to_index),
            "decade": len(self.decade_map) + 1,
            "history": {"none": 0, "counts": 2, "stats": 6, "genre": 6 + len(self.genre_to_index)}[
                self.preprocessing.get("history_mode", "none")
            ],
        }

    def transform(self, frame: pd.DataFrame, training: bool = False) -> dict[str, np.ndarray]:
        if not self.fitted:
            raise RuntimeError("FeatureProcessor must be fitted first")

        def encode(series: pd.Series, mapping: dict[str, int]) -> np.ndarray:
            return series.astype(str).map(mapping).fillna(0).to_numpy(dtype=np.int64)

        features = {
            "user_id": encode(frame["user_id"], self.user_id_map),
            "item_id": encode(frame["item_id"], self.item_id_map),
            "gender": encode(frame["gender"], self.category_maps["gender"]),
            "age_group": encode(frame["age_group"], self.category_maps["age_group"]),
            "occupation": encode(frame["occupation"], self.category_maps["occupation"]),
            "year": encode(frame["year"].map(self._normalise_year), self.category_maps["year"]),
        }
        n = len(frame)
        genre_matrix = np.zeros((n, len(self.genre_to_index)), dtype=np.float32)
        cache: dict[str, np.ndarray] = {}
        genre_values = frame["genres"].fillna("").astype(str).to_numpy()
        for row, value in enumerate(genre_values):
            vector = cache.get(value)
            if vector is None:
                vector = np.zeros(len(self.genre_to_index), dtype=np.float32)
                for genre in value.split("|"):
                    idx = self.genre_to_index.get(genre)
                    if idx is not None:
                        vector[idx] = 1.0
                cache[value] = vector
            genre_matrix[row] = vector
        features["genres"] = genre_matrix

        day_norm = (self._day_values(frame) - self.day_mean) / self.day_std
        if self.preprocessing.get("year_encoding", "embedding") in ("numeric", "both"):
            year = frame["year"].to_numpy(dtype=np.float32)
            features["year_numeric"] = ((year - self.year_mean) / self.year_std).astype(np.float32).reshape(-1, 1)
        features["day"] = day_norm.astype(np.float32).reshape(-1, 1)
        if self.preprocessing.get("year_encoding") in ("decade", "decade_embedding", "year_decade"):
            features["decade"] = encode((frame["year"].astype(int) // 10) * 10, self.decade_map)
        if self.temporal_enabled:
            raw_days = frame["day"].to_numpy(dtype=np.float64)
            buckets = np.searchsorted(np.asarray(self.time_bin_edges, dtype=np.float64), raw_days, side="right")
            features["time_bucket"] = np.clip(buckets, 0, self.temporal_num_bins - 1).astype(np.int64)
            user_means = frame["user_id"].astype(str).map(self.user_mean_day).fillna(self.global_mean_day).to_numpy(dtype=np.float64)
            delta = (raw_days - user_means) / self.temporal_scale_days
            dev = np.sign(delta) * np.power(np.abs(delta), self.temporal_beta)
            features["user_day_dev"] = dev.astype(np.float32)
        if self.history is not None:
            features["history"] = self.history.transform(frame, genre_matrix, training=training)
        return features

    def to_dict(self) -> dict:
        return {
            "user_id_map": self.user_id_map,
            "item_id_map": self.item_id_map,
            "category_maps": self.category_maps,
            "genre_to_index": self.genre_to_index,
            "preprocessing": self.preprocessing,
            "temporal_bias": self.temporal_bias,
            "time_bin_edges": self.time_bin_edges,
            "user_mean_day": self.user_mean_day,
            "global_mean_day": self.global_mean_day,
            "decade_map": self.decade_map,
            "history": self.history.to_dict() if self.history is not None else None,
            "year_mean": self.year_mean,
            "year_std": self.year_std,
            "day_mean": self.day_mean,
            "day_std": self.day_std,
            "fitted": self.fitted,
        }

    @classmethod
    def from_dict(cls, state: dict) -> "FeatureProcessor":
        obj = cls(state.get("preprocessing", {}), state.get("temporal_bias", {}))
        obj.decade_map = state.get("decade_map", {})
        obj.history = HistoryFeatures.from_dict(state["history"]) if state.get("history") else None
        obj.year_mean = float(state.get("year_mean", 0.0))
        obj.year_std = float(state.get("year_std", 1.0))
        obj.user_id_map = {str(k): int(v) for k, v in state["user_id_map"].items()}
        obj.item_id_map = {str(k): int(v) for k, v in state["item_id_map"].items()}
        obj.category_maps = {
            col: {str(k): int(v) for k, v in mapping.items()}
            for col, mapping in state["category_maps"].items()
        }
        obj.genre_to_index = {str(k): int(v) for k, v in state["genre_to_index"].items()}
        obj.day_mean = float(state["day_mean"])
        obj.day_std = float(state["day_std"])
        obj.time_bin_edges = [float(x) for x in state.get("time_bin_edges", [])]
        obj.user_mean_day = {str(k): float(v) for k, v in state.get("user_mean_day", {}).items()}
        obj.global_mean_day = float(state.get("global_mean_day", 0.0))
        obj.fitted = bool(state["fitted"])
        return obj

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "FeatureProcessor":
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(state)


def make_dataset(frame: pd.DataFrame, processor: FeatureProcessor, training: bool = False) -> RatingDataset:
    features = processor.transform(frame, training=training)
    ratings = frame["rating"].to_numpy(dtype=np.float32) if "rating" in frame.columns else None
    return RatingDataset(features, ratings)
