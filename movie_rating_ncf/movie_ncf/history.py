"""Strict temporal-prefix historical features.

Every query row only sees fit interactions whose day is strictly earlier than
the query day. Same-day records are excluded because the source data has
day-level (not event-level) timestamps and their within-day order is unknown.

The ``training`` argument is retained for API compatibility, but labels on
query rows are never used to construct features.
"""
from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
import pandas as pd


class HistoryFeatures:
    """Causal user/item history statistics built from a fixed fit partition.

    Modes preserve the feature dimensions of the previous implementation:
      * counts: 2 features (user/item history count)
      * stats:  6 features (count, smoothed mean, smoothed std per entity)
      * genre:  6 + n_genres features (stats + user genre preference)

    For a query at day ``t``, an interaction at day ``d`` contributes iff
    ``d < t``. This applies equally to fit, validation and test queries.
    """

    FORMAT_VERSION = 2
    FALLBACK_MEAN = 3.0
    FALLBACK_SECOND_MOMENT = 10.0

    def __init__(self, mode: str, alpha: float = 20.0):
        if mode not in ("counts", "stats", "genre"):
            raise ValueError(mode)
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and > 0")
        self.mode = mode
        self.alpha = float(alpha)
        self._fitted = False

    @staticmethod
    def _numeric_days(frame: pd.DataFrame) -> np.ndarray:
        if "day" not in frame:
            raise ValueError("HistoryFeatures requires a 'day' column")
        days = pd.to_numeric(frame["day"], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(days).all():
            raise ValueError("HistoryFeatures requires finite numeric day values")
        return days

    @staticmethod
    def _build_entity_tables(
        codes: np.ndarray, days: np.ndarray, ratings: np.ndarray
    ) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Build per-code daily cumulative (count, sum, sumsq) arrays."""
        if len(codes) == 0:
            return {}
        order = np.lexsort((days, codes))
        sorted_codes = codes[order]
        starts = np.r_[0, np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1]
        ends = np.r_[starts[1:], len(order)]
        result = {}
        for start, end in zip(starts, ends):
            idx = order[start:end]
            code = int(sorted_codes[start])
            local_days = days[idx]
            unique_days, inverse = np.unique(local_days, return_inverse=True)
            daily_count = np.bincount(inverse).astype(np.int64)
            daily_sum = np.bincount(inverse, weights=ratings[idx]).astype(np.float64)
            daily_sumsq = np.bincount(
                inverse, weights=(ratings[idx] * ratings[idx])
            ).astype(np.float64)
            result[code] = (
                unique_days.astype(np.float64, copy=False),
                np.cumsum(daily_count, dtype=np.int64),
                np.cumsum(daily_sum, dtype=np.float64),
                np.cumsum(daily_sumsq, dtype=np.float64),
            )
        return result

    @staticmethod
    def _build_genre_tables(
        user_codes: np.ndarray,
        days: np.ndarray,
        ratings: np.ndarray,
        genres: np.ndarray,
    ) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Build per-user daily cumulative genre counts and rating sums."""
        if len(user_codes) == 0:
            return {}
        order = np.lexsort((days, user_codes))
        sorted_codes = user_codes[order]
        starts = np.r_[0, np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1]
        ends = np.r_[starts[1:], len(order)]
        n_genres = genres.shape[1]
        result = {}
        for start, end in zip(starts, ends):
            idx = order[start:end]
            code = int(sorted_codes[start])
            unique_days, inverse = np.unique(days[idx], return_inverse=True)
            daily_count = np.zeros((len(unique_days), n_genres), dtype=np.float32)
            daily_sum = np.zeros_like(daily_count)
            np.add.at(daily_count, inverse, genres[idx])
            np.add.at(daily_sum, inverse, (genres[idx] * ratings[idx, None]).astype(np.float32))
            result[code] = (
                unique_days.astype(np.float64, copy=False),
                np.cumsum(daily_count, axis=0, dtype=np.float32),
                np.cumsum(daily_sum, axis=0, dtype=np.float32),
            )
        return result

    def fit(self, frame: pd.DataFrame, genres: np.ndarray) -> "HistoryFeatures":
        required = {"id", "user_id", "item_id", "day", "rating"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"History fit frame missing columns: {sorted(missing)}")
        if len(frame) < 2 or not frame["id"].is_unique:
            raise ValueError("History needs >=2 unique fit rows")

        ratings = frame["rating"].to_numpy(dtype=np.float64)
        if not np.isfinite(ratings).all() or not ((ratings >= 1) & (ratings <= 5)).all():
            raise ValueError("Invalid ratings")
        days = self._numeric_days(frame)

        genre_matrix = np.asarray(genres, dtype=np.float32)
        if genre_matrix.ndim != 2 or genre_matrix.shape[0] != len(frame):
            raise ValueError("genres must be a 2D matrix aligned with fit rows")
        if not np.isfinite(genre_matrix).all():
            raise ValueError("genres contains nonfinite values")
        if self.mode == "genre" and genre_matrix.shape[1] == 0:
            raise ValueError("genre history requires at least one genre column")

        user_keys = frame["user_id"].astype(str).to_numpy()
        item_keys = frame["item_id"].astype(str).to_numpy()
        self.user_values, user_codes = np.unique(user_keys, return_inverse=True)
        self.item_values, item_codes = np.unique(item_keys, return_inverse=True)
        user_codes = user_codes.astype(np.int32, copy=False)
        item_codes = item_codes.astype(np.int32, copy=False)

        self.global_days, global_inverse = np.unique(days, return_inverse=True)
        daily_count = np.bincount(global_inverse).astype(np.int64)
        daily_sum = np.bincount(global_inverse, weights=ratings).astype(np.float64)
        daily_sumsq = np.bincount(
            global_inverse, weights=(ratings * ratings)
        ).astype(np.float64)
        self.global_count = np.cumsum(daily_count, dtype=np.int64)
        self.global_sum = np.cumsum(daily_sum, dtype=np.float64)
        self.global_sumsq = np.cumsum(daily_sumsq, dtype=np.float64)

        self.tables = {
            "user_id": self._build_entity_tables(user_codes, days, ratings),
            "item_id": self._build_entity_tables(item_codes, days, ratings),
        }
        self._user_code_map = {str(value): i for i, value in enumerate(self.user_values)}
        self._item_code_map = {str(value): i for i, value in enumerate(self.item_values)}

        self.genre_tables = {}
        if self.mode == "genre":
            self.genre_tables = self._build_genre_tables(
                user_codes, days, ratings, genre_matrix
            )
        self.n_genres = int(genre_matrix.shape[1])

        # Retain compact source arrays for portable, lossless serialization.
        self._fit_user_codes = user_codes.copy()
        self._fit_item_codes = item_codes.copy()
        self._fit_days = days.astype(np.float64, copy=True)
        self._fit_ratings = ratings.astype(np.float32, copy=True)
        self._fit_genres = (
            genre_matrix.copy()
            if self.mode == "genre"
            else np.empty((len(frame), 0), dtype=np.float32)
        )
        self._fitted = True
        return self

    @staticmethod
    def _query_codes(keys: np.ndarray, mapping: dict[str, int]) -> np.ndarray:
        return np.fromiter(
            (mapping.get(str(key), -1) for key in keys),
            dtype=np.int32,
            count=len(keys),
        )

    @staticmethod
    def _prefix_positions(days: np.ndarray, query_days: np.ndarray) -> np.ndarray:
        # side='left' enforces strict day < query_day, excluding same-day ties.
        return np.searchsorted(days, query_days, side="left") - 1

    def _query_global(self, query_days: np.ndarray):
        pos = self._prefix_positions(self.global_days, query_days)
        valid = pos >= 0
        count = np.zeros(len(query_days), dtype=np.float64)
        total = np.zeros(len(query_days), dtype=np.float64)
        total2 = np.zeros(len(query_days), dtype=np.float64)
        count[valid] = self.global_count[pos[valid]]
        total[valid] = self.global_sum[pos[valid]]
        total2[valid] = self.global_sumsq[pos[valid]]
        prior = np.full(len(query_days), self.FALLBACK_MEAN, dtype=np.float64)
        prior2 = np.full(
            len(query_days), self.FALLBACK_SECOND_MOMENT, dtype=np.float64
        )
        has_history = count > 0
        prior[has_history] = total[has_history] / count[has_history]
        prior2[has_history] = total2[has_history] / count[has_history]
        return count, total, total2, prior, prior2

    def _query_entity(
        self, entity: str, keys: np.ndarray, query_days: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        codes = self._query_codes(
            keys, self._user_code_map if entity == "user_id" else self._item_code_map
        )
        count = np.zeros(len(keys), dtype=np.float64)
        total = np.zeros(len(keys), dtype=np.float64)
        total2 = np.zeros(len(keys), dtype=np.float64)
        if len(keys) == 0:
            return count, total, total2

        valid_codes = codes >= 0
        if not valid_codes.any():
            return count, total, total2

        # Group query rows by entity code so each entity's day index is searched once.
        order = np.argsort(codes, kind="stable")
        sorted_codes = codes[order]
        starts = np.r_[0, np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1]
        ends = np.r_[starts[1:], len(order)]
        table = self.tables[entity]
        for start, end in zip(starts, ends):
            code = int(sorted_codes[start])
            if code < 0:
                continue
            entry = table.get(code)
            if entry is None:
                continue
            idx = order[start:end]
            days, c_prefix, s_prefix, q_prefix = entry
            pos = self._prefix_positions(days, query_days[idx])
            keep = pos >= 0
            if keep.any():
                target = idx[keep]
                source = pos[keep]
                count[target] = c_prefix[source]
                total[target] = s_prefix[source]
                total2[target] = q_prefix[source]
        return count, total, total2

    def _query_user_genres(self, user_keys: np.ndarray, query_days: np.ndarray):
        codes = self._query_codes(user_keys, self._user_code_map)
        count = np.zeros((len(user_keys), self.n_genres), dtype=np.float64)
        total = np.zeros_like(count)
        if not len(user_keys):
            return count, total

        order = np.argsort(codes, kind="stable")
        sorted_codes = codes[order]
        starts = np.r_[0, np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1]
        ends = np.r_[starts[1:], len(order)]
        for start, end in zip(starts, ends):
            code = int(sorted_codes[start])
            if code < 0:
                continue
            entry = self.genre_tables.get(code)
            if entry is None:
                continue
            idx = order[start:end]
            days, count_prefix, sum_prefix = entry
            pos = self._prefix_positions(days, query_days[idx])
            keep = pos >= 0
            if keep.any():
                target = idx[keep]
                source = pos[keep]
                count[target] = count_prefix[source]
                total[target] = sum_prefix[source]
        return count, total

    def transform(
        self, frame: pd.DataFrame, genres: np.ndarray, training: bool = False
    ) -> np.ndarray:
        """Return strict-prefix features; query labels are intentionally ignored."""
        if not self._fitted:
            raise RuntimeError("HistoryFeatures must be fitted before transform")
        n = len(frame)
        query_days = self._numeric_days(frame)
        genre_matrix = np.asarray(genres, dtype=np.float32)
        if genre_matrix.ndim != 2 or genre_matrix.shape[0] != n:
            raise ValueError("genres must be a 2D matrix aligned with query rows")
        if self.mode == "genre" and genre_matrix.shape[1] != self.n_genres:
            raise ValueError("query genre width differs from fitted genre vocabulary")

        _, _, _, prior, prior2 = self._query_global(query_days)
        parts = []
        entity_means = {}
        for entity in ("user_id", "item_id"):
            keys = frame[entity].astype(str).to_numpy()
            count, total, total2 = self._query_entity(entity, keys, query_days)
            parts.append(np.log1p(count) / np.log(101.0))
            mean = (total + self.alpha * prior) / (count + self.alpha)
            if self.mode != "counts":
                second = (total2 + self.alpha * prior2) / (count + self.alpha)
                std = np.sqrt(np.maximum(second - mean * mean, 0.0))
                parts.extend([(mean - 3.0) / 2.0, std / 2.0])
            if entity == "user_id":
                entity_means["user"] = mean

        if self.mode == "genre":
            user_keys = frame["user_id"].astype(str).to_numpy()
            genre_count, genre_sum = self._query_user_genres(user_keys, query_days)
            user_mean = entity_means["user"]
            genre_mean = (
                genre_sum + self.alpha * user_mean[:, None]
            ) / (genre_count + self.alpha)
            parts.extend(((genre_mean - user_mean[:, None]) / 2.0).T)

        out = np.column_stack(parts).astype(np.float32, copy=False)
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite temporal-prefix historical features")
        return out

    def to_dict(self) -> dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("HistoryFeatures must be fitted before serialization")
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer,
            user_values=self.user_values.astype("U"),
            item_values=self.item_values.astype("U"),
            user_codes=self._fit_user_codes,
            item_codes=self._fit_item_codes,
            days=self._fit_days,
            ratings=self._fit_ratings,
            genres=self._fit_genres,
        )
        blob = base64.b64encode(buffer.getvalue()).decode("ascii")
        return {
            "format_version": self.FORMAT_VERSION,
            "mode": self.mode,
            "alpha": self.alpha,
            "n_genres": self.n_genres,
            "fit_rows": int(len(self._fit_days)),
            "prefix_data_npz_b64": blob,
        }

    @classmethod
    def from_dict(cls, state: dict) -> "HistoryFeatures":
        version = int(state.get("format_version", 1))
        if version != cls.FORMAT_VERSION or "prefix_data_npz_b64" not in state:
            raise ValueError(
                "Legacy HistoryFeatures state uses non-temporal LOO aggregates. "
                "Refit FeatureProcessor on the raw fit partition to build strict "
                "temporal-prefix history features."
            )
        obj = cls(state["mode"], state["alpha"])
        raw = base64.b64decode(state["prefix_data_npz_b64"].encode("ascii"))
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            user_values = arrays["user_values"].astype(str)
            item_values = arrays["item_values"].astype(str)
            user_codes = arrays["user_codes"].astype(np.int32, copy=True)
            item_codes = arrays["item_codes"].astype(np.int32, copy=True)
            days = arrays["days"].astype(np.float64, copy=True)
            ratings = arrays["ratings"].astype(np.float64, copy=True)
            genres = arrays["genres"].astype(np.float32, copy=True)

        if not (
            len(user_codes) == len(item_codes) == len(days) == len(ratings)
            and (genres.shape[0] == len(days))
        ):
            raise ValueError("Corrupt temporal HistoryFeatures serialization")

        obj.user_values = user_values
        obj.item_values = item_values
        obj._user_code_map = {str(value): i for i, value in enumerate(user_values)}
        obj._item_code_map = {str(value): i for i, value in enumerate(item_values)}
        obj.global_days, global_inverse = np.unique(days, return_inverse=True)
        daily_count = np.bincount(global_inverse).astype(np.int64)
        daily_sum = np.bincount(global_inverse, weights=ratings).astype(np.float64)
        daily_sumsq = np.bincount(
            global_inverse, weights=(ratings * ratings)
        ).astype(np.float64)
        obj.global_count = np.cumsum(daily_count, dtype=np.int64)
        obj.global_sum = np.cumsum(daily_sum, dtype=np.float64)
        obj.global_sumsq = np.cumsum(daily_sumsq, dtype=np.float64)
        obj.tables = {
            "user_id": obj._build_entity_tables(user_codes, days, ratings),
            "item_id": obj._build_entity_tables(item_codes, days, ratings),
        }
        obj.n_genres = int(state.get("n_genres", genres.shape[1]))
        obj.genre_tables = (
            obj._build_genre_tables(user_codes, days, ratings, genres)
            if obj.mode == "genre"
            else {}
        )
        obj._fit_user_codes = user_codes
        obj._fit_item_codes = item_codes
        obj._fit_days = days
        obj._fit_ratings = ratings.astype(np.float32)
        obj._fit_genres = genres
        obj._fitted = True
        return obj
