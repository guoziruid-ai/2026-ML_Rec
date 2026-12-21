from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from movie_ncf.data import per_user_temporal_split, split_diagnostics


def resolve_from_root(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if pd.isna(value):
        return None
    return value


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_safe(data), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    required = [
        "train.csv", "test.csv", "users.csv", "items.csv",
        "sample_submission.csv",
    ]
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


def validate_columns(tables: dict[str, pd.DataFrame]) -> None:
    required_columns = {
        "train": {"id", "user_id", "item_id", "day", "rating"},
        "test": {"id", "user_id", "item_id", "day"},
        "users": {"user_id", "gender", "age_group", "occupation"},
        "items": {"item_id", "year", "genres"},
        "sample_submission": {"id", "rating"},
    }
    for name, required in required_columns.items():
        missing = required - set(tables[name].columns)
        if missing:
            raise ValueError(f"{name}.csv is missing columns: {sorted(missing)}")


def build_missing_report(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for table_name, frame in tables.items():
        for column in frame.columns:
            missing_count = int(frame[column].isna().sum())
            rows.append({
                "table": table_name,
                "column": column,
                "missing_count": missing_count,
                "missing_ratio": missing_count / max(len(frame), 1),
                "dtype": str(frame[column].dtype),
            })
    return pd.DataFrame(rows)


def build_integrity_report(tables: dict[str, pd.DataFrame]) -> dict:
    train, test = tables["train"], tables["test"]
    users, items = tables["users"], tables["items"]
    sample = tables["sample_submission"]

    train_users, test_users = set(train.user_id), set(test.user_id)
    train_items, test_items = set(train.item_id), set(test.item_id)
    metadata_users, metadata_items = set(users.user_id), set(items.item_id)
    pair_cols = ["user_id", "item_id"]

    return {
        "duplicate_train_ids": int(train.id.duplicated().sum()),
        "duplicate_test_ids": int(test.id.duplicated().sum()),
        "duplicate_train_user_item_pairs": int(train.duplicated(pair_cols).sum()),
        "duplicate_test_user_item_pairs": int(test.duplicated(pair_cols).sum()),
        "train_test_id_overlap": int(len(set(train.id) & set(test.id))),
        "train_test_user_item_overlap": int(
            len(set(map(tuple, train[pair_cols].to_numpy()))
                & set(map(tuple, test[pair_cols].to_numpy())))
        ),
        "duplicate_user_metadata_keys": int(users.user_id.duplicated().sum()),
        "duplicate_item_metadata_keys": int(items.item_id.duplicated().sum()),
        "train_users_missing_metadata": int(len(train_users - metadata_users)),
        "test_users_missing_metadata": int(len(test_users - metadata_users)),
        "train_items_missing_metadata": int(len(train_items - metadata_items)),
        "test_items_missing_metadata": int(len(test_items - metadata_items)),
        "test_cold_user_count": int(len(test_users - train_users)),
        "test_cold_user_rows": int((~test.user_id.isin(train_users)).sum()),
        "test_cold_item_count": int(len(test_items - train_items)),
        "test_cold_item_rows": int((~test.item_id.isin(train_items)).sum()),
        "sample_submission_rows": int(len(sample)),
        "sample_submission_id_set_matches_test": bool(set(sample.id) == set(test.id)),
        "sample_submission_order_matches_test": bool(
            sample.id.reset_index(drop=True).equals(test.id.reset_index(drop=True))
        ),
    }


def describe_series(series: pd.Series) -> dict:
    q = series.quantile([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0])
    return {
        "count": int(series.count()),
        "mean": float(series.mean()),
        "std": float(series.std()),
        "min": float(series.min()),
        "max": float(series.max()),
        "quantiles": {str(k): float(v) for k, v in q.items()},
    }


def build_activity_tables(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    user_activity = (
        train.groupby("user_id").size().rename("rating_count")
        .reset_index().sort_values("rating_count", ascending=False)
    )
    item_activity = (
        train.groupby("item_id").size().rename("rating_count")
        .reset_index().sort_values("rating_count", ascending=False)
    )
    return user_activity, item_activity


def build_rating_report(train: pd.DataFrame) -> pd.DataFrame:
    counts = train.rating.value_counts().sort_index()
    report = counts.rename("count").reset_index()
    report.columns = ["rating", "count"]
    report["ratio"] = report["count"] / len(train)
    return report


def build_source_split_audit(train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    train_user = train.groupby("user_id").agg(
        train_count=("id", "size"), train_max_day=("day", "max")
    )
    test_user = test.groupby("user_id").agg(
        test_count=("id", "size"), test_min_day=("day", "min")
    )
    audit = train_user.join(test_user, how="outer")
    audit[["train_count", "test_count"]] = (
        audit[["train_count", "test_count"]].fillna(0).astype(int)
    )
    audit["total_count"] = audit.train_count + audit.test_count
    audit["test_ratio"] = audit.test_count / audit.total_count.replace(0, np.nan)
    audit["expected_test_count_round20"] = np.rint(audit.total_count * 0.2).astype(int)
    audit["matches_round20_rule"] = (
        audit.test_count == audit.expected_test_count_round20
    )

    both = audit.train_count.gt(0) & audit.test_count.gt(0)
    audit["boundary_relation"] = "missing_one_side"
    audit.loc[both & (audit.train_max_day < audit.test_min_day), "boundary_relation"] = "train_before_test"
    audit.loc[both & (audit.train_max_day == audit.test_min_day), "boundary_relation"] = "same_day_boundary"
    audit.loc[both & (audit.train_max_day > audit.test_min_day), "boundary_relation"] = "temporal_violation"

    summary = {
        "users_in_train": int(train.user_id.nunique()),
        "users_in_test": int(test.user_id.nunique()),
        "users_in_both": int(len(set(train.user_id) & set(test.user_id))),
        "users_matching_round20_test_count": int(audit.matches_round20_rule.sum()),
        "users_checked_for_round20_rule": int(len(audit)),
        "test_ratio_mean": float(audit.test_ratio.mean()),
        "test_ratio_median": float(audit.test_ratio.median()),
        "boundary_train_before_test": int((audit.boundary_relation == "train_before_test").sum()),
        "boundary_same_day": int((audit.boundary_relation == "same_day_boundary").sum()),
        "boundary_temporal_violations": int((audit.boundary_relation == "temporal_violation").sum()),
        "users_missing_one_split_side": int((audit.boundary_relation == "missing_one_side").sum()),
        "train_day_min": int(train.day.min()),
        "train_day_max": int(train.day.max()),
        "test_day_min": int(test.day.min()),
        "test_day_max": int(test.day.max()),
        "global_day_ranges_overlap": bool(
            max(train.day.min(), test.day.min()) <= min(train.day.max(), test.day.max())
        ),
    }
    return summary, audit.reset_index(names="user_id")


def build_genre_report(items: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    item_stats = train.groupby("item_id").agg(
        rating_count=("rating", "size"), rating_sum=("rating", "sum")
    )
    exploded = items[["item_id", "genres"]].copy()
    exploded["genre"] = exploded.genres.fillna("").astype(str).str.split("|")
    exploded = exploded.explode("genre")
    exploded = exploded[exploded.genre.notna() & exploded.genre.ne("")]
    exploded = exploded.join(item_stats, on="item_id")
    grouped = exploded.groupby("genre").agg(
        catalogue_movies=("item_id", "nunique"),
        train_interactions=("rating_count", "sum"),
        rating_sum=("rating_sum", "sum"),
    ).reset_index()
    grouped["weighted_mean_rating"] = (
        grouped.rating_sum / grouped.train_interactions.replace(0, np.nan)
    )
    return grouped.drop(columns="rating_sum").sort_values(
        "train_interactions", ascending=False
    )


def build_metadata_reports(train: pd.DataFrame, users: pd.DataFrame, items: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    user_join = train.merge(users, on="user_id", how="left", validate="many_to_one")
    item_join = train.merge(items, on="item_id", how="left", validate="many_to_one")

    demographic_rows = []
    for col in ["gender", "age_group", "occupation"]:
        grouped = user_join.groupby(col, dropna=False).rating.agg(
            count="size", mean_rating="mean", std_rating="std"
        )
        for key, row in grouped.iterrows():
            demographic_rows.append({
                "feature": col,
                "value": str(key),
                "rating_count": int(row["count"]),
                "mean_rating": float(row["mean_rating"]),
                "std_rating": None if pd.isna(row["std_rating"]) else float(row["std_rating"]),
            })
    demographic_report = pd.DataFrame(demographic_rows)
    year_report = (
        item_join.groupby("year").rating.agg(
            rating_count="size", mean_rating="mean", std_rating="std"
        ).reset_index().sort_values("year")
    )
    return demographic_report, year_report


def make_plots(
    train: pd.DataFrame,
    test: pd.DataFrame,
    users: pd.DataFrame,
    items: pd.DataFrame,
    user_activity: pd.DataFrame,
    item_activity: pd.DataFrame,
    rating_report: pd.DataFrame,
    source_audit: pd.DataFrame,
    genre_report: pd.DataFrame,
    output_dir: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(rating_report.rating.astype(str), rating_report["count"])
    ax.set(title="Training rating distribution", xlabel="Rating", ylabel="Interactions")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "01_rating_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    values = user_activity.rating_count.to_numpy()
    bins = np.logspace(np.log10(max(values.min(), 1)), np.log10(values.max()), 35)
    ax.hist(values, bins=bins)
    ax.set_xscale("log")
    ax.set(title="User activity distribution (train)", xlabel="Ratings per user (log scale)", ylabel="Users")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "02_user_activity.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    values = item_activity.rating_count.to_numpy()
    bins = np.logspace(np.log10(max(values.min(), 1)), np.log10(values.max()), 35)
    ax.hist(values, bins=bins)
    ax.set_xscale("log")
    ax.set(title="Item activity distribution (train)", xlabel="Ratings per item (log scale)", ylabel="Items")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "03_item_activity.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    all_days = np.concatenate([train.day.to_numpy(), test.day.to_numpy()])
    bins = np.linspace(all_days.min(), all_days.max(), 45)
    ax.hist(train.day, bins=bins, density=True, alpha=0.55, label="Train")
    ax.hist(test.day, bins=bins, density=True, alpha=0.55, label="Test")
    ax.set(title="Day distribution: train vs test", xlabel="day", ylabel="Density")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "04_day_distribution_train_test.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ratios = source_audit.loc[source_audit.total_count > 0, "test_ratio"]
    ax.hist(ratios, bins=25)
    ax.axvline(0.2, linestyle="--", label="20%")
    ax.set(title="Per-user test fraction in supplied split", xlabel="Test / all interactions", ylabel="Users")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "05_source_split_user_test_ratio.png", dpi=160)
    plt.close(fig)

    top_genres = genre_report.head(18).sort_values("train_interactions")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top_genres.genre, top_genres.train_interactions)
    ax.set(title="Training interactions by movie genre", xlabel="Attributed interactions", ylabel="Genre")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "06_genre_interactions.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    users.gender.value_counts().sort_index().plot(kind="bar", ax=axes[0, 0])
    axes[0, 0].set(title="User gender", xlabel="Gender", ylabel="Users")
    users.age_group.value_counts().sort_index().plot(kind="bar", ax=axes[0, 1])
    axes[0, 1].set(title="User age_group codes", xlabel="age_group", ylabel="Users")
    users.occupation.value_counts().sort_index().plot(kind="bar", ax=axes[1, 0])
    axes[1, 0].set(title="User occupation codes", xlabel="occupation", ylabel="Users")
    items.year.value_counts().sort_index().plot(kind="line", ax=axes[1, 1])
    axes[1, 1].set(title="Movie release-year catalogue counts", xlabel="Release year", ylabel="Movies")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "07_metadata_distributions.png", dpi=160)
    plt.close(fig)

    merged = train.merge(users, on="user_id", how="left", validate="many_to_one")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    merged.groupby("gender").rating.mean().plot(kind="bar", ax=axes[0])
    axes[0].set(title="Mean rating by gender", xlabel="Gender", ylabel="Mean rating")
    merged.groupby("age_group").rating.mean().plot(kind="bar", ax=axes[1])
    axes[1].set(title="Mean rating by age_group", xlabel="age_group", ylabel="Mean rating")
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "08_rating_by_demographics.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA for the Movie Rating Prediction Hybrid NCF project.")
    parser.add_argument("--data-dir", default="data/raw", help="Directory containing the five CSV files.")
    parser.add_argument("--output-dir", default="outputs/eda", help="Directory for EDA tables, JSON and plots.")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Internal per-user temporal holdout ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for same-day tie-breaking in internal split.")
    parser.add_argument("--no-plots", action="store_true", help="Export CSV/JSON reports only.")
    args = parser.parse_args()

    data_dir = resolve_from_root(args.data_dir)
    output_dir = resolve_from_root(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tables = load_tables(data_dir)
    validate_columns(tables)
    train, test = tables["train"], tables["test"]
    users, items = tables["users"], tables["items"]

    missing_report = build_missing_report(tables)
    missing_report.to_csv(output_dir / "missing_values.csv", index=False)
    integrity = build_integrity_report(tables)

    user_activity, item_activity = build_activity_tables(train)
    rating_report = build_rating_report(train)
    user_activity.to_csv(output_dir / "user_activity.csv", index=False)
    item_activity.to_csv(output_dir / "item_activity.csv", index=False)
    rating_report.to_csv(output_dir / "rating_distribution.csv", index=False)

    source_split_summary, source_audit = build_source_split_audit(train, test)
    source_audit.to_csv(output_dir / "source_per_user_split_audit.csv", index=False)

    fit_df, val_df = per_user_temporal_split(train, val_ratio=args.val_ratio, seed=args.seed)
    internal_split = split_diagnostics(fit_df, val_df)
    internal_split["fit_ratio"] = len(fit_df) / len(train)
    internal_split["val_ratio"] = len(val_df) / len(train)
    fit_max = fit_df.groupby("user_id").day.max()
    val_min = val_df.groupby("user_id").day.min()
    internal_split["same_day_boundary_users"] = int((fit_max == val_min).sum())
    pd.concat([
        fit_df[["id"]].assign(split="fit"),
        val_df[["id"]].assign(split="val"),
    ], ignore_index=True).to_csv(output_dir / "internal_split_ids.csv", index=False)

    genre_report = build_genre_report(items, train)
    genre_report.to_csv(output_dir / "genre_statistics.csv", index=False)
    demographic_report, year_report = build_metadata_reports(train, users, items)
    demographic_report.to_csv(output_dir / "rating_by_user_demographics.csv", index=False)
    year_report.to_csv(output_dir / "rating_by_movie_year.csv", index=False)

    summary = {
        "data_dir": str(data_dir),
        "tables": {
            name: {
                "rows": int(len(frame)),
                "columns": list(frame.columns),
                "dtypes": {col: str(dtype) for col, dtype in frame.dtypes.items()},
            }
            for name, frame in tables.items()
        },
        "integrity": integrity,
        "missing_values_total": int(missing_report.missing_count.sum()),
        "train_rating": {
            "mean": float(train.rating.mean()),
            "std": float(train.rating.std()),
            "min": int(train.rating.min()),
            "max": int(train.rating.max()),
            "distribution": {
                str(row.rating): int(row.count)
                for row in rating_report.itertuples(index=False)
            },
        },
        "user_activity": describe_series(user_activity.rating_count),
        "item_activity": describe_series(item_activity.rating_count),
        "train_day": describe_series(train.day),
        "test_day": describe_series(test.day),
        "catalogue": {
            "metadata_users": int(users.user_id.nunique()),
            "metadata_items": int(items.item_id.nunique()),
            "train_users": int(train.user_id.nunique()),
            "train_items": int(train.item_id.nunique()),
            "test_users": int(test.user_id.nunique()),
            "test_items": int(test.item_id.nunique()),
            "density_vs_metadata_catalogue": float(
                len(train) / (users.user_id.nunique() * items.item_id.nunique())
            ),
            "density_vs_observed_train_matrix": float(
                len(train) / (train.user_id.nunique() * train.item_id.nunique())
            ),
        },
        "supplied_train_test_split_audit": source_split_summary,
        "internal_per_user_temporal_split": internal_split,
        "notes": [
            "test.csv has no true rating column; EDA uses only its IDs, user/item IDs and day.",
            "sample_submission.csv contains placeholder predictions, not ground-truth test ratings.",
            "The source split audit is empirical evidence, not proof of the original split-generation code.",
            "Same-day ordering cannot be reconstructed because day has day-level granularity only.",
            "Genre interaction counts attribute a movie interaction to each of its genres; genre totals overlap.",
        ],
    }
    save_json(summary, output_dir / "eda_summary.json")

    if not args.no_plots:
        make_plots(
            train, test, users, items, user_activity, item_activity,
            rating_report, source_audit, genre_report, output_dir / "figures",
        )

    print("\n========== EDA completed ==========")
    print(f"Data directory : {data_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Train rows      : {len(train):,}")
    print(f"Test rows       : {len(test):,}")
    print(f"Users / items   : {train.user_id.nunique():,} / {train.item_id.nunique():,}")
    print(f"Rating mean/std : {train.rating.mean():.4f} / {train.rating.std():.4f}")
    print(f"Missing values  : {int(missing_report.missing_count.sum()):,}")
    print(
        "Source split   : "
        f"{source_split_summary['boundary_train_before_test']} train-before-test, "
        f"{source_split_summary['boundary_same_day']} same-day, "
        f"{source_split_summary['boundary_temporal_violations']} violations"
    )
    print(
        "Internal split : "
        f"{internal_split['train_rows']:,} fit / {internal_split['val_rows']:,} val"
    )
    print(f"Summary JSON   : {output_dir / 'eda_summary.json'}")
    if not args.no_plots:
        print(f"Figures        : {output_dir / 'figures'}")


if __name__ == "__main__":
    main()
