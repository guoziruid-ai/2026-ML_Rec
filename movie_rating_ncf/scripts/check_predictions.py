from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--prediction", default="outputs/ncf_test_predictions.csv")
    args = parser.parse_args()

    test = pd.read_csv(Path(args.data_dir) / "test.csv")
    pred = pd.read_csv(args.prediction)
    required = {"id", "rating_pred"}
    if not required.issubset(pred.columns):
        raise ValueError(f"Prediction file must contain {required}")
    if len(pred) != len(test):
        raise ValueError(f"Row count mismatch: prediction={len(pred)}, test={len(test)}")
    if pred.id.duplicated().any():
        raise ValueError("Duplicate prediction IDs")
    if set(pred.id) != set(test.id):
        raise ValueError("Prediction IDs do not match test IDs")
    if pred.rating_pred.isna().any():
        raise ValueError("Predictions contain NaN")
    if not pred.rating_pred.between(1, 5).all():
        raise ValueError("Predictions outside [1, 5]")
    print("Prediction file is valid.")
    print(pred.head())


if __name__ == "__main__":
    main()
