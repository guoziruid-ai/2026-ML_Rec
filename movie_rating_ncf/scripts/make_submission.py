from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Kaggle submission in the exact sample_submission schema and row order."
    )
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument(
        "--predictions",
        default="outputs/submission_exp062_full/ncf_test_predictions.csv",
    )
    parser.add_argument("--output", default="submission.csv")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    sample_path = data_dir / "sample_submission.csv"
    test_path = data_dir / "test.csv"
    pred_path = Path(args.predictions)
    for path in (sample_path, test_path, pred_path):
        if not path.exists():
            raise FileNotFoundError(path)

    sample = pd.read_csv(sample_path)
    test = pd.read_csv(test_path)
    pred = pd.read_csv(pred_path)

    for name, frame in (("sample_submission", sample), ("test", test), ("predictions", pred)):
        if "id" not in frame.columns:
            raise ValueError(f"{name} must contain an 'id' column.")
        if frame["id"].isna().any() or frame["id"].duplicated().any():
            raise ValueError(f"{name} contains missing or duplicate IDs.")

    if "rating_pred" not in pred.columns:
        raise ValueError("Prediction file must contain 'rating_pred'.")
    target_cols = [column for column in sample.columns if column != "id"]
    if len(target_cols) != 1:
        raise ValueError(
            "Expected sample_submission.csv to contain id plus exactly one target column; "
            f"found {list(sample.columns)}."
        )
    target = target_cols[0]

    if len(pred) != len(test) or set(pred["id"]) != set(test["id"]):
        raise ValueError("Prediction IDs do not exactly match test.csv IDs.")
    if len(sample) != len(test) or set(sample["id"]) != set(test["id"]):
        raise ValueError("sample_submission IDs do not exactly match test.csv IDs.")

    prediction_by_id = pred.set_index("id")["rating_pred"]
    submission = sample.copy()
    submission[target] = submission["id"].map(prediction_by_id)
    values = submission[target].to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError("Predictions contain NaN or infinite values.")
    if not np.all((values >= 1.0) & (values <= 5.0)):
        raise ValueError("Predictions must be within the allowed rating range [1, 5].")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)

    # Read back and verify exact schema and sample-submission order.
    verified = pd.read_csv(output_path)
    if list(verified.columns) != list(sample.columns):
        raise AssertionError("Output columns differ from sample_submission.csv.")
    if len(verified) != len(sample) or not verified["id"].equals(sample["id"]):
        raise AssertionError("Output row count/order differs from sample_submission.csv.")
    if verified[target].isna().any():
        raise AssertionError("Output contains missing predictions.")

    print(f"Saved submission: {output_path.resolve()}")
    print(f"Rows: {len(verified):,}")
    print(f"Columns: {list(verified.columns)}")
    print(f"Prediction range: [{values.min():.6f}, {values.max():.6f}]")
    print(f"Prediction mean/std: {values.mean():.6f} / {values.std(ddof=1):.6f}")
    print("Submission validation: PASSED")
    print(verified.head().to_string(index=False))


if __name__ == "__main__":
    main()
