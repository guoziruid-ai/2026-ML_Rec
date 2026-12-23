#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ ! -f data/raw/train.csv || ! -f data/raw/test.csv || ! -f data/raw/sample_submission.csv ]]; then
  echo "ERROR: expected data/raw/{train.csv,test.csv,sample_submission.csv} under $ROOT" >&2
  exit 2
fi

mkdir -p logs outputs/submission_exp062_full artifacts/submission_exp062_full

echo "[1/2] Retrain EXP062 MF + Deep Residual on all train.csv rows (7 epochs)"
python -u scripts/train_full_predict.py \
  --config configs/experiments/exp062_submission_full.yaml \
  --epochs 7

echo "[2/2] Build and validate Kaggle submission.csv"
python -u scripts/make_submission.py \
  --data-dir data/raw \
  --predictions outputs/submission_exp062_full/ncf_test_predictions.csv \
  --output submission.csv

echo "Done: $ROOT/submission.csv"
