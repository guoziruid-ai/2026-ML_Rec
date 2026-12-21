#!/usr/bin/env bash
# Reuse the feature-runner lock; manually started training jobs are not covered.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
mkdir -p logs
core=(exp061_shared_embedding exp062_mf_residual exp063_sigmoid_mse exp067_init005 exp068_init010)
combo=(exp071_mf_residual_sigmoid exp072_mf_residual_sigmoid_init005 exp073_mf_residual_sigmoid_init010)
case "${1:-}" in
  core) exps=("${core[@]}");;
  combo) exps=("${combo[@]}");;
  all) exps=("${core[@]}" "${combo[@]}");;
  *) echo 'Usage: bash scripts/run_architecture_experiments.sh {core|combo|all}'; exit 2;;
esac
exec 9>logs/feature_experiments.lock
flock -n 9 || { echo 'Another feature/architecture runner is active'; exit 1; }
for exp in "${exps[@]}"; do
  out="outputs/experiments/$exp"
  ckpt="artifacts/experiments/$exp/ncf_best_validation.pt"
  if [[ -s "$out/ncf_validation_metrics.json" && -s "$out/ncf_val_predictions.csv" && -s "$out/ncf_training_history.csv" && -s "$out/internal_split_ids.csv" && -s "$ckpt" ]]; then
    echo "SKIP completed $exp"; continue
  fi
  echo "$(date -Is) START $exp"
  "$PYTHON" -u scripts/train_validate.py --config "configs/experiments/$exp.yaml" > "logs/$exp.log" 2>&1
  echo "$(date -Is) DONE $exp"
  cat "$out/ncf_validation_metrics.json"
  echo
 done
