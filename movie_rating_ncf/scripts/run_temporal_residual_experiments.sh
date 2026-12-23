#!/usr/bin/env bash
# Serial runner for EXP074-077. Shares the existing feature/architecture lock.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
mkdir -p logs
core=(exp074_mf_residual_temporal exp075_gated_mf_residual exp076_nfm_bi_residual exp077_mf_pretrain_residual)
case "${1:-all}" in
  all) exps=("${core[@]}");;
  temporal) exps=("${core[0]}");;
  residual) exps=("${core[1]}" "${core[2]}");;
  staged) exps=("${core[3]}");;
  *) echo 'Usage: bash scripts/run_temporal_residual_experiments.sh {all|temporal|residual|staged}'; exit 2;;
esac
exec 9>logs/feature_experiments.lock
flock -n 9 || { echo 'Another feature/architecture runner is active; refusing concurrent GPU work.'; exit 1; }
for exp in "${exps[@]}"; do
  out="outputs/experiments/$exp"
  ckpt="artifacts/experiments/$exp/ncf_best_validation.pt"
  if [[ -s "$out/ncf_validation_metrics.json" && -s "$out/ncf_val_predictions.csv" && -s "$out/ncf_training_history.csv" && -s "$out/internal_split_ids.csv" && -s "$ckpt" ]]; then
    echo "SKIP completed $exp"; continue
  fi
  echo "$(date -Is) START $exp"
  if [[ "$exp" == "exp077_mf_pretrain_residual" ]]; then
    "$PYTHON" -u scripts/train_pretrain_residual.py --config "configs/experiments/$exp.yaml" > "logs/$exp.log" 2>&1
  else
    "$PYTHON" -u scripts/train_validate.py --config "configs/experiments/$exp.yaml" > "logs/$exp.log" 2>&1
  fi
  echo "$(date -Is) DONE $exp"
  cat "$out/ncf_validation_metrics.json"
  echo
done
