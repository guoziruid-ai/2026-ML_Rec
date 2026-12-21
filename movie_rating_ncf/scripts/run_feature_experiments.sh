#!/usr/bin/env bash
# Run from any directory. Existing complete experiments are never overwritten.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
mkdir -p logs
case "${1:-}" in
  encoding) exps=(exp021_onehot exp023_day_zscore exp024_day_minmax exp026_genre_direct exp031_no_year exp032_year_onehot exp033_decade_onehot exp034_decade_embedding exp035_year_decade);;
  numeric_control) exps=(exp022_year_numeric exp025_year_both);;
  ablation) exps=(exp027_content_only exp028_user_only exp029_item_only exp030_id_only);;
  history) exps=(exp036_history_counts exp037_history_stats exp038_history_genre exp039_history_noid);;
  all) exps=(exp021_onehot exp023_day_zscore exp024_day_minmax exp026_genre_direct exp031_no_year exp032_year_onehot exp033_decade_onehot exp034_decade_embedding exp035_year_decade exp027_content_only exp028_user_only exp029_item_only exp030_id_only exp036_history_counts exp037_history_stats exp038_history_genre exp039_history_noid);;
  *) echo 'Usage: bash scripts/run_feature_experiments.sh {encoding|numeric_control|ablation|history|all}'; exit 2;;
esac
# Lock against duplicate instances of this runner (not separate manually started jobs).
exec 9>logs/feature_experiments.lock
flock -n 9 || { echo 'Another feature experiment runner is active'; exit 1; }
for exp in "${exps[@]}"; do
  out="outputs/experiments/$exp"
  if [[ -s "$out/ncf_validation_metrics.json" && -s "$out/ncf_val_predictions.csv" && -s "$out/ncf_training_history.csv" ]]; then
    echo "SKIP completed $exp"; continue
  fi
  echo "$(date -Is) START $exp"
  "$PYTHON" -u scripts/train_validate.py --config "configs/experiments/$exp.yaml" > "logs/$exp.log" 2>&1
  echo "$(date -Is) DONE $exp"
  cat "$out/ncf_validation_metrics.json"
  echo
done
