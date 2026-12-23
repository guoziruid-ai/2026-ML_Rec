#!/usr/bin/env bash
set -euo pipefail
MODE="${1:-validate}"
cd /workspace/NCF
if [ -f /usr/local/miniconda3/etc/profile.d/conda.sh ]; then
  source /usr/local/miniconda3/etc/profile.d/conda.sh
fi
conda activate py312
python -u scripts/run_hcf_mfgb_paper.py \
  --mode "${MODE}" \
  --config configs/experiments/exp082_hcf_mfgb_paper.yaml
