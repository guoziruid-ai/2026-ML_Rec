#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

MODE="${1:-validate}"
CONFIG="${2:-configs/experiments/exp080_hcf_mfgb.yaml}"

if [[ "${MODE}" != "validate" && "${MODE}" != "full" ]]; then
  echo "Usage: bash scripts/run_hcf_mfgb.sh [validate|full] [config.yaml]"
  exit 2
fi

python -u scripts/run_hcf_mfgb.py --mode "${MODE}" --config "${CONFIG}"
