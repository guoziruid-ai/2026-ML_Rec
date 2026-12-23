#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONFIG="configs/experiments/exp081_temporal_prefix_history.yaml"
MODE="${1:-validate}"

case "$MODE" in
  validate)
    python -u scripts/train_validate.py --config "$CONFIG"
    ;;
  full)
    EPOCHS="${2:-}"
    if [[ -z "$EPOCHS" ]]; then
      echo "Usage: $0 full <epochs>" >&2
      exit 2
    fi
    python -u scripts/train_full_predict.py --config "$CONFIG" --epochs "$EPOCHS"
    ;;
  *)
    echo "Usage: $0 [validate|full <epochs>]" >&2
    exit 2
    ;;
esac
