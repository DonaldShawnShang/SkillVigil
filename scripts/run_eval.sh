#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" || "$#" -lt 3 ]]; then
  echo "Usage: bash scripts/run_eval.sh RUN_NAME ADAPTER_CHECKPOINT MODEL_DIRECTORY [evaluator arguments]"
  echo "Environment: PYTHON, ARTIFACTS"
  if [[ "${1:-}" == "--help" ]]; then exit 0; else exit 2; fi
fi
RUN_NAME="$1"; CKPT="$2"; MODEL="$3"; shift 3
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
ARTIFACTS="${ARTIFACTS:-$ROOT/artifacts}"
exec "$PYTHON" "$ROOT/evaluation/eval_bags.py" \
  --run-name "$RUN_NAME" --ckpt "$CKPT" --base "$MODEL" \
  --artifacts "$ARTIFACTS" --swanlab-mode disabled "$@"
