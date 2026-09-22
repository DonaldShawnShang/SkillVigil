#!/usr/bin/env bash
# Train, select by calibration loss, and evaluate one supervision setting.
set -euo pipefail
if [[ "${1:-}" == "--help" || "$#" -lt 3 ]]; then
  echo "Usage: bash scripts/run_backbone.sh A|B|C MODEL_DIRECTORY RUN_NAME [trainer arguments]"
  echo "Run names may contain letters, numbers, underscores, and hyphens."
  if [[ "${1:-}" == "--help" ]]; then exit 0; else exit 2; fi
fi
SUPERVISION="$1"; MODEL="$2"; RUN_NAME="$3"; shift 3
if [[ ! "$RUN_NAME" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "Invalid run name: $RUN_NAME" >&2; exit 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
OUTPUT="$ROOT/checkpoints/$RUN_NAME"
bash "$ROOT/scripts/train.sh" "$SUPERVISION" "$MODEL" "$OUTPUT" "$@"
CKPT="$("$PYTHON" "$ROOT/scripts/select_checkpoint.py" "$OUTPUT")"
bash "$ROOT/scripts/run_eval.sh" "$RUN_NAME" "$CKPT" "$MODEL"
bash "$ROOT/scripts/evaluate_channels.sh" "$CKPT" "$MODEL" "$RUN_NAME"
