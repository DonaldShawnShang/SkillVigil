#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--help" || "$#" -ne 3 ]]; then
  echo "Usage: bash scripts/evaluate_channels.sh ADAPTER_CHECKPOINT MODEL_DIRECTORY RUN_NAME"
  echo "Environment: PYTHON, ARTIFACTS, EVIDENCE"
  if [[ "${1:-}" == "--help" ]]; then exit 0; else exit 2; fi
fi
CKPT="$1"; MODEL="$2"; RUN_NAME="$3"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
ARTIFACTS="${ARTIFACTS:-$ROOT/artifacts}"
EVIDENCE="${EVIDENCE:-$ROOT/channels/artifacts}"
"$PYTHON" "$ROOT/channels/eval_citation.py" \
  --ckpt "$CKPT" --base "$MODEL" --artifacts "$ARTIFACTS" \
  --citation "$EVIDENCE/citation_sft.jsonl" \
  --citation-manifest "$EVIDENCE/citation_sft_manifest.json" \
  --run-name "$RUN_NAME-citation" --output-dir "$ROOT/runs/citation"
for STAGE in post pre; do
  if [[ "$STAGE" == "post" ]]; then DATA="attribution_sft.jsonl"; else DATA="pre_attribution_sft.jsonl"; fi
  "$PYTHON" "$ROOT/channels/eval_attribution.py" \
    --ckpt "$CKPT" --base "$MODEL" --attribution "$EVIDENCE/$DATA" \
    --run-name "$RUN_NAME-$STAGE" --output-dir "$ROOT/runs/attribution"
done
