#!/usr/bin/env bash
# Train a supervision setting using an existing, validated data build.
set -euo pipefail
if [[ "${1:-}" == "--help" || "$#" -lt 3 ]]; then
  echo "Usage: bash scripts/train.sh A|B|C MODEL_DIRECTORY OUTPUT_DIRECTORY [trainer arguments]"
  echo "Environment: PYTHON, ARTIFACTS, EVIDENCE"
  if [[ "${1:-}" == "--help" ]]; then exit 0; else exit 2; fi
fi
SUPERVISION="$1"; MODEL="$2"; OUTPUT="$3"; shift 3
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
ARTIFACTS="${ARTIFACTS:-$ROOT/artifacts}"
EVIDENCE="${EVIDENCE:-$ROOT/channels/artifacts}"
case "$SUPERVISION" in
  A)
    exec "$PYTHON" "$ROOT/training/train_sft.py" --arm complete \
      --artifacts "$ARTIFACTS" --model "$MODEL" --output "$OUTPUT" \
      --batch-size 4 --grad-accum 2 --eval-batch-size 8 --seed 42 \
      --swanlab-mode disabled "$@"
    ;;
  B|C)
    EXTRA=()
    if [[ "$SUPERVISION" == "C" ]]; then
      EXTRA=(--attribution "$EVIDENCE/attribution_sft.jsonl"
             --attribution-manifest "$EVIDENCE/attribution_sft_manifest.json"
             --attribution "$EVIDENCE/pre_attribution_sft.jsonl"
             --attribution-manifest "$EVIDENCE/pre_attribution_sft_manifest.json")
    fi
    exec "$PYTHON" "$ROOT/channels/train_evidence.py" --arm complete \
      --artifacts "$ARTIFACTS" --citation "$EVIDENCE/citation_sft.jsonl" \
      --citation-manifest "$EVIDENCE/citation_sft_manifest.json" \
      "${EXTRA[@]}" --model "$MODEL" --output "$OUTPUT" \
      --batch-size 4 --grad-accum 2 --eval-batch-size 8 --citation-mass 0.5 \
      --seed 42 "$@"
    ;;
  *) echo "Unknown supervision setting: $SUPERVISION (expected A, B, or C)" >&2; exit 2 ;;
esac
