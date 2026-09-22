#!/usr/bin/env python3
"""Precompute frozen vanilla verdict margins for ECVT preservation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.eval_bags import (  # noqa: E402
    checkpoint_training_provenance,
    load_model,
    score_instances,
    sha256_file,
)
from evaluation.eval_external_benign import adapter_weights  # noqa: E402
from pipeline.common import (  # noqa: E402
    verify_preflight_artifacts,
    write_json,
    write_jsonl,
)
from training.train_sft import load_arm  # noqa: E402

TEACHER_SCHEMA = "skillvigil-ecvt-teacher-margins"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument(
        "--base",
        type=Path,
        default=ROOT / "models/Qwen3-1.7B",
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=ROOT / "artifacts",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--overwrite-output", action="store_true")
    return parser.parse_args()


def teacher_instances(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Whitelist model inputs without consulting verdict labels."""
    instances = [
        {
            "instance_key": str(row["sample_id"]),
            "sample_id": str(row["sample_id"]),
            "stage": str(row["stage"]),
            "system": str(row["system"]),
            "user": str(row["user"]),
        }
        for row in rows
    ]
    if len({row["instance_key"] for row in instances}) != len(instances):
        raise ValueError("teacher inputs contain duplicate sample IDs")
    return sorted(instances, key=lambda row: row["instance_key"])


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.overwrite_output:
        raise SystemExit(
            f"output directory is not empty: {output}; choose a new --output"
        )
    output.mkdir(parents=True, exist_ok=True)

    artifacts = args.artifacts.resolve()
    data_manifest = verify_preflight_artifacts(artifacts)
    data_build_id = str(data_manifest["data_build_id"])
    verdict_rows, _, _, _, loaded_build_id = load_arm(artifacts, "complete")
    if loaded_build_id != data_build_id:
        raise ValueError("complete arm belongs to a different data build")
    instances = teacher_instances(verdict_rows)

    checkpoint = args.ckpt.resolve()
    weights = adapter_weights(checkpoint)
    weights_hash = sha256_file(weights)
    checkpoint_provenance = checkpoint_training_provenance(
        checkpoint,
        data_build_id,
        allow_legacy=False,
    )
    base = args.base.resolve()
    model, tokenizer = load_model(base, checkpoint)
    scores = score_instances(
        model,
        tokenizer,
        instances,
        args.batch_size,
        args.max_length,
    )
    records = [
        {
            "schema_version": TEACHER_SCHEMA,
            "sample_id": instance["sample_id"],
            "stage": instance["stage"],
            "margin": float(scores[instance["instance_key"]]["margin"]),
            "input_truncated": bool(
                scores[instance["instance_key"]]["input_truncated"]
            ),
        }
        for instance in instances
    ]
    records_path = output / "teacher_margins.jsonl"
    write_jsonl(records_path, records)
    manifest = {
        "schema_version": TEACHER_SCHEMA,
        "data_build_id": data_build_id,
        "arm": "complete",
        "selection_policy": (
            "all complete-arm verdict rows; frozen teacher scoring is label blind"
        ),
        "verdict_labels_used_for_scoring": False,
        "checkpoint": str(checkpoint),
        "checkpoint_weights_sha256": weights_hash,
        **checkpoint_provenance,
        "base_model": str(base),
        "base_config_sha256": sha256_file(base / "config.json"),
        "scorer_sha256": sha256_file(Path(__file__)),
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "rows": len(records),
        "stage_counts": {
            stage: sum(row["stage"] == stage for row in records)
            for stage in ("PRE", "POST")
        },
        "truncated_rows": sum(row["input_truncated"] for row in records),
        "output": {
            "path": str(records_path),
            "sha256": sha256_file(records_path),
        },
    }
    write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
