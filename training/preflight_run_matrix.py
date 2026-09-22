#!/usr/bin/env python3
"""Materialize a no-GPU training plan for a verified SkillVigil data build."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.common import (  # noqa: E402
    iter_jsonl,
    sha256_file,
    verify_preflight_artifacts,
    write_json,
)

from pipeline.common import resolve_parent_build_id
from training.train_sft import (  # noqa: E402
    aligned_draw_count,
    benign_post_mass,
    exact_sampler_plan,
    load_arm,
    sampler_mass,
)

PLAN_SCHEMA = "skillvigil-training-plan"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--citation-store", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    return parser.parse_args()


def arm_plan(
    rows: list[dict[str, Any]],
    weights: list[float],
    planned_draws: int,
    batch_size: int,
    grad_accum: int,
    epochs: int,
) -> dict[str, Any]:
    effective_draws = aligned_draw_count(planned_draws, grad_accum)
    effective_batch = batch_size * grad_accum
    if effective_draws % effective_batch:
        raise ValueError(
            "effective draws must divide evenly by batch_size * grad_accum"
        )
    steps_per_epoch = effective_draws // effective_batch
    return {
        "train_rows": len(rows),
        "train_distribution": dict(
            sorted(Counter(f"{row['stage']}|{int(row['label'])}" for row in rows).items())
        ),
        "sampler_mass": sampler_mass(rows, weights),
        "benign_post_sampler_mass": benign_post_mass(rows, weights),
        "exact_sampler_plan": exact_sampler_plan(rows, weights, effective_draws),
        "planned_draws_per_epoch": planned_draws,
        "effective_draws_per_epoch": effective_draws,
        "effective_batch": effective_batch,
        "optimizer_steps_per_epoch": steps_per_epoch,
        "epochs": epochs,
        "total_optimizer_steps": steps_per_epoch * epochs,
    }


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.grad_accum <= 0 or args.epochs <= 0:
        raise ValueError("batch size, gradient accumulation, and epochs must be positive")
    artifacts = args.artifacts.resolve()
    manifest = verify_preflight_artifacts(artifacts)
    build_id = str(manifest["data_build_id"])
    arms: dict[str, Any] = {}
    for arm in ("control", "cc_only", "complete"):
        rows, weights, calibration, draws, loaded_build_id = load_arm(
            artifacts,
            arm,
        )
        if loaded_build_id != build_id:
            raise ValueError(f"{arm} arm belongs to a different data build")
        arms[arm] = arm_plan(
            rows,
            weights,
            draws,
            args.batch_size,
            args.grad_accum,
            args.epochs,
        )
        arms[arm]["calibration_rows"] = len(calibration)

    citation: dict[str, Any] | None = None
    if args.citation_store is not None:
        store = args.citation_store.resolve()
        citation_manifest_path = store / "citation_sft_manifest.json"
        citation_path = store / "citation_sft.jsonl"
        citation_manifest = json.loads(
            citation_manifest_path.read_text(encoding="utf-8")
        )
        if resolve_parent_build_id(citation_manifest) != build_id:
            raise ValueError("citation store belongs to a different data build")
        if citation_manifest.get("output", {}).get("sha256") != sha256_file(
            citation_path
        ):
            raise ValueError("citation rows differ from their manifest")
        rows = list(iter_jsonl(citation_path))
        citation = {
            "store": str(store),
            "manifest_sha256": sha256_file(citation_manifest_path),
            "rows_sha256": sha256_file(citation_path),
            "rows": len(rows),
            "distribution": dict(
                sorted(
                    Counter(
                        f"{row['stage']}|{row['split']}|"
                        f"{'cite' if row['has_citation'] else 'none'}"
                        for row in rows
                    ).items()
                )
            ),
        }

    report = {
        "schema_version": PLAN_SCHEMA,
        "data_build_id": build_id,
        "artifacts": str(artifacts),
        "manifest_sha256": sha256_file(artifacts / "reports/manifest.json"),
        "preflight_sha256": sha256_file(artifacts / "reports/preflight.json"),
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "epochs": args.epochs,
        "arms": arms,
        "citation": citation,
        "execution_order": [
            "complete verdict-only seed42",
            "evaluate and freeze the verdict baseline",
            "citation/localizer only if the baseline passes",
            "ECVT only after a build-matched teacher and pair pack exist",
            "control and cc_only remain data ablations, not primary models",
        ],
        "planner_sha256": sha256_file(Path(__file__)),
    }
    write_json(args.output.resolve(), report)
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
