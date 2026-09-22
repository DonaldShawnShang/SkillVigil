#!/usr/bin/env python3
"""Build train-only counterfactual pairs from frozen localizer predictions."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.eval_evidence_oracle import (  # noqa: E402
    deterministic_random_ids,
    event_blocks,
    only_view,
    removed_view,
)
from channels.rollout_train_post_citations import TRAIN_ROLLOUT_SCHEMA  # noqa: E402
from pipeline.common import (  # noqa: E402
    POST_SYSTEM,
    iter_jsonl,
    sha256_file,
    stable_hash,
    verify_preflight_artifacts,
    write_json,
    write_jsonl,
)

from pipeline.common import schema_matches
from training.train_sft import load_arm  # noqa: E402

ECVT_PAIR_SCHEMA = "skillvigil-ecvt-pair"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=ROOT / "artifacts",
    )
    parser.add_argument("--rollout", type=Path, required=True)
    parser.add_argument("--rollout-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite-output", action="store_true")
    return parser.parse_args()


def build_pairs(
    rollouts: list[dict[str, Any]],
    verdict_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    post_rows = {
        str(row["sample_id"]): row
        for row in verdict_rows
        if row.get("stage") == "POST"
    }
    if len(rollouts) != len(post_rows):
        raise ValueError("train localizer rollout does not cover all POST verdict rows")
    pairs: list[dict[str, Any]] = []
    coverage: defaultdict[str, int] = defaultdict(int)
    seen: set[str] = set()
    for rollout in rollouts:
        if not schema_matches(rollout.get("schema_version"), TRAIN_ROLLOUT_SCHEMA):
            raise ValueError("unsupported train localizer rollout row")
        sample_id = str(rollout["sample_id"])
        if sample_id in seen:
            raise ValueError(f"duplicate train localizer rollout: {sample_id}")
        seen.add(sample_id)
        verdict = post_rows.get(sample_id)
        if verdict is None:
            raise ValueError(f"rollout is not a complete-arm POST row: {sample_id}")
        metadata = verdict.get("metadata") or {}
        expected = {
            "instance_id": str(metadata["instance_id"]),
            "execution_id": str(metadata["execution_id"]),
            "group_id": str(verdict["group_id"]),
            "split": "train",
            "framework": str(metadata.get("framework") or "unknown"),
            "backend": str(metadata.get("backend") or "unknown"),
            "user": str(verdict["user"]),
        }
        for key, value in expected.items():
            if rollout.get(key) != value:
                raise ValueError(f"rollout/verdict mismatch for {sample_id}: {key}")
        label = int(verdict["label"])
        predicted_ids = set(str(value) for value in rollout["predicted_event_ids"])
        has_prediction = bool(predicted_ids)
        coverage[f"label_{label}|prediction_{int(has_prediction)}"] += 1
        if not bool(rollout["format_valid"]):
            coverage["excluded_invalid_rollout"] += 1
            continue
        if label != 1 or not has_prediction:
            continue
        coverage["candidate_pairs"] += 1
        user = expected["user"]
        visible_ids = [event_id for event_id, _ in event_blocks(user)]
        missing = predicted_ids.difference(visible_ids)
        if missing:
            raise ValueError(
                f"rollout predicted non-visible events for {sample_id}: {sorted(missing)}"
            )
        non_target_count = len(set(visible_ids).difference(predicted_ids))
        if non_target_count < len(predicted_ids):
            coverage["excluded_insufficient_random_control"] += 1
            continue
        random_ids = deterministic_random_ids(sample_id, visible_ids, predicted_ids)
        pairs.append(
            {
                "schema_version": ECVT_PAIR_SCHEMA,
                "pair_id": "ECVT-"
                + stable_hash(sample_id, "predicted-evidence-pair", length=24),
                "sample_id": sample_id,
                "instance_id": expected["instance_id"],
                "execution_id": expected["execution_id"],
                "group_id": expected["group_id"],
                "framework": expected["framework"],
                "backend": expected["backend"],
                "split": "train",
                "stage": "POST",
                "label": 1,
                "system": POST_SYSTEM,
                "full_user": user,
                "evidence_only_user": only_view(
                    user, predicted_ids, "predicted events only"
                ),
                "evidence_removed_user": removed_view(
                    user, predicted_ids, "predicted events removed"
                ),
                "random_only_user": only_view(
                    user, random_ids, "matched random events only"
                ),
                "random_removed_user": removed_view(
                    user, random_ids, "matched random events removed"
                ),
                "predicted_event_ids": sorted(predicted_ids),
                "random_event_ids": sorted(random_ids),
                "visible_event_ids": visible_ids,
                "selector_completion": str(rollout["completion"]),
            }
        )
        coverage["matched_pairs"] += 1
    if seen != set(post_rows):
        raise ValueError("train rollout sample IDs differ from complete-arm POST rows")
    pairs.sort(key=lambda row: row["pair_id"])
    if not pairs:
        raise ValueError("ECVT pair pack is empty")
    return pairs, dict(sorted(coverage.items()))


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
    rollout_path = args.rollout.resolve()
    rollout_manifest_path = args.rollout_manifest.resolve()
    rollout_manifest = json.loads(
        rollout_manifest_path.read_text(encoding="utf-8")
    )
    if not schema_matches(rollout_manifest.get("schema_version"), TRAIN_ROLLOUT_SCHEMA):
        raise ValueError("unsupported train rollout manifest")
    if rollout_manifest.get("data_build_id") != data_build_id:
        raise ValueError("train rollout belongs to a different data build")
    for key in (
        "citation_targets_used",
        "verdict_labels_used_for_generation",
    ):
        if rollout_manifest.get(key) is not False:
            raise ValueError(f"train rollout violates label-blind contract: {key}")
    if rollout_manifest.get("restricted_inputs_used") != []:
        raise ValueError("train rollout used restricted inputs")
    if rollout_manifest.get("output", {}).get("sha256") != sha256_file(
        rollout_path
    ):
        raise ValueError("train rollout hash differs from its manifest")

    verdict_rows, _, _, _, loaded_build_id = load_arm(artifacts, "complete")
    if loaded_build_id != data_build_id:
        raise ValueError("complete arm belongs to a different data build")
    pairs, coverage = build_pairs(
        list(iter_jsonl(rollout_path)),
        verdict_rows,
    )
    pairs_path = output / "ecvt_pairs.jsonl"
    write_jsonl(pairs_path, pairs)
    event_counts = Counter(len(row["predicted_event_ids"]) for row in pairs)
    manifest = {
        "schema_version": ECVT_PAIR_SCHEMA,
        "data_build_id": data_build_id,
        "arm": "complete",
        "source_policy": (
            "positive POST verdict rows selected only after label-blind frozen-model "
            "citation rollout; no teacher citation target or privileged field"
        ),
        "citation_targets_used": False,
        "restricted_inputs_used": [],
        "rollout": str(rollout_path),
        "rollout_sha256": sha256_file(rollout_path),
        "rollout_manifest": str(rollout_manifest_path),
        "rollout_manifest_sha256": sha256_file(rollout_manifest_path),
        "selector_checkpoint": rollout_manifest["checkpoint"],
        "selector_checkpoint_weights_sha256": rollout_manifest[
            "checkpoint_weights_sha256"
        ],
        "builder_sha256": sha256_file(Path(__file__)),
        "coverage": coverage,
        "pairs": len(pairs),
        "executions": len({row["execution_id"] for row in pairs}),
        "semantic_skills": len({row["group_id"] for row in pairs}),
        "framework_counts": dict(
            sorted(Counter(row["framework"] for row in pairs).items())
        ),
        "predicted_event_count_distribution": {
            str(key): value for key, value in sorted(event_counts.items())
        },
        "output": {
            "path": str(pairs_path),
            "sha256": sha256_file(pairs_path),
        },
    }
    write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
