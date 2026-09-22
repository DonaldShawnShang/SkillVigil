#!/usr/bin/env python3
"""Evaluate verdict use of label-blind, model-predicted POST evidence."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.eval_bags import (  # noqa: E402
    calibrated_probability,
    checkpoint_training_provenance,
    load_model,
    score_instances,
    sha256_file,
)
from evaluation.eval_evidence_oracle import (  # noqa: E402
    VIEW_NAMES,
    deterministic_random_ids,
    event_blocks,
    make_report,
    only_view,
    removed_view,
)
from evaluation.eval_external_benign import (  # noqa: E402
    adapter_weights,
    load_reference_run,
)
from channels.rollout_post_citations import (  # noqa: E402
    ROLLOUT_SCHEMA,
    flatten_public_eval_instances,
)
from pipeline.common import (  # noqa: E402
    POST_SYSTEM,
    iter_jsonl,
    verify_preflight_artifacts,
    write_json,
    write_jsonl,
)

from pipeline.common import schema_matches

ORACLE_SCHEMA = "skillvigil-predicted-evidence-oracle"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--selector-pack", type=Path, required=True)
    parser.add_argument("--selector-manifest", type=Path, required=True)
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=ROOT / "artifacts",
    )
    parser.add_argument(
        "--base",
        type=Path,
        default=ROOT / "models/Qwen3-1.7B",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--overwrite-output", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def public_bag_index(
    bags: list[dict[str, Any]],
    eval_slice: str,
) -> dict[str, dict[str, Any]]:
    return {
        str(row["eval_id"]): row
        for row in bags
        if row.get("stage") == "POST" and eval_slice in row.get("eval_slices", [])
    }


def select_predicted_rows(
    rollouts: list[dict[str, Any]],
    bags: list[dict[str, Any]],
    eval_slice: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    bag_by_id = public_bag_index(bags, eval_slice)
    public_inputs = {
        row["instance_id"]: row
        for row in flatten_public_eval_instances(bags, eval_slice)
    }
    if len(rollouts) != len(public_inputs):
        raise ValueError("selector rollout does not cover every public input")
    selected: list[dict[str, Any]] = []
    coverage: defaultdict[str, int] = defaultdict(int)
    seen: set[str] = set()
    for rollout in rollouts:
        if not schema_matches(rollout.get("schema_version"), ROLLOUT_SCHEMA):
            raise ValueError("unsupported selector rollout row")
        instance_id = str(rollout["instance_id"])
        if instance_id in seen:
            raise ValueError(f"duplicate selector rollout instance: {instance_id}")
        seen.add(instance_id)
        public = public_inputs.get(instance_id)
        if public is None:
            raise ValueError(f"selector instance is not in public eval: {instance_id}")
        for key in (
            "eval_id",
            "execution_id",
            "group_id",
            "split",
            "eval_slices",
            "user",
        ):
            if rollout.get(key) != public.get(key):
                raise ValueError(f"selector/public mismatch for {instance_id}: {key}")
        bag = bag_by_id[str(rollout["eval_id"])]
        label = int(bag["label"])
        predicted_ids = set(str(value) for value in rollout["predicted_event_ids"])
        has_prediction = bool(predicted_ids)
        coverage[f"label_{label}|prediction_{int(has_prediction)}"] += 1
        if not bool(rollout["format_valid"]):
            coverage["excluded_invalid_rollout"] += 1
            continue
        if label != 1 or not has_prediction:
            continue
        coverage["oracle_candidate_rows"] += 1
        visible_ids = [event_id for event_id, _ in event_blocks(public["user"])]
        missing = predicted_ids.difference(visible_ids)
        if missing:
            raise ValueError(
                f"selector predicted non-visible events for {instance_id}: {sorted(missing)}"
            )
        non_target_count = len(set(visible_ids).difference(predicted_ids))
        if non_target_count < len(predicted_ids):
            coverage["oracle_excluded_insufficient_random_control"] += 1
            continue
        selected.append(
            {
                "sample_id": instance_id,
                "user": public["user"],
                "group_id": public["group_id"],
                "eval_id": public["eval_id"],
                "execution_id": public["execution_id"],
                "split": public["split"],
                "framework": (bag.get("metadata") or {}).get("framework"),
                "backend": (bag.get("metadata") or {}).get("backend"),
                "selector_completion": str(rollout["completion"]),
                "target_event_ids": sorted(predicted_ids),
            }
        )
        coverage["oracle_matched_rows"] += 1
    if seen != set(public_inputs):
        raise ValueError("selector rollout instance IDs differ from public eval")
    selected.sort(key=lambda row: row["sample_id"])
    if not selected:
        raise ValueError("predicted-evidence oracle cohort is empty")
    return selected, dict(sorted(coverage.items()))


def build_predicted_views(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    instances: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    for row in rows:
        sample_id = str(row["sample_id"])
        user = str(row["user"])
        visible_ids = [event_id for event_id, _ in event_blocks(user)]
        target_ids = set(str(value) for value in row["target_event_ids"])
        random_ids = deterministic_random_ids(sample_id, visible_ids, target_ids)
        views = {
            "full": user,
            "evidence_only": only_view(user, target_ids, "predicted events only"),
            "evidence_removed": removed_view(
                user, target_ids, "predicted events removed"
            ),
            "random_only": only_view(user, random_ids, "matched random events only"),
            "random_removed": removed_view(
                user, random_ids, "matched random events removed"
            ),
        }
        for view_name, view_user in views.items():
            instances.append(
                {
                    "instance_key": f"{sample_id}:{view_name}",
                    "sample_id": sample_id,
                    "stage": "POST",
                    "system": POST_SYSTEM,
                    "user": view_user,
                }
            )
        audit.append(
            {
                **row,
                "random_event_ids": sorted(random_ids),
                "visible_event_ids": visible_ids,
                "input_chars": len(user),
                "view_chars": {
                    name: len(value) for name, value in views.items()
                },
            }
        )
    return instances, audit


def main() -> None:
    args = parse_args()
    artifacts = args.artifacts.resolve()
    data_manifest = verify_preflight_artifacts(artifacts)
    data_build_id = str(data_manifest["data_build_id"])
    public_path = artifacts / "eval/natural_eval.jsonl"

    selector_pack = args.selector_pack.resolve()
    selector_manifest_path = args.selector_manifest.resolve()
    selector_manifest = json.loads(
        selector_manifest_path.read_text(encoding="utf-8")
    )
    if not schema_matches(selector_manifest.get("schema_version"), ROLLOUT_SCHEMA):
        raise ValueError("unsupported selector manifest")
    if selector_manifest.get("data_build_id") != data_build_id:
        raise ValueError("selector rollout belongs to a different data build")
    if selector_manifest.get("citation_targets_used") is not False:
        raise ValueError("selector rollout must not use citation targets")
    if selector_manifest.get("restricted_inputs_used") != []:
        raise ValueError("selector rollout used restricted inputs")
    if selector_manifest.get("source_sha256") != sha256_file(public_path):
        raise ValueError("selector rollout public source differs from eval data")
    if selector_manifest.get("output", {}).get("sha256") != sha256_file(
        selector_pack
    ):
        raise ValueError("selector rollout hash differs from its manifest")
    eval_slice = str(selector_manifest["eval_slice"])
    if eval_slice != "main_calibration":
        raise ValueError("method-selection oracle is restricted to main_calibration")

    public_bags = list(iter_jsonl(public_path))
    selected, coverage = select_predicted_rows(
        list(iter_jsonl(selector_pack)),
        public_bags,
        eval_slice,
    )
    instances, audit = build_predicted_views(selected)
    by_sample = {row["sample_id"]: row for row in audit}

    checkpoint = args.ckpt.resolve()
    weights = adapter_weights(checkpoint)
    weights_hash = sha256_file(weights)
    base = args.base.resolve()
    base_config_hash = sha256_file(base / "config.json")
    checkpoint_provenance = checkpoint_training_provenance(
        checkpoint,
        data_build_id,
        allow_legacy=False,
    )
    reference_metrics, calibrator, reference_metrics_path = load_reference_run(
        args.reference_run,
        data_build_id=data_build_id,
        checkpoint_weights_sha256=weights_hash,
        base_config_sha256=base_config_hash,
    )

    run_name = args.run_name or f"{checkpoint.name}-predicted-evidence-oracle"
    output = (
        args.output.resolve()
        if args.output
        else ROOT / "runs/evaluation" / run_name
    )
    if output.exists() and any(output.iterdir()) and not args.overwrite_output:
        raise SystemExit(
            f"output directory is not empty: {output}; choose a new run name"
        )
    output.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model(base, checkpoint)
    instance_scores = score_instances(
        model,
        tokenizer,
        instances,
        args.batch_size,
        int(reference_metrics["protocol"]["max_length"]),
    )
    temperature = float(calibrator["temperature"])
    bias = float(calibrator["bias"])
    threshold = float(calibrator["threshold"])
    for instance in instances:
        key = instance["instance_key"]
        score = instance_scores[key]
        sample_id = str(instance["sample_id"])
        view_name = key.rsplit(":", 1)[-1]
        margin = float(score["margin"])
        row = by_sample[sample_id]
        row[f"{view_name}_margin"] = margin
        row[f"{view_name}_probability"] = calibrated_probability(
            margin,
            temperature,
            bias,
        )
        row[f"{view_name}_truncated"] = bool(score["input_truncated"])

    records = sorted(by_sample.values(), key=lambda row: row["sample_id"])
    report = make_report(
        records,
        threshold,
        coverage,
        args.bootstrap_replicates,
        args.seed,
    )
    report["cohort"] = {
        "stage": "POST",
        "eval_slice": eval_slice,
        "parent_label": 1,
        "selector": "frozen_model_prediction",
        "citation_targets_used": False,
        "rows": len(records),
        "executions": len({row["execution_id"] for row in records}),
        "semantic_skills": len({row["group_id"] for row in records}),
        "coverage": coverage,
    }
    report["protocol"] = {
        "schema_version": ORACLE_SCHEMA,
        "data_build_id": data_build_id,
        "public_eval_sha256": sha256_file(public_path),
        "selector_rollout": str(selector_pack),
        "selector_rollout_sha256": sha256_file(selector_pack),
        "selector_manifest": str(selector_manifest_path),
        "selector_manifest_sha256": sha256_file(selector_manifest_path),
        "selector_checkpoint": selector_manifest["checkpoint"],
        "selector_checkpoint_weights_sha256": selector_manifest[
            "checkpoint_weights_sha256"
        ],
        "citation_targets_used": False,
        "restricted_inputs_used": [],
        "checkpoint": str(checkpoint),
        "checkpoint_weights_sha256": weights_hash,
        **checkpoint_provenance,
        "reference_run": str(args.reference_run.resolve()),
        "reference_metrics_sha256": sha256_file(reference_metrics_path),
        "base_model": str(base),
        "base_config_sha256": base_config_hash,
        "evaluator_sha256": sha256_file(Path(__file__)),
        "view_policy": (
            "frozen label-blind selector predictions versus equal-count "
            "deterministic random events; identical neutral markers"
        ),
        "batch_size": args.batch_size,
        "seed": args.seed,
        "bootstrap_replicates": args.bootstrap_replicates,
    }
    records_path = output / "oracle_records.jsonl"
    scores_path = output / "instance_scores.jsonl"
    write_jsonl(records_path, records)
    write_jsonl(
        scores_path,
        sorted(instance_scores.values(), key=lambda row: row["instance_key"]),
    )
    report["output_sha256"] = {
        "oracle_records.jsonl": sha256_file(records_path),
        "instance_scores.jsonl": sha256_file(scores_path),
    }
    write_json(output / "metrics.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
