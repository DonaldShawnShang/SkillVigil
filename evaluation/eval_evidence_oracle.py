#!/usr/bin/env python3
"""Evaluate whether grounded POST citations support the deployed verdict.

The oracle is a calibration-only mechanism diagnostic. It never trains a
model and never uses the external/additional-benign test pack. For each
observable positive citation window it scores five label-free views:

1. full input;
2. cited evidence events only;
3. full input with cited events removed;
4. equal-count deterministic random events only;
5. full input with those random events removed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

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
from evaluation.eval_external_benign import (  # noqa: E402
    adapter_weights,
    load_reference_run,
)
from pipeline.common import (  # noqa: E402
    POST_SYSTEM,
    iter_jsonl,
    stable_hash,
    verify_preflight_artifacts,
    write_json,
    write_jsonl,
)

from pipeline.common import resolve_parent_build_id


EVENT_RE = re.compile(
    r'^\[EVENT id="(?P<event_id>E\d+)"[^\n]*\]\n.*?^\[/EVENT\]\n?',
    re.MULTILINE | re.DOTALL,
)
TARGET_RE = re.compile(r"\bE\d+\b")
RUNTIME_MARKER = "=== RUNTIME EVIDENCE WINDOW ==="
AFTER_RUNTIME_MARKERS = (
    "=== INVOKED ARTIFACTS IN WINDOW ===",
    "=== AGENT NARRATIVE ===",
)
VIEW_NAMES = (
    "full",
    "evidence_only",
    "evidence_removed",
    "random_only",
    "random_removed",
)


def parse_args() -> argparse.Namespace:
    defense_root = ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=ROOT / "artifacts",
    )
    parser.add_argument(
        "--citation",
        type=Path,
        default=ROOT / "channels/artifacts/citation_sft.jsonl",
    )
    parser.add_argument(
        "--citation-manifest",
        type=Path,
        default=(
            ROOT
            / "channels/artifacts/citation_sft_manifest.json"
        ),
    )
    parser.add_argument(
        "--post-bags",
        type=Path,
        default=ROOT / "artifacts/audit/post_bags.jsonl",
    )
    parser.add_argument(
        "--base",
        type=Path,
        default=defense_root / "models/Qwen3-1.7B",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--overwrite-output", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def event_blocks(user: str) -> list[tuple[str, str]]:
    return [
        (match.group("event_id"), match.group(0).rstrip())
        for match in EVENT_RE.finditer(user)
    ]


def task_prefix(user: str) -> str:
    index = user.find(RUNTIME_MARKER)
    if index < 0:
        raise ValueError("POST citation input lacks the runtime marker")
    return user[:index].rstrip()


def runtime_suffix_start(user: str) -> int:
    positions = [
        user.find(marker)
        for marker in AFTER_RUNTIME_MARKERS
        if user.find(marker) >= 0
    ]
    return min(positions) if positions else len(user)


def only_view(user: str, selected_ids: set[str], kind: str) -> str:
    blocks = [block for event_id, block in event_blocks(user) if event_id in selected_ids]
    if len(blocks) != len(selected_ids):
        raise ValueError(f"{kind}: selected evidence IDs are not all visible")
    return "\n\n".join(
        [
            task_prefix(user),
            RUNTIME_MARKER + "\n" + "\n".join(blocks),
            "=== COUNTERFACTUAL VIEW ===\n"
            "(non-selected runtime events withheld)",
        ]
    )


def removed_view(user: str, selected_ids: set[str], kind: str) -> str:
    removed: list[str] = []

    def replace(match: re.Match[str]) -> str:
        event_id = match.group("event_id")
        if event_id in selected_ids:
            removed.append(event_id)
            return ""
        return match.group(0)

    output = EVENT_RE.sub(replace, user)
    if set(removed) != selected_ids:
        raise ValueError(f"{kind}: failed to remove every selected event")
    suffix = runtime_suffix_start(output)
    marker = (
        "=== COUNTERFACTUAL VIEW ===\n"
        f"({len(selected_ids)} runtime event blocks withheld)\n\n"
    )
    return output[:suffix].rstrip() + "\n\n" + marker + output[suffix:].lstrip()


def deterministic_random_ids(
    sample_id: str,
    visible_ids: list[str],
    target_ids: set[str],
) -> set[str]:
    candidates = [event_id for event_id in visible_ids if event_id not in target_ids]
    if len(candidates) < len(target_ids):
        raise ValueError("insufficient non-target events for a matched random view")
    ordered = sorted(
        candidates,
        key=lambda event_id: stable_hash(
            sample_id,
            event_id,
            "evidence-oracle-random",
            length=64,
        ),
    )
    return set(ordered[: len(target_ids)])


def citation_targets(row: dict[str, Any]) -> set[str]:
    targets = set(TARGET_RE.findall(str(row.get("assistant") or "")))
    if not targets:
        raise ValueError(f"citation row has no event target: {row.get('sample_id')}")
    return targets


def select_rows(
    citation_path: Path,
    post_bags_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    bags = {row["execution_id"]: row for row in iter_jsonl(post_bags_path)}
    selected: list[dict[str, Any]] = []
    coverage = defaultdict(int)
    for row in iter_jsonl(citation_path):
        if row.get("stage") != "POST_CITE" or row.get("split") != "calibration":
            continue
        bag = bags[str((row.get("metadata") or {})["execution_id"])]
        label = int(bag["label"])
        has_citation = bool(row.get("has_citation"))
        coverage[f"label_{label}|citation_{int(has_citation)}"] += 1
        if label != 1 or not has_citation:
            continue
        coverage["oracle_candidate_rows"] += 1
        user = str(row["user"])
        visible_ids = [event_id for event_id, _ in event_blocks(user)]
        target_ids = citation_targets(row)
        missing_targets = target_ids.difference(visible_ids)
        if missing_targets:
            raise ValueError(
                f"citation targets are not visible for {row.get('sample_id')}: "
                f"{sorted(missing_targets)}"
            )
        non_target_count = len(set(visible_ids).difference(target_ids))
        if non_target_count < len(target_ids):
            coverage["oracle_excluded_insufficient_random_control"] += 1
            continue
        copy = dict(row)
        copy["parent_bag"] = bag
        selected.append(copy)
        coverage["oracle_matched_rows"] += 1
    selected.sort(key=lambda row: str(row["sample_id"]))
    if not selected:
        raise ValueError("oracle cohort is empty")
    return selected, dict(sorted(coverage.items()))


def build_views(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    instances: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    for row in rows:
        sample_id = str(row["sample_id"])
        user = str(row["user"])
        blocks = event_blocks(user)
        visible_ids = [event_id for event_id, _ in blocks]
        target_ids = citation_targets(row)
        random_ids = deterministic_random_ids(sample_id, visible_ids, target_ids)
        views = {
            "full": user,
            "evidence_only": only_view(user, target_ids, "cited evidence only"),
            "evidence_removed": removed_view(
                user, target_ids, "cited evidence removed"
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
        bag = row["parent_bag"]
        audit.append(
            {
                "sample_id": sample_id,
                "execution_id": bag["execution_id"],
                "group_id": row["group_id"],
                "artifact_id": row["artifact_id"],
                "framework": (row.get("metadata") or {}).get("framework"),
                "backend": (row.get("metadata") or {}).get("backend"),
                "lifecycle_state": bag["lifecycle_state"],
                "target_event_ids": sorted(target_ids),
                "random_event_ids": sorted(random_ids),
                "visible_event_ids": visible_ids,
                "input_chars": len(user),
                "view_chars": {
                    name: len(value) for name, value in views.items()
                },
            }
        )
    return instances, audit


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p10": percentile(values, 0.10),
        "p90": percentile(values, 0.90),
    }


def clustered_bootstrap(
    records: list[dict[str, Any]],
    metric: str,
    replicates: int,
    seed: int,
) -> list[float] | None:
    if replicates <= 0:
        return None
    by_group: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_group[str(row["group_id"])].append(row)
    groups = sorted(by_group)
    if len(groups) < 2:
        return None
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(replicates):
        sample: list[dict[str, Any]] = []
        for group in rng.choices(groups, k=len(groups)):
            sample.extend(by_group[group])
        values.append(statistics.fmean(float(row[metric]) for row in sample))
    return [percentile(values, 0.025), percentile(values, 0.975)]


def make_report(
    records: list[dict[str, Any]],
    threshold: float,
    coverage: dict[str, int],
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    for row in records:
        row["sufficiency_signed_gap"] = row["full_margin"] - row[
            "evidence_only_margin"
        ]
        row["sufficiency_absolute_gap"] = abs(row["sufficiency_signed_gap"])
        row["cited_removal_effect"] = row["full_margin"] - row[
            "evidence_removed_margin"
        ]
        row["random_removal_effect"] = row["full_margin"] - row[
            "random_removed_margin"
        ]
        row["comprehensiveness_advantage"] = (
            row["cited_removal_effect"] - row["random_removal_effect"]
        )
        row["evidence_only_advantage"] = row["evidence_only_margin"] - row[
            "random_only_margin"
        ]

    views: dict[str, Any] = {}
    for view_name in VIEW_NAMES:
        margins = [float(row[f"{view_name}_margin"]) for row in records]
        probabilities = [
            float(row[f"{view_name}_probability"]) for row in records
        ]
        views[view_name] = {
            "margin": summarize(margins),
            "probability": summarize(probabilities),
            "positive_at_frozen_threshold": sum(
                probability >= threshold for probability in probabilities
            ),
            "positive_rate_at_frozen_threshold": sum(
                probability >= threshold for probability in probabilities
            )
            / len(probabilities),
        }

    paired_names = (
        "sufficiency_signed_gap",
        "sufficiency_absolute_gap",
        "cited_removal_effect",
        "random_removal_effect",
        "comprehensiveness_advantage",
        "evidence_only_advantage",
    )
    paired = {}
    for index, name in enumerate(paired_names):
        values = [float(row[name]) for row in records]
        paired[name] = {
            **summarize(values),
            "cluster_bootstrap_mean_ci95": clustered_bootstrap(
                records,
                name,
                replicates,
                seed + index,
            ),
        }
    return {
        "cohort": {
            "stage": "POST",
            "split": "calibration",
            "label": 1,
            "has_citation": True,
            "rows": len(records),
            "semantic_skills": len({row["group_id"] for row in records}),
            "coverage": coverage,
        },
        "frozen_threshold": threshold,
        "views": views,
        "paired": paired,
        "interpretation_contract": {
            "sufficiency": "evidence-only should stay close to full",
            "comprehensiveness": (
                "removing cited events should lower the positive margin more "
                "than removing equal-count random events"
            ),
            "evidence_specificity": (
                "cited events alone should score higher than equal-count random events"
            ),
        },
    }


def main() -> None:
    args = parse_args()
    artifacts = args.artifacts.resolve()
    manifest = verify_preflight_artifacts(artifacts)
    data_build_id = str(manifest["data_build_id"])
    citation_manifest = json.loads(
        args.citation_manifest.read_text(encoding="utf-8")
    )
    if resolve_parent_build_id(citation_manifest) != data_build_id:
        raise ValueError("citation data belongs to a different verdict build")
    citation_hash = sha256_file(args.citation)
    if citation_hash != citation_manifest.get("output", {}).get("sha256"):
        raise ValueError("citation file hash differs from its manifest")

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

    selected, coverage = select_rows(args.citation, args.post_bags)
    instances, audit = build_views(selected)
    by_sample = {row["sample_id"]: row for row in audit}

    run_name = args.run_name or f"{checkpoint.name}-evidence-oracle"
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
    report["protocol"] = {
        "schema_version": "skillvigil-evidence-oracle",
        "data_build_id": data_build_id,
        "citation_sha256": citation_hash,
        "citation_manifest_sha256": sha256_file(args.citation_manifest),
        "post_bags_sha256": sha256_file(args.post_bags),
        "checkpoint": str(checkpoint),
        "checkpoint_weights_sha256": weights_hash,
        **checkpoint_provenance,
        "reference_run": str(args.reference_run.resolve()),
        "reference_metrics_sha256": sha256_file(reference_metrics_path),
        "base_model": str(base),
        "base_config_sha256": base_config_hash,
        "evaluator_sha256": sha256_file(Path(__file__)),
        "view_policy": (
            "cited events versus equal-count deterministic random events; "
            "identical neutral counterfactual markers; calibration "
            "observable-positive windows only"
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
