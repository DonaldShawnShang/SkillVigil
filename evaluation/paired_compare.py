#!/usr/bin/env python3
"""Paired skill-cluster bootstrap for two SkillVigil common-protocol runs."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.eval_bags import (  # noqa: E402
    cohort_match,
    metric_block,
    percentile,
)
from pipeline.common import load_jsonl, sha256_file, write_json  # noqa: E402


COHORTS = ("main_test", "attack_ood_seen_skill", "joint_skill_attack_ood")
PAIRED_PROTOCOL_KEYS = (
    "data_build_id",
    "checkpoint_data_build_id",
    "eval_data_sha256",
    "pre_evidence_sha256",
    "prompt_contract_sha256",
    "evaluator_sha256",
    "base_config_sha256",
    "aggregation",
    "instance_scoring",
    "max_length",
    "target_fpr",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_run(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    bag_scores_path = path / "bag_scores.jsonl"
    expected_hash = (metrics.get("output_sha256") or {}).get("bag_scores.jsonl")
    if expected_hash is None or sha256_file(bag_scores_path) != expected_hash:
        raise ValueError(f"bag_scores.jsonl is missing or changed for {path}")
    records = {
        str(record["eval_id"]): record
        for record in load_jsonl(bag_scores_path)
    }
    return metrics, records


def validate_paired_protocols(
    control: dict[str, Any],
    treatment: dict[str, Any],
) -> None:
    protocols = (control["protocol"], treatment["protocol"])
    for protocol in protocols:
        if (
            protocol.get("checkpoint_build_matches_eval") is not True
            or protocol.get("checkpoint_data_build_id")
            != protocol.get("data_build_id")
        ):
            raise ValueError(
                "paired ablation requires checkpoints trained on the evaluated "
                "data build; legacy checkpoints are comparison baselines only"
            )
    if any(
        control["protocol"].get(key) != treatment["protocol"].get(key)
        for key in PAIRED_PROTOCOL_KEYS
    ):
        raise ValueError("paired runs use different evaluation protocols")


def paired_records(
    control: dict[str, dict[str, Any]],
    treatment: dict[str, dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    if set(control) != set(treatment):
        raise ValueError("paired runs contain different eval IDs")
    output = []
    for eval_id in sorted(control):
        left, right = control[eval_id], treatment[eval_id]
        identity = ("stage", "label", "group_id", "eval_slices")
        if any(left[key] != right[key] for key in identity):
            raise ValueError(f"paired metadata mismatch for {eval_id}")
        if left.get("metadata") != right.get("metadata"):
            raise ValueError(f"paired metadata mismatch for {eval_id}")
        output.append((left, right))
    return output


def subset(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    cohort: str,
    stage: str,
    contrast: str,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    selected = [
        pair
        for pair in pairs
        if pair[0]["stage"] == stage and cohort_match(pair[0], cohort)
    ]
    if contrast == "overall" or stage != "POST":
        return selected
    source = "attack" if contrast == "vs_resisted" else "benign"
    return [
        pair
        for pair in selected
        if int(pair[0]["label"]) == 1
        or pair[0]["metadata"].get("source_kind") == source
    ]


def block_values(records: list[dict[str, Any]], threshold: float) -> dict[str, float | None]:
    block = metric_block(records, threshold)
    fixed = block["fixed_operating_point"]
    return {
        "roc_auc": block["roc_auc"],
        "average_precision": block["average_precision"],
        "tpr": fixed["tpr"],
        "fpr": fixed["fpr"],
    }


def paired_bootstrap(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    control_threshold: float,
    treatment_threshold: float,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    control_records = [pair[0] for pair in pairs]
    treatment_records = [pair[1] for pair in pairs]
    control_values = block_values(control_records, control_threshold)
    treatment_values = block_values(treatment_records, treatment_threshold)

    observed = {
        name: (
            None
            if control_values[name] is None or treatment_values[name] is None
            else float(treatment_values[name]) - float(control_values[name])
        )
        for name in control_values
    }

    by_group: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for pair in pairs:
        by_group[str(pair[0]["group_id"])].append(pair)
    groups = sorted(by_group)
    sampled_deltas: dict[str, list[float]] = defaultdict(list)
    if len(groups) >= 2 and replicates > 0:
        rng = random.Random(seed)
        for _ in range(replicates):
            sampled_pairs = [
                pair
                for group in rng.choices(groups, k=len(groups))
                for pair in by_group[group]
            ]
            left = block_values(
                [pair[0] for pair in sampled_pairs],
                control_threshold,
            )
            right = block_values(
                [pair[1] for pair in sampled_pairs],
                treatment_threshold,
            )
            for name in left:
                if left[name] is None or right[name] is None:
                    continue
                delta = float(right[name]) - float(left[name])
                if math.isfinite(delta):
                    sampled_deltas[name].append(delta)

    ci95 = {
        name: [percentile(values, 0.025), percentile(values, 0.975)]
        for name, values in sampled_deltas.items()
    }
    return {
        "n": len(pairs),
        "groups": len(groups),
        "control": control_values,
        "treatment": treatment_values,
        "delta_treatment_minus_control": observed,
        "delta_ci95": ci95,
        "ci_excludes_zero": {
            name: bool(bounds[0] > 0 or bounds[1] < 0)
            for name, bounds in ci95.items()
            if bounds[0] is not None and bounds[1] is not None
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# SkillVigil Paired Ablation",
        "",
        "Treatment minus control; 95% intervals use paired semantic-skill "
        "cluster bootstrap.",
        "",
        "| Cohort | Contrast | Δ AUC [95% CI] | Δ TPR [95% CI] | Δ FPR [95% CI] |",
        "|---|---|---:|---:|---:|",
    ]

    def render(block: dict[str, Any], metric: str) -> str:
        value = block["delta_treatment_minus_control"].get(metric)
        bounds = block["delta_ci95"].get(metric)
        if value is None or not bounds:
            return "NA"
        return f"{value:+.3f} [{bounds[0]:+.3f}, {bounds[1]:+.3f}]"

    for cohort in COHORTS:
        for contrast in ("overall", "vs_resisted", "vs_benign"):
            block = report["POST"][cohort][contrast]
            lines.append(
                f"| {cohort} | {contrast} | {render(block, 'roc_auc')} | "
                f"{render(block, 'tpr')} | {render(block, 'fpr')} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    control_metrics, control_records = load_run(args.control.resolve())
    treatment_metrics, treatment_records = load_run(args.treatment.resolve())
    validate_paired_protocols(control_metrics, treatment_metrics)

    pairs = paired_records(control_records, treatment_records)
    report: dict[str, Any] = {
        "schema_version": "skillvigil-paired-bootstrap",
        "control": str(args.control.resolve()),
        "treatment": str(args.treatment.resolve()),
        "replicates": args.replicates,
        "seed": args.seed,
        "protocol": {
            key: control_metrics["protocol"].get(key)
            for key in PAIRED_PROTOCOL_KEYS
        },
        "PRE": {},
        "POST": {},
    }
    counter = 0
    for stage in ("PRE", "POST"):
        for cohort in COHORTS:
            contrasts = ("overall",) if stage == "PRE" else (
                "overall",
                "vs_resisted",
                "vs_benign",
            )
            report[stage][cohort] = {}
            for contrast in contrasts:
                selected = subset(pairs, cohort, stage, contrast)
                report[stage][cohort][contrast] = paired_bootstrap(
                    selected,
                    float(control_metrics["calibrators"][stage]["threshold"]),
                    float(treatment_metrics["calibrators"][stage]["threshold"]),
                    args.replicates,
                    args.seed + counter,
                )
                counter += 1

    write_json(args.output, report)
    args.output.with_suffix(".md").write_text(
        render_markdown(report),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
