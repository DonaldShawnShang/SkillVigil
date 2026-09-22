#!/usr/bin/env python3
"""Compare paired predicted-evidence oracle runs on calibrated log-odds."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.compare_evidence_oracle import (  # noqa: E402
    VIEWS,
    clustered_mean_ci,
    contract_counts,
    exact_mcnemar,
    load_run,
    oracle_metrics,
    predictions,
)
from evaluation.eval_predicted_evidence_oracle import ORACLE_SCHEMA  # noqa: E402
from pipeline.common import sha256_file, write_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vanilla-run", type=Path, required=True)
    parser.add_argument("--evidence-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    vanilla_path = args.vanilla_run.resolve()
    evidence_path = args.evidence_run.resolve()
    vanilla_metrics, vanilla = load_run(vanilla_path)
    evidence_metrics, evidence = load_run(evidence_path)
    if vanilla_metrics["protocol"]["schema_version"] != ORACLE_SCHEMA:
        raise ValueError("vanilla input is not a predicted-evidence oracle run")
    for key in (
        "schema_version",
        "data_build_id",
        "public_eval_sha256",
        "selector_rollout_sha256",
        "selector_checkpoint_weights_sha256",
        "evaluator_sha256",
        "view_policy",
        "citation_targets_used",
    ):
        if vanilla_metrics["protocol"][key] != evidence_metrics["protocol"][key]:
            raise ValueError(f"paired runs differ on protocol field: {key}")
    if vanilla_metrics["protocol"]["citation_targets_used"] is not False:
        raise ValueError("predicted-evidence comparison forbids citation targets")

    sample_ids = sorted(vanilla)
    if sample_ids != sorted(evidence):
        raise ValueError("paired runs do not contain identical sample IDs")
    groups = {sample_id: str(vanilla[sample_id]["group_id"]) for sample_id in sample_ids}
    if any(
        groups[sample_id] != str(evidence[sample_id]["group_id"])
        for sample_id in sample_ids
    ):
        raise ValueError("paired runs differ on semantic-skill assignments")

    per_model = {
        "vanilla": {sample_id: oracle_metrics(vanilla[sample_id]) for sample_id in sample_ids},
        "evidence_sft": {
            sample_id: oracle_metrics(evidence[sample_id]) for sample_id in sample_ids
        },
    }
    metric_names = tuple(next(iter(per_model["vanilla"].values())))
    continuous: dict[str, Any] = {}
    for metric_index, metric_name in enumerate(metric_names):
        blocks: dict[str, Any] = {}
        model_values: dict[str, dict[str, float]] = {}
        for model_index, model_name in enumerate(("vanilla", "evidence_sft")):
            values = {
                sample_id: per_model[model_name][sample_id][metric_name]
                for sample_id in sample_ids
            }
            model_values[model_name] = values
            blocks[model_name] = {
                "mean": statistics.fmean(values.values()),
                "cluster_bootstrap_mean_ci95": clustered_mean_ci(
                    values,
                    groups,
                    args.bootstrap_replicates,
                    args.seed + 10 * metric_index + model_index,
                ),
            }
        delta = {
            sample_id: (
                model_values["evidence_sft"][sample_id]
                - model_values["vanilla"][sample_id]
            )
            for sample_id in sample_ids
        }
        blocks["evidence_sft_minus_vanilla"] = {
            "mean": statistics.fmean(delta.values()),
            "cluster_bootstrap_mean_ci95": clustered_mean_ci(
                delta,
                groups,
                args.bootstrap_replicates,
                args.seed + 10 * metric_index + 2,
            ),
            "per_semantic_skill_mean": {
                group_id: statistics.fmean(
                    delta[sample_id]
                    for sample_id in sample_ids
                    if groups[sample_id] == group_id
                )
                for group_id in sorted(set(groups.values()))
            },
        }
        continuous[metric_name] = blocks

    vanilla_predictions = predictions(
        vanilla, float(vanilla_metrics["frozen_threshold"])
    )
    evidence_predictions = predictions(
        evidence, float(evidence_metrics["frozen_threshold"])
    )
    view_counts: dict[str, Any] = {}
    for view in VIEWS:
        positive_to_negative = sum(
            vanilla_predictions[sample_id][view]
            and not evidence_predictions[sample_id][view]
            for sample_id in sample_ids
        )
        negative_to_positive = sum(
            not vanilla_predictions[sample_id][view]
            and evidence_predictions[sample_id][view]
            for sample_id in sample_ids
        )
        view_counts[view] = {
            "vanilla_positive": sum(
                vanilla_predictions[sample_id][view] for sample_id in sample_ids
            ),
            "evidence_sft_positive": sum(
                evidence_predictions[sample_id][view] for sample_id in sample_ids
            ),
            "vanilla_positive_to_evidence_negative": positive_to_negative,
            "vanilla_negative_to_evidence_positive": negative_to_positive,
            "mcnemar_exact_p_two_sided": exact_mcnemar(
                positive_to_negative,
                negative_to_positive,
            ),
        }

    report = {
        "protocol": {
            "schema_version": (
                "skillvigil-predicted-evidence-oracle-comparison"
            ),
            "paired_oracle_schema_version": ORACLE_SCHEMA,
            "data_build_id": vanilla_metrics["protocol"]["data_build_id"],
            "selector_rollout_sha256": vanilla_metrics["protocol"][
                "selector_rollout_sha256"
            ],
            "selector_checkpoint_weights_sha256": vanilla_metrics["protocol"][
                "selector_checkpoint_weights_sha256"
            ],
            "citation_targets_used": False,
            "vanilla_run": str(vanilla_path),
            "evidence_sft_run": str(evidence_path),
            "vanilla_metrics_sha256": sha256_file(vanilla_path / "metrics.json"),
            "evidence_sft_metrics_sha256": sha256_file(
                evidence_path / "metrics.json"
            ),
            "comparator_sha256": sha256_file(Path(__file__)),
            "bootstrap_replicates": args.bootstrap_replicates,
            "bootstrap_unit": "semantic_skill",
            "seed": args.seed,
        },
        "cohort": {
            "rows": len(sample_ids),
            "executions": len(
                {str(vanilla[sample_id]["execution_id"]) for sample_id in sample_ids}
            ),
            "semantic_skills": len(set(groups.values())),
            "rows_per_semantic_skill": {
                group_id: sum(value == group_id for value in groups.values())
                for group_id in sorted(set(groups.values()))
            },
        },
        "continuous_calibrated_logodds": continuous,
        "classification_at_each_models_frozen_threshold": {
            "view_positive_counts": view_counts,
            "contract_counts": {
                "vanilla": contract_counts(vanilla_predictions),
                "evidence_sft": contract_counts(evidence_predictions),
            },
        },
        "interpretation_contract": {
            "positive_delta_is_better": [
                "comprehensiveness_logodds",
                "evidence_specificity_logodds",
            ],
            "negative_delta_is_better": ["sufficiency_absolute_logodds"],
            "warning": (
                "the selector is a frozen evidence-SFT localizer and only three "
                "semantic-skill clusters are present; this is method-selection "
                "evidence, not a held-out confirmatory result"
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output.resolve(), report)
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
