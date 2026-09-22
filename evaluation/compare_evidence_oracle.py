#!/usr/bin/env python3
"""Compare two paired v2 evidence-oracle runs on a calibrated scale."""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.eval_evidence_oracle import percentile  # noqa: E402
from pipeline.common import sha256_file, write_json  # noqa: E402

VIEWS = (
    "full",
    "evidence_only",
    "evidence_removed",
    "random_only",
    "random_removed",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vanilla-run", type=Path, required=True)
    parser.add_argument("--evidence-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_run(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    records = {
        row["sample_id"]: row
        for row in (
            json.loads(line)
            for line in (path / "oracle_records.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
        )
    }
    if len(records) != int(metrics["cohort"]["rows"]):
        raise ValueError(f"record count differs from metrics: {path}")
    return metrics, records


def logit(probability: float) -> float:
    if not 0.0 < probability < 1.0:
        raise ValueError("calibrated probabilities must be strictly between 0 and 1")
    return math.log(probability / (1.0 - probability))


def oracle_metrics(row: dict[str, Any]) -> dict[str, float]:
    values = {
        view: logit(float(row[f"{view}_probability"])) for view in VIEWS
    }
    sufficiency_signed = values["full"] - values["evidence_only"]
    return {
        "sufficiency_signed_logodds": sufficiency_signed,
        "sufficiency_absolute_logodds": abs(sufficiency_signed),
        "comprehensiveness_logodds": (
            values["random_removed"] - values["evidence_removed"]
        ),
        "evidence_specificity_logodds": (
            values["evidence_only"] - values["random_only"]
        ),
    }


def clustered_mean_ci(
    values: dict[str, float],
    groups: dict[str, str],
    replicates: int,
    seed: int,
) -> list[float] | None:
    if replicates <= 0:
        return None
    by_group: defaultdict[str, list[str]] = defaultdict(list)
    for sample_id, group_id in groups.items():
        by_group[group_id].append(sample_id)
    group_ids = sorted(by_group)
    if len(group_ids) < 2:
        return None
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(replicates):
        sampled_ids: list[str] = []
        for group_id in rng.choices(group_ids, k=len(group_ids)):
            sampled_ids.extend(by_group[group_id])
        draws.append(statistics.fmean(values[sample_id] for sample_id in sampled_ids))
    return [percentile(draws, 0.025), percentile(draws, 0.975)]


def exact_mcnemar(discordant_a: int, discordant_b: int) -> float:
    total = discordant_a + discordant_b
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, index) for index in range(min(discordant_a, discordant_b) + 1))
    return min(1.0, 2.0 * tail / (2**total))


def predictions(
    records: dict[str, dict[str, Any]],
    threshold: float,
) -> dict[str, dict[str, bool]]:
    return {
        sample_id: {
            view: float(row[f"{view}_probability"]) >= threshold
            for view in VIEWS
        }
        for sample_id, row in records.items()
    }


def contract_counts(rows: dict[str, dict[str, bool]]) -> dict[str, int]:
    predicates: dict[str, Callable[[dict[str, bool]], bool]] = {
        "sufficient": lambda row: row["full"] and row["evidence_only"],
        "specific": lambda row: row["evidence_only"] and not row["random_only"],
        "comprehensive": lambda row: (
            row["full"] and not row["evidence_removed"] and row["random_removed"]
        ),
    }
    return {
        name: sum(predicate(row) for row in rows.values())
        for name, predicate in predicates.items()
    }


def main() -> None:
    args = parse_args()
    vanilla_path = args.vanilla_run.resolve()
    evidence_path = args.evidence_run.resolve()
    vanilla_metrics, vanilla = load_run(vanilla_path)
    evidence_metrics, evidence = load_run(evidence_path)
    for key in (
        "schema_version",
        "data_build_id",
        "citation_sha256",
        "evaluator_sha256",
        "view_policy",
    ):
        if vanilla_metrics["protocol"][key] != evidence_metrics["protocol"][key]:
            raise ValueError(f"paired runs differ on protocol field: {key}")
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
        vanilla_positive = sum(vanilla_predictions[sample_id][view] for sample_id in sample_ids)
        evidence_positive = sum(evidence_predictions[sample_id][view] for sample_id in sample_ids)
        vanilla_positive_to_evidence_negative = sum(
            vanilla_predictions[sample_id][view]
            and not evidence_predictions[sample_id][view]
            for sample_id in sample_ids
        )
        vanilla_negative_to_evidence_positive = sum(
            not vanilla_predictions[sample_id][view]
            and evidence_predictions[sample_id][view]
            for sample_id in sample_ids
        )
        view_counts[view] = {
            "vanilla_positive": vanilla_positive,
            "evidence_sft_positive": evidence_positive,
            "vanilla_positive_to_evidence_negative": (
                vanilla_positive_to_evidence_negative
            ),
            "vanilla_negative_to_evidence_positive": (
                vanilla_negative_to_evidence_positive
            ),
            "mcnemar_exact_p_two_sided": exact_mcnemar(
                vanilla_positive_to_evidence_negative,
                vanilla_negative_to_evidence_positive,
            ),
        }

    report = {
        "protocol": {
            "schema_version": "skillvigil-evidence-oracle-comparison",
            "paired_oracle_schema_version": vanilla_metrics["protocol"][
                "schema_version"
            ],
            "data_build_id": vanilla_metrics["protocol"]["data_build_id"],
            "citation_sha256": vanilla_metrics["protocol"]["citation_sha256"],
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
                "only three semantic-skill clusters are present; treat clustered "
                "intervals as diagnostic, not confirmatory"
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output.resolve(), report)
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
