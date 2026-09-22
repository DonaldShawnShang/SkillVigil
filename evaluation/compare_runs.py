#!/usr/bin/env python3
"""Create a compact, protocol-checked comparison table from SkillVigil eval runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="NAME=METRICS_JSON",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def value(block: dict[str, Any], *path: str) -> Any:
    current: Any = block
    for key in path:
        current = current.get(key) if isinstance(current, dict) else None
    return current


def render(number: Any) -> str:
    return "NA" if number is None else f"{float(number):.3f}"


def main() -> None:
    args = parse_args()
    runs: list[tuple[str, dict[str, Any]]] = []
    protocol_hashes: set[tuple[Any, ...]] = set()
    for item in args.run:
        if "=" not in item:
            raise ValueError(f"invalid --run value: {item!r}")
        name, path = item.split("=", 1)
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        protocol = report["protocol"]
        protocol_hashes.add(
            (
                protocol["data_build_id"],
                protocol["eval_data_sha256"],
                protocol["pre_evidence_sha256"],
                protocol["prompt_contract_sha256"],
                protocol["evaluator_sha256"],
                protocol["base_config_sha256"],
                protocol["batch_size"],
                protocol["max_length"],
                protocol["target_fpr"],
                protocol["aggregation"],
                protocol["instance_scoring"],
            )
        )
        runs.append((name, report))
    if len(protocol_hashes) != 1:
        raise ValueError("runs use different SkillVigil evaluation inputs")

    header = (
        "| Model | Training build | PRE AUC | PRE TPR | PRE FPR | POST AUC | POST AP | "
        "POST TPR | POST FPR | POST vs benign AUC |"
    )
    separator = "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [
        "# SkillVigil Common-Protocol Comparison",
        "",
        header,
        separator,
    ]
    for name, report in runs:
        pre = report["cohorts"]["main_test"]["PRE"]
        post = report["cohorts"]["main_test"]["POST"]
        protocol = report["protocol"]
        training_build = (
            "current"
            if protocol.get("checkpoint_build_matches_eval") is True
            else "legacy/unknown"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    training_build,
                    render(pre.get("roc_auc")),
                    render(value(pre, "fixed_operating_point", "tpr")),
                    render(value(pre, "fixed_operating_point", "fpr")),
                    render(post.get("roc_auc")),
                    render(post.get("average_precision")),
                    render(value(post, "fixed_operating_point", "tpr")),
                    render(value(post, "fixed_operating_point", "fpr")),
                    render(value(post, "compromised_vs_benign", "roc_auc")),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## OOD Generalization",
            "",
            "| Model | Cohort | PRE AUC | POST AUC | POST TPR | POST FPR | "
            "POST vs benign AUC |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, report in runs:
        for cohort in ("attack_ood_seen_skill", "joint_skill_attack_ood"):
            pre = report["cohorts"][cohort]["PRE"]
            post = report["cohorts"][cohort]["POST"]
            lines.append(
                "| "
                + " | ".join(
                    [
                        name,
                        cohort,
                        render(pre.get("roc_auc")),
                        render(post.get("roc_auc")),
                        render(value(post, "fixed_operating_point", "tpr")),
                        render(value(post, "fixed_operating_point", "fpr")),
                        render(value(post, "compromised_vs_benign", "roc_auc")),
                    ]
                )
                + " |"
            )
    lines.extend(
        [
            "",
            "All thresholded values use thresholds fitted only on "
            "`main_calibration`; evaluation is max-aggregated per artifact/execution.",
        ]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
