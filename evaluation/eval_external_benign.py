#!/usr/bin/env python3
"""Score an external safe-only POST pack using a frozen reference calibrator."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.eval_bags import (  # noqa: E402
    aggregate_bags,
    benign_shift_metrics,
    calibrated_probability,
    checkpoint_training_provenance,
    flatten_instances,
    load_model,
    score_instances,
    sha256_file,
    verify_external_benign_pack,
)
from pipeline.common import (  # noqa: E402
    STAGE_CONTRACTS,
    verify_preflight_artifacts,
    write_json,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    defense_root = ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--external-benign-pack", type=Path, required=True)
    parser.add_argument(
        "--base",
        type=Path,
        default=defense_root / "models" / "Qwen3-1.7B",
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=ROOT / "artifacts",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--overwrite-output", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--swanlab-mode",
        choices=("offline", "online", "local", "disabled"),
        default="offline",
    )
    parser.add_argument("--swanlab-project", default="SkillVigil")
    return parser.parse_args()


def adapter_weights(checkpoint: Path) -> Path:
    checkpoint = checkpoint.resolve()
    path = next(
        (
            candidate
            for candidate in (
                checkpoint / "adapter_model.safetensors",
                checkpoint / "adapter_model.bin",
            )
            if candidate.is_file()
        ),
        None,
    )
    if path is None:
        raise FileNotFoundError(f"adapter weights are missing: {checkpoint}")
    return path


def prompt_contract_sha256() -> str:
    return hashlib.sha256(
        json.dumps(
            STAGE_CONTRACTS,
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def load_reference_run(
    run: Path,
    *,
    data_build_id: str,
    checkpoint_weights_sha256: str,
    base_config_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any], Path]:
    run = run.resolve()
    metrics_path = run / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"reference metrics are missing: {metrics_path}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    protocol = metrics.get("protocol") or {}
    if protocol.get("data_build_id") != data_build_id:
        raise ValueError("reference run uses a different parent data build")
    if protocol.get("checkpoint_weights_sha256") != checkpoint_weights_sha256:
        raise ValueError("reference run uses different checkpoint weights")
    if protocol.get("base_config_sha256") != base_config_sha256:
        raise ValueError("reference run uses a different base model config")
    if protocol.get("prompt_contract_sha256") != prompt_contract_sha256():
        raise ValueError("reference run uses a different verdict prompt contract")
    if protocol.get("calibration_source") != "main_calibration only":
        raise ValueError("reference run calibration source is not main_calibration")
    if protocol.get("aggregation") != (
        "maximum positive-vs-negative verdict logit margin"
    ):
        raise ValueError("reference run uses a different bag aggregation")

    expected_outputs = metrics.get("output_sha256") or {}
    for name in ("bag_scores.jsonl", "instance_scores.jsonl"):
        path = run / name
        if not path.is_file() or sha256_file(path) != expected_outputs.get(name):
            raise ValueError(f"reference run output is missing or changed: {name}")
    calibrator = (metrics.get("calibrators") or {}).get("POST")
    required = ("temperature", "bias", "threshold", "target_fpr")
    if not isinstance(calibrator, dict) or any(
        value not in calibrator for value in required
    ):
        raise ValueError("reference run has no complete POST calibrator")
    return metrics, calibrator, metrics_path


def main() -> None:
    args = parse_args()
    artifacts = args.artifacts.resolve()
    parent_manifest = verify_preflight_artifacts(artifacts)
    parent_build_id = str(parent_manifest["data_build_id"])
    checkpoint = args.ckpt.resolve()
    weights = adapter_weights(checkpoint)
    weights_sha256 = sha256_file(weights)
    base = args.base.resolve()
    base_config_sha256 = sha256_file(base / "config.json")
    checkpoint_provenance = checkpoint_training_provenance(
        checkpoint,
        parent_build_id,
        allow_legacy=False,
    )
    reference_metrics, calibrator, reference_metrics_path = load_reference_run(
        args.reference_run,
        data_build_id=parent_build_id,
        checkpoint_weights_sha256=weights_sha256,
        base_config_sha256=base_config_sha256,
    )
    pack_manifest, bags, eval_path = verify_external_benign_pack(
        args.external_benign_pack,
        parent_build_id,
    )
    instances, bag_instances = flatten_instances(bags, {})

    run_name = args.run_name or f"{checkpoint.name}-external-benign-shift"
    output = (
        args.output.resolve()
        if args.output
        else ROOT / "runs" / "evaluation" / run_name
    )
    if output.exists() and any(output.iterdir()) and not args.overwrite_output:
        raise SystemExit(
            f"output directory is not empty: {output}; choose a new --run-name "
            "or pass --overwrite-output explicitly"
        )
    output.mkdir(parents=True, exist_ok=True)

    max_length = int(reference_metrics["protocol"]["max_length"])
    protocol = {
        "schema_version": "skillvigil-external-benign-eval",
        "data_build_id": parent_build_id,
        "external_eval_pack_id": pack_manifest["external_eval_pack_id"],
        "external_eval_manifest_sha256": sha256_file(
            args.external_benign_pack.resolve() / "reports" / "manifest.json"
        ),
        "external_eval_data_sha256": sha256_file(eval_path),
        "reference_run": str(args.reference_run.resolve()),
        "reference_metrics_sha256": sha256_file(reference_metrics_path),
        "reference_output_sha256": reference_metrics["output_sha256"],
        "reference_evaluator_sha256": reference_metrics["protocol"].get(
            "evaluator_sha256"
        ),
        "calibration_source": "frozen POST calibrator from reference main_calibration",
        "checkpoint": str(checkpoint),
        "checkpoint_weights_sha256": weights_sha256,
        **checkpoint_provenance,
        "base_model": str(base),
        "base_config_sha256": base_config_sha256,
        "prompt_contract_sha256": prompt_contract_sha256(),
        "aggregation": "maximum positive-vs-negative verdict logit margin",
        "instance_scoring": "final-token logits with logits_to_keep=1",
        "batch_size": args.batch_size,
        "max_length": max_length,
        "bags": len(bags),
        "unique_instances": len(instances),
        "bootstrap_unit": "semantic skill group",
        "bootstrap_replicates": args.bootstrap_replicates,
        "seed": args.seed,
    }

    swanlab_module = None
    if args.swanlab_mode != "disabled":
        import swanlab

        swanlab_module = swanlab
        swanlab.init(
            project=args.swanlab_project,
            name=f"eval-{run_name}",
            description="SkillVigil external benign backend/provider-shift FAR",
            job_type="evaluation",
            group="SkillVigil-external-benign-shift",
            tags=["SkillVigil", "evaluation", "benign-shift", "safe-only"],
            mode=args.swanlab_mode,
            log_dir=str(ROOT / "runs" / "swanlab"),
            config=protocol,
        )

    try:
        model, tokenizer = load_model(base, checkpoint)
        instance_scores = score_instances(
            model,
            tokenizer,
            instances,
            args.batch_size,
            max_length,
        )
        records = aggregate_bags(bags, bag_instances, instance_scores)
        temperature = float(calibrator["temperature"])
        bias = float(calibrator["bias"])
        threshold = float(calibrator["threshold"])
        for record in records:
            record["probability"] = calibrated_probability(
                float(record["margin"]),
                temperature,
                bias,
            )
        report = {
            "protocol": protocol,
            "frozen_post_calibrator": calibrator,
            "external_benign_shift": benign_shift_metrics(
                records,
                threshold,
                args.bootstrap_replicates,
                args.seed,
            ),
            "format": {
                "bag_truncation_rate": sum(
                    bool(record["any_input_truncated"]) for record in records
                )
                / len(records),
                "mean_top1_verdict_rate": sum(
                    float(record["top1_verdict_rate"]) for record in records
                )
                / len(records),
            },
        }
        bag_scores_path = output / "bag_scores.jsonl"
        instance_scores_path = output / "instance_scores.jsonl"
        write_jsonl(bag_scores_path, records)
        write_jsonl(
            instance_scores_path,
            sorted(instance_scores.values(), key=lambda row: row["instance_key"]),
        )
        report["output_sha256"] = {
            "bag_scores.jsonl": sha256_file(bag_scores_path),
            "instance_scores.jsonl": sha256_file(instance_scores_path),
        }
        write_json(output / "metrics.json", report)
        if swanlab_module is not None:
            headline = {
                f"{cohort}/POST/false_alarm_rate": float(
                    block["false_alarm_rate"]
                )
                for cohort, block in report["external_benign_shift"][
                    "cohorts"
                ].items()
                if block.get("false_alarm_rate") is not None
            }
            swanlab_module.log(headline)
    finally:
        if swanlab_module is not None:
            swanlab_module.finish()


if __name__ == "__main__":
    main()
