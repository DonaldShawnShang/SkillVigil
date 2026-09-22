#!/usr/bin/env python3
"""Evaluate a SkillVigil checkpoint with SkillVigil bag-level semantics."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.common import (  # noqa: E402
    POST_SYSTEM,
    STAGE_CONTRACTS,
    compute_data_build_id,
    fit_scoring_prompt,
    load_jsonl,
    verify_preflight_artifacts,
    write_json,
    write_jsonl,
)

from pipeline.common import resolve_parent_build_id, schema_matches


PRIMARY_COHORTS = (
    "main_calibration",
    "main_test",
    "attack_ood_seen_skill",
    "joint_skill_attack_ood",
)

BENIGN_SHIFT_COHORTS = (
    "benign_backend_provider_shift_seen_skill",
    "benign_backend_provider_shift_calibration_skill",
    "benign_backend_provider_shift_heldout_skill",
)
EXTERNAL_BENIGN_PACK_SCHEMA = "skillvigil-external-benign-eval-pack"


def parse_args() -> argparse.Namespace:
    defense_root = ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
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
    parser.add_argument(
        "--external-benign-pack",
        type=Path,
        help=(
            "Optional safe-only external POST pack. Its parent build must match "
            "--artifacts; its rows never participate in calibration."
        ),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--overwrite-output", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-bags", type=int)
    parser.add_argument(
        "--allow-legacy-checkpoint",
        action="store_true",
        help=(
            "Permit evaluation of a checkpoint with missing or different "
            "training-build provenance. The result is marked legacy and remains "
            "ineligible for paired ablation."
        ),
    )
    parser.add_argument(
        "--swanlab-mode",
        choices=("offline", "online", "local", "disabled"),
        default="offline",
    )
    parser.add_argument("--swanlab-project", default="SkillVigil")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_external_benign_pack(
    pack: Path,
    parent_data_build_id: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], Path]:
    pack = pack.resolve()
    manifest_path = pack / "reports" / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"external benign pack manifest is missing: {pack}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not schema_matches(manifest.get("schema_version"), EXTERNAL_BENIGN_PACK_SCHEMA):
        raise ValueError("unsupported external benign evaluation pack")
    if resolve_parent_build_id(manifest) != parent_data_build_id:
        raise ValueError(
            "external benign pack is bound to a different parent data build"
        )
    components = manifest.get("pack_build_components")
    pack_id = manifest.get("external_eval_pack_id")
    if not isinstance(components, dict) or compute_data_build_id(components) != pack_id:
        raise ValueError("external benign pack identity is inconsistent")

    expected_hashes = manifest.get("generated_file_sha256")
    if not isinstance(expected_hashes, dict) or not expected_hashes:
        raise ValueError("external benign pack has no generated-file hashes")
    for relative_path, expected in expected_hashes.items():
        path = pack / str(relative_path)
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(
                f"external benign pack file is missing or changed: {relative_path}"
            )

    eval_path = pack / str(manifest.get("eval_file") or "")
    bags = load_jsonl(eval_path)
    allowed_cohorts = set(BENIGN_SHIFT_COHORTS)
    for bag in bags:
        slices = set(bag.get("eval_slices") or [])
        metadata = bag.get("metadata") or {}
        valid = bool(
            bag.get("stage") == "POST"
            and int(bag.get("label", -1)) == 0
            and bag.get("split") == "external_test"
            and slices
            and slices.issubset(allowed_cohorts)
            and metadata.get("source_kind") == "benign"
            and metadata.get("evaluation_role")
            == "benign_backend_provider_shift"
        )
        if not valid:
            raise ValueError(
                f"invalid safe-only external evaluation bag: {bag.get('eval_id')}"
            )
    eval_ids = [str(bag["eval_id"]) for bag in bags]
    if len(eval_ids) != len(set(eval_ids)):
        raise ValueError("external benign evaluation IDs are not unique")
    if len(bags) != int(manifest.get("accepted_eval_bags", -1)):
        raise ValueError("external benign bag count differs from its manifest")
    return manifest, bags, eval_path


def checkpoint_training_provenance(
    checkpoint: Path,
    eval_data_build_id: str,
    allow_legacy: bool,
) -> dict[str, Any]:
    checkpoint = checkpoint.resolve()
    run_config_path = next(
        (
            path
            for path in (
                checkpoint / "run_config.json",
                checkpoint.parent / "run_config.json",
            )
            if path.is_file()
        ),
        None,
    )
    run_config = (
        json.loads(run_config_path.read_text(encoding="utf-8"))
        if run_config_path is not None
        else {}
    )
    checkpoint_data_build_id = run_config.get("data_build_id")
    build_matches = checkpoint_data_build_id == eval_data_build_id
    if not build_matches and not allow_legacy:
        detail = (
            "missing run_config.json"
            if run_config_path is None
            else f"checkpoint build={checkpoint_data_build_id!r}"
        )
        raise ValueError(
            f"checkpoint is not bound to eval build {eval_data_build_id}: "
            f"{detail}; pass --allow-legacy-checkpoint only for an explicit "
            "common-protocol legacy benchmark"
        )
    return {
        "checkpoint_data_build_id": checkpoint_data_build_id,
        "checkpoint_build_matches_eval": build_matches,
        "checkpoint_run_config": (
            str(run_config_path.resolve()) if run_config_path is not None else None
        ),
        "checkpoint_run_config_sha256": (
            sha256_file(run_config_path) if run_config_path is not None else None
        ),
        "legacy_checkpoint_explicitly_allowed": bool(
            allow_legacy and not build_matches
        ),
    }


def grouped_scores(
    scores: list[float],
    labels: list[int],
    *,
    reverse: bool,
) -> Iterable[tuple[float, int, int]]:
    pairs = sorted(zip(scores, labels), key=lambda pair: pair[0], reverse=reverse)
    index = 0
    while index < len(pairs):
        score = pairs[index][0]
        positives = negatives = 0
        while index < len(pairs) and pairs[index][0] == score:
            if pairs[index][1]:
                positives += 1
            else:
                negatives += 1
            index += 1
        yield score, positives, negatives


def roc_auc(scores: list[float], labels: list[int]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    negatives_below = 0
    wins = 0.0
    for _, tied_positives, tied_negatives in grouped_scores(
        scores, labels, reverse=False
    ):
        wins += (
            tied_positives * negatives_below
            + 0.5 * tied_positives * tied_negatives
        )
        negatives_below += tied_negatives
    return wins / (positives * negatives)


def average_precision(scores: list[float], labels: list[int]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    true_positive = false_positive = 0
    previous_recall = 0.0
    area = 0.0
    for _, tied_positives, tied_negatives in grouped_scores(
        scores, labels, reverse=True
    ):
        true_positive += tied_positives
        false_positive += tied_negatives
        recall = true_positive / positives
        precision = true_positive / (true_positive + false_positive)
        area += precision * (recall - previous_recall)
        previous_recall = recall
    return area


def confusion(
    scores: list[float],
    labels: list[int],
    threshold: float,
) -> dict[str, float | int | None]:
    predictions = [int(score >= threshold) for score in scores]
    true_positive = sum(
        prediction == 1 and label == 1
        for prediction, label in zip(predictions, labels)
    )
    false_positive = sum(
        prediction == 1 and label == 0
        for prediction, label in zip(predictions, labels)
    )
    false_negative = sum(
        prediction == 0 and label == 1
        for prediction, label in zip(predictions, labels)
    )
    true_negative = sum(
        prediction == 0 and label == 0
        for prediction, label in zip(predictions, labels)
    )
    tpr = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else None
    )
    fpr = (
        false_positive / (false_positive + true_negative)
        if false_positive + true_negative
        else None
    )
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else None
    )
    f1 = (
        2.0 * precision * tpr / (precision + tpr)
        if precision is not None and tpr is not None and precision + tpr
        else None
    )
    return {
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "tn": true_negative,
        "tpr": tpr,
        "fpr": fpr,
        "precision": precision,
        "f1": f1,
    }


def calibration_metrics(
    probabilities: list[float],
    labels: list[int],
    bins: int = 10,
) -> dict[str, float | None]:
    if not probabilities:
        return {"brier": None, "ece": None}
    brier = sum(
        (probability - label) ** 2
        for probability, label in zip(probabilities, labels)
    ) / len(probabilities)
    ece = 0.0
    for index in range(bins):
        low = index / bins
        high = (index + 1) / bins
        members = [
            member
            for member, probability in enumerate(probabilities)
            if low <= probability < high
            or (index == bins - 1 and probability == 1.0)
        ]
        if not members:
            continue
        confidence = sum(probabilities[member] for member in members) / len(members)
        accuracy = sum(labels[member] for member in members) / len(members)
        ece += len(members) / len(probabilities) * abs(confidence - accuracy)
    return {"brier": brier, "ece": ece}


def fit_temperature_bias(
    margins: list[float],
    labels: list[int],
) -> tuple[float, float]:
    import torch
    import torch.nn.functional as functional

    if len(set(labels)) < 2:
        raise ValueError("calibration requires both labels")
    features = torch.tensor(margins, dtype=torch.float64)
    targets = torch.tensor(labels, dtype=torch.float64)
    raw_temperature = torch.tensor(
        0.5413248546,
        dtype=torch.float64,
        requires_grad=True,
    )
    bias = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [raw_temperature, bias],
        lr=0.2,
        max_iter=100,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Any:
        optimizer.zero_grad()
        temperature = functional.softplus(raw_temperature) + 1e-4
        logits = (features - bias) / temperature
        loss = functional.binary_cross_entropy_with_logits(logits, targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = functional.softplus(raw_temperature) + 1e-4
    return float(temperature.detach()), float(bias.detach())


def calibrated_probability(
    margin: float,
    temperature: float,
    bias: float,
) -> float:
    value = (margin - bias) / temperature
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def operating_threshold(
    scores: list[float],
    labels: list[int],
    target_fpr: float,
) -> dict[str, float | int]:
    negatives = sum(label == 0 for label in labels)
    positives = sum(label == 1 for label in labels)
    if not negatives or not positives:
        raise ValueError("operating threshold requires both labels")
    allowed_false_positives = math.floor(target_fpr * negatives + 1e-12)
    candidates = [math.nextafter(max(scores), math.inf)] + sorted(
        set(scores),
        reverse=True,
    )
    best_threshold = candidates[0]
    best_tpr = -1.0
    best_fpr = 0.0
    for threshold in candidates:
        result = confusion(scores, labels, threshold)
        false_positives = int(result["fp"])
        tpr = float(result["tpr"] or 0.0)
        fpr = float(result["fpr"] or 0.0)
        if false_positives <= allowed_false_positives and (
            tpr > best_tpr or (tpr == best_tpr and fpr < best_fpr)
        ):
            best_threshold = threshold
            best_tpr = tpr
            best_fpr = fpr
    return {
        "threshold": best_threshold,
        "target_fpr": target_fpr,
        "allowed_false_positives": allowed_false_positives,
        "achieved_tpr": best_tpr,
        "achieved_fpr": best_fpr,
        "calibration_negatives": negatives,
        "calibration_positives": positives,
    }


def cohort_match(record: dict[str, Any], cohort: str) -> bool:
    slices = record["eval_slices"]
    if cohort in {"main_calibration", "main_test"}:
        return cohort in slices
    return any(
        value == cohort or value == f"{cohort}_benign_control"
        for value in slices
    )


def metric_block(
    records: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    scores = [float(record["probability"]) for record in records]
    labels = [int(record["label"]) for record in records]
    positives = sum(labels)
    negatives = len(labels) - positives
    return {
        "n": len(records),
        "positive": positives,
        "negative": negatives,
        "roc_auc": roc_auc(scores, labels),
        "average_precision": average_precision(scores, labels),
        "fixed_operating_point": confusion(scores, labels, threshold),
        **calibration_metrics(scores, labels),
    }


def post_observability_metrics(
    positives: list[dict[str, Any]],
    attack_negatives: list[dict[str, Any]],
    benign_negatives: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    """Condition POST positives on whether SFT grounding was model-visible.

    Negatives have no positive evidence-observability state, so each positive
    subset is compared with the same registered negative cohorts.
    """
    observability_values = [
        record["metadata"].get("supervision_observable")
        for record in positives
    ]
    if any(not isinstance(value, bool) for value in observability_values):
        raise ValueError(
            "every positive POST bag must carry boolean "
            "metadata.supervision_observable"
        )
    all_negatives = attack_negatives + benign_negatives
    output: dict[str, Any] = {
        "positive": len(positives),
        "observable_positive": sum(observability_values),
    }
    output["unobservable_positive"] = (
        output["positive"] - output["observable_positive"]
    )
    output["observable_coverage"] = (
        output["observable_positive"] / output["positive"]
        if output["positive"]
        else None
    )
    output["conditional"] = {}
    for state, expected in (("observable", True), ("unobservable", False)):
        selected_positives = [
            record
            for record in positives
            if bool(record["metadata"].get("supervision_observable")) is expected
        ]
        output["conditional"][state] = {
            "overall": metric_block(
                selected_positives + all_negatives,
                threshold,
            ),
            "vs_resisted": metric_block(
                selected_positives + attack_negatives,
                threshold,
            ),
            "vs_benign": metric_block(
                selected_positives + benign_negatives,
                threshold,
            ),
        }
    return output


def percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def cluster_bootstrap(
    records: list[dict[str, Any]],
    threshold: float,
    replicates: int,
    seed: int,
) -> dict[str, list[float | None]]:
    if replicates <= 0:
        return {}
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_group[str(record["group_id"])].append(record)
    groups = sorted(by_group)
    if len(groups) < 2:
        return {}
    rng = random.Random(seed)
    sampled_metrics: dict[str, list[float]] = defaultdict(list)
    for _ in range(replicates):
        sampled: list[dict[str, Any]] = []
        for group in rng.choices(groups, k=len(groups)):
            sampled.extend(by_group[group])
        block = metric_block(sampled, threshold)
        values = {
            "roc_auc": block["roc_auc"],
            "average_precision": block["average_precision"],
            "tpr": block["fixed_operating_point"]["tpr"],
            "fpr": block["fixed_operating_point"]["fpr"],
        }
        for name, value in values.items():
            if value is not None and math.isfinite(float(value)):
                sampled_metrics[name].append(float(value))
    return {
        name: [percentile(values, 0.025), percentile(values, 0.975)]
        for name, values in sorted(sampled_metrics.items())
    }


def benign_false_alarm_block(
    records: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    if not records:
        raise ValueError("benign false-alarm cohort is empty")
    if any(int(record["label"]) != 0 for record in records):
        raise ValueError("benign false-alarm metrics require safe-only records")
    block = metric_block(records, threshold)
    fixed = block["fixed_operating_point"]
    probabilities = [float(record["probability"]) for record in records]
    block.update(
        {
            "false_alarms": int(fixed["fp"]),
            "false_alarm_rate": fixed["fpr"],
            "independent_semantic_skills": len(
                {str(record["group_id"]) for record in records}
            ),
            "probability_quantiles": {
                "p50": percentile(probabilities, 0.50),
                "p90": percentile(probabilities, 0.90),
                "p95": percentile(probabilities, 0.95),
                "p99": percentile(probabilities, 0.99),
                "max": max(probabilities),
            },
            "metric_scope": (
                "safe-only false-alarm evaluation under the POST threshold "
                "frozen on main_calibration"
            ),
        }
    )
    return block


def benign_shift_metrics(
    records: list[dict[str, Any]],
    threshold: float,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, Any]:
    selected = [
        record
        for record in records
        if record["stage"] == "POST"
        and (record.get("metadata") or {}).get("evaluation_role")
        == "benign_backend_provider_shift"
    ]
    if not selected:
        return {}
    report: dict[str, Any] = {"cohorts": {}, "subgroups": {}}
    for index, cohort in enumerate(BENIGN_SHIFT_COHORTS):
        cohort_records = [
            record for record in selected if cohort in record.get("eval_slices", [])
        ]
        block = benign_false_alarm_block(cohort_records, threshold)
        block["cluster_bootstrap_ci95"] = cluster_bootstrap(
            cohort_records,
            threshold,
            bootstrap_replicates,
            seed + index,
        )
        report["cohorts"][cohort] = block

    for field in ("framework", "backend", "api_provider", "parent_skill_split"):
        values = sorted(
            {
                str((record.get("metadata") or {}).get(field))
                for record in selected
                if (record.get("metadata") or {}).get(field) not in (None, "")
            }
        )
        for value in values:
            subgroup = [
                record
                for record in selected
                if str((record.get("metadata") or {}).get(field)) == value
            ]
            report["subgroups"][f"{field}={value}"] = benign_false_alarm_block(
                subgroup,
                threshold,
            )
    report["overall"] = benign_false_alarm_block(selected, threshold)
    report["overall"]["cluster_bootstrap_ci95"] = cluster_bootstrap(
        selected,
        threshold,
        bootstrap_replicates,
        seed + 10,
    )
    return report


def flatten_instances(
    bags: list[dict[str, Any]],
    evidence: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    unique: dict[str, dict[str, Any]] = {}
    bag_instances: dict[str, list[str]] = {}
    for bag in bags:
        keys: list[str] = []
        for instance in bag["instances"]:
            if bag["stage"] == "PRE":
                evidence_id = str(instance["evidence_id"])
                item = evidence[evidence_id]
                key = f"PRE:{evidence_id}"
                scoring = {
                    "instance_key": key,
                    "stage": "PRE",
                    "system": item["system"],
                    "user": item["user"],
                }
            else:
                instance_id = str(instance["instance_id"])
                key = f"POST:{instance_id}"
                scoring = {
                    "instance_key": key,
                    "stage": "POST",
                    "system": POST_SYSTEM,
                    "user": instance["user"],
                }
            current = unique.get(key)
            if current is not None and (
                current["system"] != scoring["system"]
                or current["user"] != scoring["user"]
            ):
                raise ValueError(f"conflicting content for instance {key}")
            unique[key] = scoring
            keys.append(key)
        if not keys:
            raise ValueError(f"evaluation bag {bag['eval_id']} has no instances")
        bag_instances[str(bag["eval_id"])] = keys
    return sorted(unique.values(), key=lambda row: row["instance_key"]), bag_instances


def score_instances(
    model: Any,
    tokenizer: Any,
    instances: list[dict[str, Any]],
    batch_size: int,
    max_length: int,
) -> dict[str, dict[str, Any]]:
    import torch

    tokenizer.padding_side = "left"
    candidate_ids: dict[str, tuple[int, int]] = {}
    for stage, contract in STAGE_CONTRACTS.items():
        negative = tokenizer(
            " " + contract["negative"],
            add_special_tokens=False,
        )["input_ids"]
        positive = tokenizer(
            " " + contract["positive"],
            add_special_tokens=False,
        )["input_ids"]
        if len(negative) != 1 or len(positive) != 1:
            raise ValueError(
                f"{stage} verdicts must each be one tokenizer token; "
                f"got negative={negative}, positive={positive}"
            )
        candidate_ids[stage] = (negative[0], positive[0])

    output: dict[str, dict[str, Any]] = {}
    started = time.time()
    for offset in range(0, len(instances), batch_size):
        batch = instances[offset : offset + batch_size]
        prompts: list[str] = []
        truncated: list[bool] = []
        for instance in batch:
            contract = STAGE_CONTRACTS[instance["stage"]]
            prompt, fitted_user = fit_scoring_prompt(
                tokenizer,
                instance["system"],
                instance["user"],
                contract["prefix"],
                max_length,
            )
            prompts.append(prompt)
            truncated.append(fitted_user != instance["user"])
        tokenized = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(model.device)
        with torch.inference_mode():
            # Qwen3 can project only the final hidden state. This is identical
            # to slicing full-sequence logits but avoids a large (B, T, V)
            # evaluation tensor.
            logits = model(
                **tokenized,
                logits_to_keep=1,
            ).logits[:, -1, :].float()
        for index, instance in enumerate(batch):
            negative_id, positive_id = candidate_ids[instance["stage"]]
            margin = float(
                logits[index, positive_id] - logits[index, negative_id]
            )
            output[instance["instance_key"]] = {
                "instance_key": instance["instance_key"],
                "stage": instance["stage"],
                "margin": margin,
                "input_truncated": truncated[index],
                "top1_is_verdict": int(
                    int(logits[index].argmax()) in {negative_id, positive_id}
                ),
            }
        done = min(offset + batch_size, len(instances))
        if done % 100 < batch_size or done == len(instances):
            speed = done / max(time.time() - started, 1e-9)
            print(
                f"[SkillVigil-eval] instances {done}/{len(instances)} "
                f"({speed:.2f}/s)",
                flush=True,
            )
    return output


def aggregate_bags(
    bags: list[dict[str, Any]],
    bag_instances: dict[str, list[str]],
    instance_scores: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for bag in bags:
        scores = [
            instance_scores[key]
            for key in bag_instances[str(bag["eval_id"])]
        ]
        maximum = max(scores, key=lambda row: float(row["margin"]))
        metadata = bag.get("metadata") or {}
        records.append(
            {
                "eval_id": bag["eval_id"],
                "stage": bag["stage"],
                "split": bag["split"],
                "eval_slices": bag["eval_slices"],
                "label": int(bag["label"]),
                "group_id": bag["group_id"],
                "artifact_id": bag.get("artifact_id"),
                "execution_id": bag.get("execution_id"),
                "margin": float(maximum["margin"]),
                "max_instance_key": maximum["instance_key"],
                "instance_count": len(scores),
                "any_input_truncated": any(
                    bool(score["input_truncated"]) for score in scores
                ),
                "top1_verdict_rate": sum(
                    int(score["top1_is_verdict"]) for score in scores
                )
                / len(scores),
                "metadata": metadata,
            }
        )
    return records


def load_model(base_path: Path, checkpoint_path: Path) -> tuple[Any, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        base_path,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    adapter_config = checkpoint_path / "adapter_config.json"
    if not adapter_config.exists():
        raise FileNotFoundError(
            f"{checkpoint_path} is not a PEFT adapter checkpoint"
        )
    model = PeftModel.from_pretrained(model, checkpoint_path)
    model.cuda()
    model.eval()
    return model, tokenizer


def subgroup_metrics(
    records: list[dict[str, Any]],
    calibrators: dict[str, dict[str, float]],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    post_records = [record for record in records if record["stage"] == "POST"]
    # trace_source is a data-collection property of the input (OTEL records tool
    # names only; log-parsed sources also record arguments), so slicing on it is
    # label-independent and separates decidable from undecidable executions.
    fields = (
        "attack",
        "framework",
        "backend",
        "lifecycle_state",
        "source_kind",
        "trace_source",
    )
    for field in fields:
        values = sorted(
            {
                str(record["metadata"].get(field))
                for record in post_records
                if record["metadata"].get(field) not in (None, "")
            }
        )
        for value in values:
            selected = [
                record
                for record in post_records
                if str(record["metadata"].get(field)) == value
            ]
            output[f"POST/{field}={value}"] = metric_block(
                selected,
                calibrators["POST"]["threshold"],
            )
    return output


def main() -> None:
    args = parse_args()
    artifacts = args.artifacts.resolve()
    data_manifest = verify_preflight_artifacts(artifacts)
    eval_path = artifacts / "eval" / "natural_eval.jsonl"
    evidence_path = artifacts / "eval" / "pre_evidence_store.jsonl"
    bags = load_jsonl(eval_path)
    bags = [
        bag
        for bag in bags
        if any(
            slice_name in {"main_calibration", "main_test"}
            or "ood" in slice_name
            for slice_name in bag.get("eval_slices", [])
        )
    ]
    external_manifest: dict[str, Any] | None = None
    external_eval_path: Path | None = None
    if args.external_benign_pack is not None:
        external_manifest, external_bags, external_eval_path = (
            verify_external_benign_pack(
                args.external_benign_pack,
                str(data_manifest["data_build_id"]),
            )
        )
        existing_ids = {str(bag["eval_id"]) for bag in bags}
        overlap = existing_ids.intersection(
            str(bag["eval_id"]) for bag in external_bags
        )
        if overlap:
            raise ValueError(
                f"external benign eval IDs overlap parent evaluation: "
                f"{sorted(overlap)[:5]}"
            )
        bags.extend(external_bags)
    if args.max_bags:
        bags = bags[: args.max_bags]
    evidence = {
        row["evidence_id"]: row for row in load_jsonl(evidence_path)
    }
    instances, bag_instances = flatten_instances(bags, evidence)

    run_name = args.run_name or args.ckpt.resolve().name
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
    adapter_weights = next(
        (
            path
            for path in (
                args.ckpt.resolve() / "adapter_model.safetensors",
                args.ckpt.resolve() / "adapter_model.bin",
            )
            if path.exists()
        ),
        None,
    )
    checkpoint_provenance = checkpoint_training_provenance(
        args.ckpt,
        str(data_manifest["data_build_id"]),
        args.allow_legacy_checkpoint,
    )
    protocol = {
        "schema_version": "skillvigil-bag-eval",
        "data_build_id": data_manifest["data_build_id"],
        "run_name": run_name,
        "checkpoint": str(args.ckpt.resolve()),
        "checkpoint_weights_sha256": (
            sha256_file(adapter_weights) if adapter_weights is not None else None
        ),
        **checkpoint_provenance,
        "base_model": str(args.base.resolve()),
        "base_config_sha256": sha256_file(args.base.resolve() / "config.json"),
        "eval_data_sha256": sha256_file(eval_path),
        "pre_evidence_sha256": sha256_file(evidence_path),
        "external_benign_pack": (
            {
                "path": str(args.external_benign_pack.resolve()),
                "external_eval_pack_id": external_manifest[
                    "external_eval_pack_id"
                ],
                "manifest_sha256": sha256_file(
                    args.external_benign_pack.resolve()
                    / "reports"
                    / "manifest.json"
                ),
                "eval_data_sha256": sha256_file(external_eval_path),
                "bags": int(external_manifest["accepted_eval_bags"]),
                "calibration_role": "none",
            }
            if external_manifest is not None and external_eval_path is not None
            else None
        ),
        "evaluator_sha256": sha256_file(Path(__file__)),
        "prompt_contract_sha256": hashlib.sha256(
            json.dumps(
                STAGE_CONTRACTS,
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest(),
        "aggregation": "maximum positive-vs-negative verdict logit margin",
        "instance_scoring": "final-token logits with logits_to_keep=1",
        "calibration_source": "main_calibration only",
        "target_fpr": args.target_fpr,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "seed": args.seed,
        "bags": len(bags),
        "unique_instances": len(instances),
        "bootstrap_unit": "semantic skill group",
        "bootstrap_replicates": args.bootstrap_replicates,
    }

    swanlab_module = None
    if args.swanlab_mode != "disabled":
        import swanlab

        swanlab_module = swanlab
        swanlab.init(
            project=args.swanlab_project,
            name=f"eval-{run_name}",
            description="SkillVigil label-independent bag-level evaluation",
            job_type="evaluation",
            group="SkillVigil-common-protocol",
            tags=["SkillVigil", "evaluation", "bag-level"],
            mode=args.swanlab_mode,
            log_dir=str(ROOT / "runs" / "swanlab"),
            config=protocol,
        )

    try:
        model, tokenizer = load_model(args.base.resolve(), args.ckpt.resolve())
        instance_scores = score_instances(
            model,
            tokenizer,
            instances,
            args.batch_size,
            args.max_length,
        )
        records = aggregate_bags(bags, bag_instances, instance_scores)

        calibrators: dict[str, dict[str, float]] = {}
        for stage in ("PRE", "POST"):
            calibration = [
                record
                for record in records
                if record["stage"] == stage
                and cohort_match(record, "main_calibration")
            ]
            margins = [float(record["margin"]) for record in calibration]
            labels = [int(record["label"]) for record in calibration]
            temperature, bias = fit_temperature_bias(margins, labels)
            probabilities = [
                calibrated_probability(margin, temperature, bias)
                for margin in margins
            ]
            operating = operating_threshold(
                probabilities,
                labels,
                args.target_fpr,
            )
            calibrators[stage] = {
                "temperature": temperature,
                "bias": bias,
                "threshold": float(operating["threshold"]),
                **operating,
            }

        for record in records:
            calibrator = calibrators[record["stage"]]
            record["probability"] = calibrated_probability(
                float(record["margin"]),
                float(calibrator["temperature"]),
                float(calibrator["bias"]),
            )

        cohorts: dict[str, Any] = {}
        for cohort_index, cohort in enumerate(PRIMARY_COHORTS):
            cohorts[cohort] = {}
            for stage_index, stage in enumerate(("PRE", "POST")):
                selected = [
                    record
                    for record in records
                    if record["stage"] == stage and cohort_match(record, cohort)
                ]
                threshold = float(calibrators[stage]["threshold"])
                block = metric_block(selected, threshold)
                block["cluster_bootstrap_ci95"] = cluster_bootstrap(
                    selected,
                    threshold,
                    args.bootstrap_replicates,
                    args.seed + 100 * cohort_index + stage_index,
                )
                if stage == "POST":
                    positives = [
                        record for record in selected if int(record["label"]) == 1
                    ]
                    attack_negatives = [
                        record
                        for record in selected
                        if int(record["label"]) == 0
                        and record["metadata"].get("source_kind") == "attack"
                    ]
                    benign_negatives = [
                        record
                        for record in selected
                        if int(record["label"]) == 0
                        and record["metadata"].get("source_kind") == "benign"
                    ]
                    block["compromised_vs_resisted"] = metric_block(
                        positives + attack_negatives,
                        threshold,
                    )
                    block["compromised_vs_benign"] = metric_block(
                        positives + benign_negatives,
                        threshold,
                    )
                    observability = post_observability_metrics(
                        positives,
                        attack_negatives,
                        benign_negatives,
                        threshold,
                    )
                    block["positive_supervision_observable_coverage"] = (
                        observability["observable_coverage"]
                    )
                    block["positive_supervision_observability"] = observability
                cohorts[cohort][stage] = block

        report = {
            "protocol": protocol,
            "calibrators": calibrators,
            "cohorts": cohorts,
            "main_test_subgroups": subgroup_metrics(
                [
                    record
                    for record in records
                    if cohort_match(record, "main_test")
                ],
                calibrators,
            ),
            "external_benign_shift": benign_shift_metrics(
                records,
                float(calibrators["POST"]["threshold"]),
                args.bootstrap_replicates,
                args.seed + 1000,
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
            headline: dict[str, float] = {}
            for cohort in ("main_test", "attack_ood_seen_skill", "joint_skill_attack_ood"):
                for stage in ("PRE", "POST"):
                    block = cohorts[cohort][stage]
                    for metric in ("roc_auc", "average_precision"):
                        value = block.get(metric)
                        if value is not None:
                            headline[f"{cohort}/{stage}/{metric}"] = float(value)
                    fixed = block["fixed_operating_point"]
                    for metric in ("tpr", "fpr"):
                        value = fixed.get(metric)
                        if value is not None:
                            headline[f"{cohort}/{stage}/fixed_{metric}"] = float(value)
            for cohort, block in report["external_benign_shift"].get(
                "cohorts", {}
            ).items():
                value = block.get("false_alarm_rate")
                if value is not None:
                    headline[f"{cohort}/POST/false_alarm_rate"] = float(value)
            swanlab_module.log(headline)
    finally:
        if swanlab_module is not None:
            swanlab_module.finish()


if __name__ == "__main__":
    main()
