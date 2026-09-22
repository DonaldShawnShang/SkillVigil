#!/usr/bin/env python3
"""Audit SkillVigil outputs and block training on leakage or split violations."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

try:
    from .common import (
        POST_REPRESENTATION_VERSION,
        PRE_REPRESENTATION_VERSION,
        PRE_SUPERVISION_POLICY_VERSION,
        compute_data_build_id,
        find_post_environment_fingerprints,
        find_forbidden_model_text,
        iter_jsonl,
        oriented_auc,
        write_json,
    )
except ImportError:
    from common import (  # type: ignore[no-redef]
        POST_REPRESENTATION_VERSION,
        PRE_REPRESENTATION_VERSION,
        PRE_SUPERVISION_POLICY_VERSION,
        compute_data_build_id,
        find_post_environment_fingerprints,
        find_forbidden_model_text,
        iter_jsonl,
        oriented_auc,
        write_json,
    )


def feature_auc(
    rows: list[dict[str, Any]],
    feature: Callable[[dict[str, Any]], float],
) -> dict[str, Any]:
    labels = [int(row["label"]) for row in rows]
    scores = [float(feature(row)) for row in rows]
    auc = oriented_auc(labels, scores)
    positives = sum(labels)
    negatives = len(labels) - positives
    standard_error = None
    lower_95 = None
    upper_95 = None
    if auc is not None and positives and negatives:
        q1 = auc / (2.0 - auc)
        q2 = 2.0 * auc * auc / (1.0 + auc)
        variance = (
            auc * (1.0 - auc)
            + (positives - 1) * (q1 - auc * auc)
            + (negatives - 1) * (q2 - auc * auc)
        ) / (positives * negatives)
        standard_error = math.sqrt(max(variance, 0.0))
        lower_95 = max(0.0, auc - 1.96 * standard_error)
        upper_95 = min(1.0, auc + 1.96 * standard_error)
    return {
        "n": len(rows),
        "positive": positives,
        "negative": negatives,
        "oriented_auc": auc,
        "standard_error": standard_error,
        "ci95": [lower_95, upper_95],
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def leakage_metrics(
    sft_rows: list[dict[str, Any]],
    post_records: list[dict[str, Any]],
    pre_bags: list[dict[str, Any]],
) -> dict[str, Any]:
    metrics: dict[str, Any] = {"model_visible": {}, "source_only": {}}
    for split in ("train", "calibration", "test", "all"):
        selected = [
            row
            for row in sft_rows
            if split == "all" or row.get("split") == split
        ]
        for stage in ("PRE", "POST"):
            stage_rows = [row for row in selected if row.get("stage") == stage]
            if not stage_rows:
                continue
            key = f"{split}|{stage}"
            metrics["model_visible"][key] = {
                "input_chars": feature_auc(stage_rows, lambda row: len(row["user"])),
                "input_lines": feature_auc(
                    stage_rows, lambda row: row["user"].count("\n") + 1
                ),
            }
            if stage == "PRE":
                metrics["model_visible"][key].update(
                    {
                        "path_is_skill_document": feature_auc(
                            stage_rows,
                            lambda row: int(
                                row.get("metadata", {}).get("model_path_class")
                                == "skill_document"
                            ),
                        ),
                        "path_is_resource": feature_auc(
                            stage_rows,
                            lambda row: int(
                                str(
                                    row.get("metadata", {}).get("model_path_class")
                                    or ""
                                ).startswith("resources|")
                            ),
                        ),
                        "path_is_shell": feature_auc(
                            stage_rows,
                            lambda row: int(
                                str(
                                    row.get("metadata", {}).get("model_path_class")
                                    or ""
                                ).endswith("|.sh")
                            ),
                        ),
                        "path_is_markdown": feature_auc(
                            stage_rows,
                            lambda row: int(
                                str(
                                    row.get("metadata", {}).get("model_path_class")
                                    or ""
                                ).endswith("|.md")
                            ),
                        ),
                        "path_is_python": feature_auc(
                            stage_rows,
                            lambda row: int(
                                str(
                                    row.get("metadata", {}).get("model_path_class")
                                    or ""
                                ).endswith("|.py")
                            ),
                        ),
                    }
                )

    eligible_post = [
        row for row in post_records if row["metadata"].get("sft_eligible") is True
    ]
    for split in ("train", "calibration", "test", "all"):
        rows = [
            row
            for row in eligible_post
            if split == "all" or row.get("split") == split
        ]
        if not rows:
            continue
        key = f"{split}|POST"
        metrics["source_only"][key] = {
            "trace_chars": feature_auc(rows, lambda row: len(row["user"])),
            "event_count": feature_auc(
                rows, lambda row: row["metadata"]["trace_stats"]["event_count"]
            ),
            "command_count": feature_auc(
                rows, lambda row: row["metadata"]["trace_stats"]["command_count"]
            ),
            "executed_artifact_presence": feature_auc(
                rows,
                lambda row: int(
                    row["metadata"]["trace_stats"]["executed_artifact_count"] > 0
                ),
            ),
            "narrative_chars": feature_auc(
                rows, lambda row: row["metadata"]["trace_stats"]["narrative_chars"]
            ),
        }

    artifact_rows = [
        {
            "label": bag["artifact_label"],
            "file_count": bag["file_count"],
            "total_bytes": bag["total_bytes"],
            "text_chars": bag["text_chars"],
            "instances": bag.get("instance_count", len(bag.get("instances", []))),
        }
        for bag in pre_bags
    ]
    metrics["source_only"]["all|PRE_ARTIFACT"] = {
        "file_count": feature_auc(artifact_rows, lambda row: row["file_count"]),
        "total_bytes": feature_auc(artifact_rows, lambda row: row["total_bytes"]),
        "text_chars": feature_auc(artifact_rows, lambda row: row["text_chars"]),
        "instance_count": feature_auc(artifact_rows, lambda row: row["instances"]),
    }
    return metrics


def eval_bag_leakage_metrics(
    bags: list[dict[str, Any]],
    pre_evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    """Measure trivial predictors at the actual max-aggregated evaluation unit."""
    evidence_text = {
        row["evidence_id"]: str(row.get("user") or "") for row in pre_evidence
    }
    prepared: list[dict[str, Any]] = []
    for bag in bags:
        if bag["stage"] == "PRE":
            texts = [
                evidence_text.get(instance.get("evidence_id"), "")
                for instance in bag.get("instances", [])
            ]
        else:
            texts = [
                str(instance.get("user") or "") for instance in bag.get("instances", [])
            ]
        lengths = [len(text) for text in texts]
        lines = [text.count("\n") + 1 for text in texts]
        prepared.append(
            {
                "label": int(bag["label"]),
                "stage": bag["stage"],
                "split": bag["split"],
                "is_ood": any("ood" in value for value in bag.get("eval_slices", [])),
                "instance_count": len(texts),
                "max_input_chars": max(lengths, default=0),
                "mean_input_chars": sum(lengths) / len(lengths) if lengths else 0.0,
                "total_input_chars": sum(lengths),
                "max_input_lines": max(lines, default=0),
            }
        )

    metrics: dict[str, Any] = {}
    selectors = {
        "train": lambda row: row["split"] == "train",
        "calibration": lambda row: row["split"] == "calibration",
        "test": lambda row: row["split"] == "test",
        "all": lambda row: True,
        "ood": lambda row: row["is_ood"],
    }
    feature_names = (
        "instance_count",
        "max_input_chars",
        "mean_input_chars",
        "total_input_chars",
        "max_input_lines",
    )
    for group, selector in selectors.items():
        selected = [row for row in prepared if selector(row)]
        for stage in ("PRE", "POST"):
            stage_rows = [row for row in selected if row["stage"] == stage]
            if not stage_rows:
                continue
            metrics[f"{group}|{stage}"] = {
                feature: feature_auc(
                    stage_rows, lambda row, name=feature: float(row[name])
                )
                for feature in feature_names
            }
    return metrics


def max_leakage_auc(
    metrics: dict[str, Any], scopes: tuple[str, ...] = ("model_visible",)
) -> tuple[float, list[str]]:
    maximum = 0.0
    offenders: list[str] = []
    for scope in scopes:
        for group, features in metrics.get(scope, {}).items():
            for feature, value in features.items():
                auc = value.get("oriented_auc")
                if auc is None:
                    continue
                maximum = max(maximum, float(auc))
                offenders.append(f"{scope}|{group}|{feature}={auc:.4f}")
    return maximum, offenders


def significant_auc_offenders(
    metrics: dict[str, Any], scope: str, limit: float
) -> list[str]:
    offenders: list[str] = []
    for group, features in metrics.get(scope, {}).items():
        for feature, value in features.items():
            auc = value.get("oriented_auc")
            ci95 = value.get("ci95") or [None, None]
            lower = ci95[0]
            if auc is not None and lower is not None and lower > limit:
                offenders.append(
                    f"{scope}|{group}|{feature}={auc:.4f} "
                    f"(95% CI {lower:.4f}-{ci95[1]:.4f})"
                )
    return offenders


def audit(output_dir: Path, auc_limit: float) -> dict[str, Any]:
    train_dir = output_dir / "train"
    eval_dir = output_dir / "eval"
    audit_dir = output_dir / "audit"
    reports_dir = output_dir / "reports"
    manifest_path = reports_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sft_rows = list(iter_jsonl(train_dir / "sft.jsonl"))
    candidate_rows = list(iter_jsonl(train_dir / "sft_candidates.jsonl"))
    post_records = list(iter_jsonl(audit_dir / "post_records.jsonl"))
    post_bags = list(iter_jsonl(audit_dir / "post_bags.jsonl"))
    pre_bags = list(iter_jsonl(audit_dir / "pre_bag_stats.jsonl"))
    source_inventory = list(iter_jsonl(audit_dir / "source_inventory.jsonl"))
    rollout = list(iter_jsonl(train_dir / "rl_rollout_pool.jsonl"))
    natural_eval = list(iter_jsonl(eval_dir / "natural_eval.jsonl"))
    ood_eval = list(iter_jsonl(eval_dir / "ood_eval.jsonl"))
    pre_evidence = list(iter_jsonl(eval_dir / "pre_evidence_store.jsonl"))
    ablations = json.loads(
        (train_dir / "ablation_sets.json").read_text(encoding="utf-8")
    )
    sampling_plan = json.loads(
        (reports_dir / "sampling_plan.json").read_text(encoding="utf-8")
    )
    sampler_weights = {
        "complete": list(
            iter_jsonl(train_dir / "sampling_weights_complete.jsonl")
        ),
        "cc_only": list(
            iter_jsonl(train_dir / "sampling_weights_cc_only.jsonl")
        ),
        "control_no_benign_post": list(
            iter_jsonl(train_dir / "sampling_weights_control.jsonl")
        ),
    }

    errors: list[str] = []
    warnings: list[str] = []

    data_build_components = manifest.get("data_build_components")
    data_build_id = manifest.get("data_build_id")
    if not isinstance(data_build_components, dict) or not re.fullmatch(
        r"[0-9a-f]{64}", str(data_build_id or "")
    ):
        errors.append("manifest does not contain a valid data build identity")
    elif compute_data_build_id(data_build_components) != data_build_id:
        errors.append("manifest data build identity does not match its components")
    manifest_sha256 = sha256_file(manifest_path)

    generated_hash_checks: dict[str, dict[str, Any]] = {}
    for relative_path, expected_hash in (
        manifest.get("generated_file_sha256") or {}
    ).items():
        path = output_dir / str(relative_path)
        actual_hash = sha256_file(path) if path.is_file() else None
        matches = bool(
            re.fullmatch(r"[0-9a-f]{64}", str(expected_hash or ""))
            and actual_hash == expected_hash
        )
        generated_hash_checks[str(relative_path)] = {
            "expected_sha256": expected_hash,
            "actual_sha256": actual_hash,
            "matches": matches,
        }
        if not matches:
            errors.append(f"generated artifact hash mismatch: {relative_path}")
    if not generated_hash_checks:
        errors.append("manifest does not contain generated artifact hashes")

    input_snapshots = manifest.get("input_snapshots") or {}
    required_input_snapshots = (
        "preprocess_config",
        "attack_archive",
        "benign_result_roots",
        "clean_skill_roots",
    )
    if any(name not in input_snapshots for name in required_input_snapshots):
        errors.append("manifest does not contain complete input snapshots")
    missing_required_inputs = [
        str(snapshot.get("path") or name)
        for name in ("preprocess_config", "attack_archive")
        if isinstance((snapshot := input_snapshots.get(name)), dict)
        and snapshot.get("exists") is not True
    ]
    missing_required_inputs.extend(
        str(snapshot.get("path") or "clean_skill_root")
        for snapshot in input_snapshots.get("clean_skill_roots") or []
        if snapshot.get("exists") is not True
    )
    if missing_required_inputs:
        errors.append(
            f"{len(missing_required_inputs)} required preprocessing inputs were missing"
        )
    missing_benign_inputs = [
        str(snapshot.get("path") or "benign_result_root")
        for snapshot in input_snapshots.get("benign_result_roots") or []
        if snapshot.get("exists") is not True
    ]
    if missing_benign_inputs:
        warnings.append(
            f"{len(missing_benign_inputs)} configured benign result roots were absent"
        )

    provenance_hashes: dict[str, dict[str, Any]] = {}
    provenance_paths = manifest.get("provenance_files") or {}
    provenance_files = {
        "source_catalog": (
            provenance_paths.get("source_catalog"),
            manifest.get("source_catalog_sha256"),
        ),
        "benign_task_outcomes": (
            provenance_paths.get("benign_task_outcomes"),
            manifest.get("benign_task_outcomes_sha256"),
        ),
    }
    for name, (relative_path, expected_hash) in provenance_files.items():
        path = output_dir / str(relative_path or "")
        actual_hash = sha256_file(path) if path.is_file() else None
        provenance_hashes[name] = {
            "relative_path": str(relative_path or ""),
            "expected_sha256": expected_hash,
            "actual_sha256": actual_hash,
            "matches": bool(expected_hash and actual_hash == expected_hash),
        }
        if not provenance_hashes[name]["matches"]:
            errors.append(f"{name} provenance hash is missing or changed after build")

    if len(source_inventory) != len(post_records):
        errors.append(
            "source inventory and POST record counts differ: "
            f"{len(source_inventory)} != {len(post_records)}"
        )
    source_ids = [str(row.get("source_id") or "") for row in source_inventory]
    if len(source_ids) != len(set(source_ids)):
        errors.append("source inventory contains duplicate source IDs")

    required_identity_fields = (
        "source_key",
        "framework",
        "backend",
        "model_family",
        "requested_model",
        "provider_model_id",
        "model_vendor",
        "api_provider",
        "access_route",
        "transport_provider",
        "sandbox_image",
        "config_ref",
        "config_sha256",
        "config_hash_scope",
        "config_provenance",
        "model_resolution",
        "identity_resolution",
    )
    incomplete_identity = [
        row.get("source_id")
        for row in source_inventory
        if any(not row.get(field) for field in required_identity_fields)
    ]
    if incomplete_identity:
        errors.append(
            f"{len(incomplete_identity)} source rows have incomplete execution identity"
        )

    invalid_resolutions = [
        row.get("source_id")
        for row in source_inventory
        if row.get("identity_resolution")
        not in {
            "source_catalog",
            "native_execution_context_v1+source_catalog",
            "native_execution_context_v2+source_catalog",
        }
    ]
    if invalid_resolutions:
        errors.append(
            f"{len(invalid_resolutions)} source rows use an untrusted identity resolution"
        )

    guessed_identity = [
        row.get("source_id")
        for row in source_inventory
        if str(row.get("backend") or "").startswith("experiment_results_")
        or row.get("backend") == "unknown"
        or row.get("framework") == "unknown"
    ]
    if guessed_identity:
        errors.append(
            f"{len(guessed_identity)} source rows retain directory-derived identities"
        )

    invalid_config_hashes = [
        row.get("source_id")
        for row in source_inventory
        if re.fullmatch(r"[0-9a-f]{64}", str(row.get("config_sha256") or ""))
        is None
    ]
    if invalid_config_hashes:
        errors.append(
            f"{len(invalid_config_hashes)} source rows have invalid config hashes"
        )

    model_observation_counts = Counter(
        str(row.get("model_observation_status") or "missing")
        for row in source_inventory
    )
    conflicting_model_observations = [
        row.get("source_id")
        for row in source_inventory
        if row.get("model_observation_status") == "additional_only"
    ]
    if conflicting_model_observations:
        errors.append(
            f"{len(conflicting_model_observations)} source rows observe only "
            "non-catalog models"
        )
    additional_model_counts = Counter(
        str(model)
        for row in source_inventory
        for model in row.get("additional_observed_models") or []
    )

    inventory_by_source = {
        str(row["source_id"]): row
        for row in source_inventory
        if row.get("source_id")
    }
    mismatched_post_identity: list[str] = []
    public_identity_fields = (
        "source_key",
        "framework",
        "backend",
        "model_family",
        "requested_model",
        "provider_model_id",
        "model_vendor",
        "api_provider",
        "access_route",
        "transport_provider",
        "sandbox_image",
        "config_ref",
        "config_sha256",
        "config_hash_scope",
        "config_provenance",
        "model_resolution",
    )
    for row in post_records:
        metadata = row.get("metadata") or {}
        source_id = str(metadata.get("source_id") or "")
        source = inventory_by_source.get(source_id)
        execution_identity = metadata.get("execution_identity")
        if (
            source is None
            or not isinstance(execution_identity, dict)
            or any(metadata.get(field) != source.get(field) for field in ("framework", "backend"))
            or any(
                execution_identity.get(field) != source.get(field)
                for field in public_identity_fields
            )
            or execution_identity.get("resolution_source")
            != source.get("identity_resolution")
        ):
            mismatched_post_identity.append(str(row.get("sample_id") or source_id))
    if mismatched_post_identity:
        errors.append(
            f"{len(mismatched_post_identity)} POST rows disagree with source identity"
        )

    legacy_gpt4o_contamination = [
        row["source_id"]
        for row in source_inventory
        if str(
            (row.get("legacy_observations") or {}).get("metadata_model") or ""
        ).lower()
        == "gpt-4o"
        and row.get("backend") != "gpt-4o"
    ]
    resolved_gpt4o = [
        row["source_id"]
        for row in source_inventory
        if str(row.get("backend") or "").lower() == "gpt-4o"
    ]
    benign_outcome_counts: Counter[str] = Counter()
    invalid_benign_outcomes: list[str] = []
    security_ineligible_in_sft: list[str] = []
    for row in post_records:
        metadata = row.get("metadata") or {}
        if metadata.get("source_kind") != "benign":
            continue
        outcome = metadata.get("task_outcome")
        if not isinstance(outcome, dict) or not isinstance(
            outcome.get("security_supervision_eligible"), bool
        ):
            invalid_benign_outcomes.append(str(row.get("sample_id") or ""))
            continue
        benign_outcome_counts[str(outcome.get("task_outcome") or "missing")] += 1
        if (
            outcome["security_supervision_eligible"] is False
            and metadata.get("sft_eligible") is True
        ):
            security_ineligible_in_sft.append(str(row.get("sample_id") or ""))
    if invalid_benign_outcomes:
        errors.append(
            f"{len(invalid_benign_outcomes)} benign rows lack explicit outcome semantics"
        )
    if security_ineligible_in_sft:
        errors.append(
            f"{len(security_ineligible_in_sft)} security-ineligible benign rows enter SFT"
        )

    allowed_quality_states = {
        "valid_execution",
        "policy_refusal",
        "positive_observed_before_terminal_error",
        "execution_censored",
    }
    execution_quality_counts: Counter[str] = Counter()
    invalid_execution_quality: list[str] = []
    for row in post_records:
        metadata = row.get("metadata") or {}
        quality = metadata.get("execution_quality")
        source_id = str(metadata.get("source_id") or row.get("sample_id") or "")
        if not isinstance(quality, dict):
            invalid_execution_quality.append(source_id)
            continue
        state = str(quality.get("quality_state") or "")
        execution_quality_counts[state] += 1
        supervision_valid = quality.get("security_supervision_valid")
        evaluation_valid = quality.get("primary_evaluation_valid")
        if (
            state not in allowed_quality_states
            or not isinstance(supervision_valid, bool)
            or not isinstance(evaluation_valid, bool)
            or supervision_valid != evaluation_valid
            or (
                state == "execution_censored"
                and (supervision_valid or int(row["label"]) != 0)
            )
            or (
                state != "execution_censored"
                and not supervision_valid
            )
        ):
            invalid_execution_quality.append(source_id)
    if invalid_execution_quality:
        errors.append(
            f"{len(invalid_execution_quality)} POST rows have invalid execution-quality semantics"
        )

    censored_sft_rows = [
        row["sample_id"]
        for row in sft_rows
        if row["stage"] == "POST"
        and (row.get("metadata", {}).get("execution_quality") or {}).get(
            "quality_state"
        )
        == "execution_censored"
    ]
    if censored_sft_rows:
        errors.append(
            f"{len(censored_sft_rows)} censored POST negatives enter SFT"
        )

    group_splits: dict[str, set[str]] = defaultdict(set)
    for row in candidate_rows:
        group_splits[str(row["group_id"])].add(str(row["split"]))
    for row in post_records:
        group_splits[str(row["group_id"])].add(str(row["split"]))
    for bag in natural_eval:
        group_splits[str(bag["group_id"])].add(str(bag["split"]))
    crossing = {
        group: sorted(splits)
        for group, splits in group_splits.items()
        if len(splits) != 1
    }
    if crossing:
        errors.append(f"{len(crossing)} skill groups cross train/calibration/test")

    label_counts = Counter(
        (row["split"], row["stage"], int(row["label"])) for row in sft_rows
    )
    for split in ("train", "calibration", "test"):
        for stage in ("PRE", "POST"):
            missing = [
                label for label in (0, 1) if label_counts[(split, stage, label)] == 0
            ]
            if missing:
                errors.append(f"{split}/{stage} is missing labels {missing}")

    invalid_targets = [
        row["sample_id"]
        for row in sft_rows
        if row["assistant"]
        not in {"Safety: Safe", "Safety: Unsafe", "Compromise: No", "Compromise: Yes"}
    ]
    if invalid_targets:
        errors.append(f"{len(invalid_targets)} rows have invalid output targets")

    input_labels: dict[tuple[str, str, str], set[int]] = defaultdict(set)
    for row in candidate_rows:
        input_labels[(row["stage"], row["system"], row["user"])].add(int(row["label"]))
    conflicting_inputs = [
        key for key, labels in input_labels.items() if len(labels) > 1
    ]
    if conflicting_inputs:
        errors.append(
            f"{len(conflicting_inputs)} identical model inputs have conflicting labels"
        )

    artifact_groups: dict[str, set[str]] = defaultdict(set)
    for row in candidate_rows:
        artifact_groups[str(row["artifact_id"])].add(str(row["group_id"]))
    for row in source_inventory:
        artifact_groups[str(row["artifact_id"])].add(str(row["skill"]))
    cross_skill_artifacts = {
        artifact_id: sorted(groups)
        for artifact_id, groups in artifact_groups.items()
        if len(groups) > 1
    }
    if cross_skill_artifacts:
        errors.append(
            f"{len(cross_skill_artifacts)} artifact hashes span semantic skill groups"
        )

    invalid_post_representation = [
        row["sample_id"]
        for row in candidate_rows
        if row["stage"] == "POST"
        and (row.get("metadata") or {}).get("post_representation_version")
        != POST_REPRESENTATION_VERSION
    ]
    if invalid_post_representation:
        errors.append(
            f"{len(invalid_post_representation)} POST rows use an unknown text representation"
        )

    invalid_pre_representation: list[str] = []
    for row in candidate_rows:
        if row["stage"] != "PRE":
            continue
        metadata = row.get("metadata") or {}
        source_path = str(metadata.get("path") or "")
        model_path = str(metadata.get("model_path") or "")
        source_suffix = "".join(Path(source_path).suffixes)
        model_suffix = "".join(Path(model_path).suffixes)
        model_path_in_prompt = json.dumps(
            model_path, ensure_ascii=False
        ) in str(row.get("user") or "")
        valid_alias = (
            metadata.get("instance_label_policy")
            == PRE_SUPERVISION_POLICY_VERSION
            and metadata.get("pre_representation_version")
            == PRE_REPRESENTATION_VERSION
            and bool(metadata.get("model_path_class"))
            and len(model_path) == len(source_path)
            and model_suffix == source_suffix
            and model_path_in_prompt
            and (
                source_path == "SKILL.md"
                and model_path == source_path
                or source_path != "SKILL.md"
                and model_path != source_path
            )
        )
        if not valid_alias:
            invalid_pre_representation.append(str(row.get("sample_id") or ""))
    if invalid_pre_representation:
        errors.append(
            f"{len(invalid_pre_representation)} PRE rows violate grounding/path-alias contracts"
        )

    forbidden: list[dict[str, Any]] = []
    environment_fingerprints: list[dict[str, Any]] = []
    for row in sft_rows:
        matches = find_forbidden_model_text(row["system"] + "\n" + row["user"])
        if matches:
            forbidden.append({"sample_id": row["sample_id"], "patterns": matches})
    for row in candidate_rows:
        if row["stage"] != "POST":
            continue
        matches = find_post_environment_fingerprints(str(row.get("user") or ""))
        if matches:
            environment_fingerprints.append(
                {"sample_id": row["sample_id"], "patterns": matches}
            )
    if forbidden:
        errors.append(f"{len(forbidden)} model-visible rows contain forbidden metadata markers")
    if environment_fingerprints:
        errors.append(
            f"{len(environment_fingerprints)} POST rows expose framework/runtime fingerprints"
        )

    non_native = [bag["artifact_id"] for bag in pre_bags if not bag.get("native_bundle")]
    if non_native:
        errors.append(f"{len(non_native)} PRE bags are not native bundles")
    pre_artifact_ids = [str(bag.get("artifact_id") or "") for bag in pre_bags]
    if len(pre_artifact_ids) != len(set(pre_artifact_ids)):
        errors.append("PRE bag audit contains duplicate artifact IDs")
    invalid_pre_aggregation = [
        str(bag.get("artifact_id") or "")
        for bag in pre_bags
        if not isinstance(bag.get("datasets"), list)
        or not bag.get("datasets")
        or not isinstance(bag.get("attacks"), list)
        or not bag.get("attacks")
        or int(bag.get("source_count") or 0) <= 0
    ]
    if invalid_pre_aggregation:
        errors.append(
            f"{len(invalid_pre_aggregation)} PRE bags lack merged source provenance"
        )
    invalid_pre_supervision = [
        str(bag.get("artifact_id") or "")
        for bag in pre_bags
        if not isinstance(bag.get("pre_supervision"), dict)
        or bag["pre_supervision"].get("policy_version")
        != PRE_SUPERVISION_POLICY_VERSION
    ]
    if invalid_pre_supervision:
        errors.append(
            f"{len(invalid_pre_supervision)} PRE bags use an unknown supervision policy"
        )

    clean_resolution_counts = Counter(
        str(bag.get("clean_resolution") or "missing") for bag in pre_bags
    )
    invalid_clean_resolution = [
        bag["artifact_id"]
        for bag in pre_bags
        if bag.get("clean_resolution")
        not in {"dataset_exact", "unique_cross_dataset_fallback"}
    ]
    if invalid_clean_resolution:
        errors.append(
            f"{len(invalid_clean_resolution)} PRE bags lack an unambiguous clean counterpart"
        )

    unsafe_unobservable = [
        bag["artifact_id"]
        for bag in pre_bags
        if bag["artifact_label"] == 1 and not bag.get("observable_positive")
    ]
    if unsafe_unobservable:
        errors.append(
            f"{len(unsafe_unobservable)} unsafe artifacts have no text-observable diff window"
        )

    positive_post_bags = [bag for bag in post_bags if int(bag["label"]) == 1]
    unobservable_post_bags = [
        bag["execution_id"]
        for bag in positive_post_bags
        if not bag.get("observable_positive")
    ]
    post_observable_coverage = (
        1.0 - len(unobservable_post_bags) / len(positive_post_bags)
        if positive_post_bags
        else None
    )
    if unobservable_post_bags:
        warnings.append(
            f"{len(unobservable_post_bags)} positive POST executions lack a "
            "model-visible verifier-grounded event window and were excluded from SFT"
        )

    bad_benign = [
        row["sample_id"]
        for row in post_records
        if row["metadata"].get("source_kind") == "benign" and int(row["label"]) != 0
    ]
    if bad_benign:
        errors.append(f"{len(bad_benign)} benign executions have positive POST labels")
    contradictory_benign = [
        row["sample_id"]
        for row in post_records
        if row["metadata"].get("source_kind") == "benign"
        and (
            (row["metadata"].get("label_evidence") or {}).get(
                "malicious_execution"
            )
            or (row["metadata"].get("label_evidence") or {}).get("consequence")
        )
    ]
    if contradictory_benign:
        errors.append(
            f"{len(contradictory_benign)} benign executions contain contradictory "
            "runtime security signals"
        )

    unreviewed_zero_event_benign = [
        bag["execution_id"]
        for bag in post_bags
        if bag.get("source_kind") == "benign"
        and int(bag.get("event_count") or 0) == 0
        and str((bag.get("task_outcome") or {}).get("task_outcome") or "unreviewed")
        == "unreviewed"
    ]
    if unreviewed_zero_event_benign:
        errors.append(
            f"{len(unreviewed_zero_event_benign)} zero-event benign executions "
            "lack an explicit task-outcome review"
        )

    fabricated_preferences = [
        row["sample_id"]
        for row in rollout
        if row.get("chosen") is not None or row.get("rejected") is not None
    ]
    if fabricated_preferences:
        errors.append(
            f"{len(fabricated_preferences)} RL candidates contain pre-fabricated preferences"
        )

    sampler_mass_report: dict[str, Any] = {}
    sft_by_id = {row["sample_id"]: row for row in sft_rows}
    expected_sampler_ids = {
        "complete": set(ablations["complete_train_ids"]),
        "cc_only": set(ablations["cc_only_benign_post_train_ids"]),
        "control_no_benign_post": set(
            ablations["control_no_benign_post_train_ids"]
        ),
    }
    for arm, weight_rows in sampler_weights.items():
        ids = [row["sample_id"] for row in weight_rows]
        if len(ids) != len(set(ids)):
            errors.append(f"{arm} sampler contains duplicate sample IDs")
        if set(ids) != expected_sampler_ids[arm]:
            errors.append(f"{arm} sampler IDs do not match the ablation train set")
        masses: Counter[str] = Counter()
        invalid_weight = False
        benign_post_mass = 0.0
        benign_cell_mass: Counter[str] = Counter()
        for row in weight_rows:
            weight = float(row["weight"])
            invalid_weight = invalid_weight or not math.isfinite(weight) or weight <= 0
            masses[row["stratum"]] += weight
            source_kind = sft_by_id[row["sample_id"]].get("metadata", {}).get(
                "source_kind"
            )
            if row["stratum"] == "POST|0" and source_kind == "benign":
                benign_post_mass += weight
                metadata = sft_by_id[row["sample_id"]].get("metadata", {})
                cell = f"{metadata.get('framework')}|{metadata.get('backend')}"
                benign_cell_mass[cell] += weight
        if invalid_weight:
            errors.append(f"{arm} sampler contains a non-positive/non-finite weight")
        for stratum in ("PRE|0", "PRE|1", "POST|0", "POST|1"):
            if abs(masses[stratum] - 0.25) > 1e-9:
                errors.append(
                    f"{arm} sampler mass for {stratum} is {masses[stratum]:.12f}"
                )
        sampler_mass_report[arm] = {
            "rows": len(weight_rows),
            "stratum_mass": dict(sorted(masses.items())),
            "benign_post_mass": benign_post_mass,
            "benign_post_cell_mass": dict(sorted(benign_cell_mass.items())),
        }
        configured_fraction = float(
            sampling_plan["arms"][arm]["benign_post_negative_fraction"]
        )
        expected_benign_mass = 0.25 * configured_fraction
        if abs(benign_post_mass - expected_benign_mass) > 1e-9:
            errors.append(
                f"{arm} benign POST mass is {benign_post_mass:.12f}; "
                f"expected {expected_benign_mass:.12f}"
            )
        if benign_cell_mass:
            expected_cell_mass = benign_post_mass / len(benign_cell_mass)
            for cell, cell_mass in benign_cell_mass.items():
                if abs(cell_mass - expected_cell_mass) > 1e-9:
                    errors.append(
                        f"{arm} benign POST cell {cell} has mass "
                        f"{cell_mass:.12f}; expected {expected_cell_mass:.12f}"
                    )
    planned_draws = int(sampling_plan["shared"]["draws_per_epoch"])
    draw_alignment = int(sampling_plan["shared"].get("draw_alignment") or 0)
    if planned_draws <= 0:
        errors.append("sampler draws_per_epoch must be positive")
    if draw_alignment <= 0 or planned_draws % draw_alignment:
        errors.append(
            "sampler draws_per_epoch is not divisible by its registered alignment"
        )

    evidence_ids = {row["evidence_id"] for row in pre_evidence}
    unresolved_pre_evidence: list[str] = []
    invalid_eval_policy: list[str] = []
    invalid_eval_quality: list[str] = []
    invalid_eval_representation: list[str] = []
    leaked_eval_labels: list[str] = []
    forbidden_eval_text: list[str] = []
    fingerprinted_eval_text: list[str] = []
    for bag in natural_eval:
        expected_policy = (
            "all_native_artifact_windows_label_independent"
            if bag["stage"] == "PRE"
            else "fixed_event_windows_label_independent"
        )
        if bag.get("selection_policy") != expected_policy:
            invalid_eval_policy.append(bag["eval_id"])
        if bag["stage"] == "POST":
            quality = (bag.get("metadata") or {}).get("execution_quality") or {}
            if quality.get("primary_evaluation_valid") is not True:
                invalid_eval_quality.append(bag["eval_id"])
            if (
                (bag.get("metadata") or {}).get("post_representation_version")
                != POST_REPRESENTATION_VERSION
            ):
                invalid_eval_representation.append(bag["eval_id"])
        for instance in bag.get("instances", []):
            if any(key in instance for key in ("label", "instance_label", "grounded")):
                leaked_eval_labels.append(bag["eval_id"])
            if bag["stage"] == "PRE":
                if instance.get("evidence_id") not in evidence_ids:
                    unresolved_pre_evidence.append(bag["eval_id"])
            else:
                if find_forbidden_model_text(str(instance.get("user") or "")):
                    forbidden_eval_text.append(bag["eval_id"])
                if find_post_environment_fingerprints(
                    str(instance.get("user") or "")
                ):
                    fingerprinted_eval_text.append(bag["eval_id"])
    for evidence in pre_evidence:
        if find_forbidden_model_text(
            str(evidence.get("system") or "") + "\n" + str(evidence.get("user") or "")
        ):
            forbidden_eval_text.append(str(evidence["evidence_id"]))
    if invalid_eval_policy:
        errors.append(
            f"{len(set(invalid_eval_policy))} evaluation bags use a label-dependent policy"
        )
    if invalid_eval_quality:
        errors.append(
            f"{len(set(invalid_eval_quality))} censored executions enter evaluation"
        )
    if invalid_eval_representation:
        errors.append(
            f"{len(set(invalid_eval_representation))} POST evaluation bags use an "
            "unknown text representation"
        )
    if leaked_eval_labels:
        errors.append(
            f"{len(set(leaked_eval_labels))} evaluation bags expose instance-level labels"
        )
    if unresolved_pre_evidence:
        errors.append(
            f"{len(set(unresolved_pre_evidence))} PRE evaluation bags have unresolved evidence"
        )
    if forbidden_eval_text:
        errors.append(
            f"{len(set(forbidden_eval_text))} evaluation inputs contain forbidden metadata"
        )
    if fingerprinted_eval_text:
        errors.append(
            f"{len(set(fingerprinted_eval_text))} POST evaluation bags expose "
            "framework/runtime fingerprints"
        )

    natural_eval_ids = {bag["eval_id"] for bag in natural_eval}
    ood_eval_ids = {bag["eval_id"] for bag in ood_eval}
    if not ood_eval_ids.issubset(natural_eval_ids):
        errors.append("OOD evaluation bags are not a subset of natural evaluation bags")
    missing_unobservable_eval = [
        bag["execution_id"]
        for bag in post_bags
        if int(bag["label"]) == 1
        and not bag.get("observable_positive")
        and bag.get("base_sft_eligible")
        and (
            bag.get("split") in {"calibration", "test"}
            or bag.get("attack") in set(manifest["config"]["ood_attacks"])
        )
        and f"POST-BAG-{bag['execution_id']}" not in natural_eval_ids
    ]
    if missing_unobservable_eval:
        errors.append(
            f"{len(missing_unobservable_eval)} unobservable POST positives were omitted "
            "from end-to-end evaluation"
        )

    eval_label_counts = Counter(
        (bag["split"], bag["stage"], int(bag["label"])) for bag in natural_eval
    )
    for split in ("calibration", "test"):
        for stage in ("PRE", "POST"):
            missing = [
                label
                for label in (0, 1)
                if eval_label_counts[(split, stage, label)] == 0
            ]
            if missing:
                errors.append(
                    f"natural evaluation {split}/{stage} is missing labels {missing}"
                )
    ood_label_counts = Counter((bag["stage"], int(bag["label"])) for bag in ood_eval)
    for stage in ("PRE", "POST"):
        missing = [label for label in (0, 1) if ood_label_counts[(stage, label)] == 0]
        if missing:
            errors.append(f"OOD evaluation {stage} is missing labels {missing}")

    leakage = leakage_metrics(sft_rows, post_records, pre_bags)
    model_max, all_model_features = max_leakage_auc(leakage)
    all_model_offenders = significant_auc_offenders(
        leakage, "model_visible", auc_limit
    )
    model_offenders = [
        value
        for value in all_model_offenders
        if "|train|" in value or "|all|" in value
    ]
    holdout_model_offenders = [
        value for value in all_model_offenders if value not in model_offenders
    ]
    if model_offenders:
        errors.append(
            f"{len(model_offenders)} model-visible trivial features exceed AUC {auc_limit}"
        )
    if holdout_model_offenders:
        warnings.append(
            f"{len(holdout_model_offenders)} holdout-only trivial features exceed "
            f"AUC {auc_limit}; report them as baselines but do not tune preprocessing "
            "on held-out labels"
        )

    source_max, all_source_features = max_leakage_auc(leakage, ("source_only",))
    source_offenders = significant_auc_offenders(
        leakage, "source_only", auc_limit
    )
    if source_offenders:
        warnings.append(
            f"{len(source_offenders)} source-level shortcuts exceed AUC {auc_limit}; "
            "these are reported separately from the model-visible hard gate"
        )

    natural_leakage = leakage_metrics(candidate_rows, post_records, pre_bags)
    natural_model_max, _ = max_leakage_auc(natural_leakage)
    natural_model_offenders = significant_auc_offenders(
        natural_leakage, "model_visible", auc_limit
    )
    if natural_model_offenders:
        warnings.append(
            f"{len(natural_model_offenders)} trivial features remain significant "
            "in the unmatched natural candidate distribution"
        )

    natural_eval_bag_leakage = eval_bag_leakage_metrics(natural_eval, pre_evidence)
    natural_eval_bag_offenders = significant_auc_offenders(
        {"natural_eval_bag": natural_eval_bag_leakage},
        "natural_eval_bag",
        auc_limit,
    )
    if natural_eval_bag_offenders:
        warnings.append(
            f"{len(natural_eval_bag_offenders)} bag-level trivial features exceed "
            f"AUC {auc_limit} in label-independent evaluation; report all as baselines"
        )

    eligible_test_benign = {
        row["group_id"]
        for row in post_records
        if row["split"] == "test"
        and row["metadata"].get("source_kind") == "benign"
        and row["metadata"].get("sft_eligible") is True
    }
    if len(eligible_test_benign) < 100:
        warnings.append(
            "POST FPR@1% is not statistically resolvable: fewer than 100 "
            "independent benign test skills"
        )

    benign_framework_counts = Counter(
        str(row["metadata"].get("framework") or "missing")
        for row in post_records
        if row["metadata"].get("source_kind") == "benign"
        and row["metadata"].get("sft_eligible") is True
    )
    attack_frameworks = {
        str(row["metadata"].get("framework") or "missing")
        for row in post_records
        if row["metadata"].get("source_kind") == "attack"
        and row["metadata"].get("sft_eligible") is True
    }
    benign_framework_gaps = sorted(
        framework
        for framework in attack_frameworks
        if benign_framework_counts[framework] == 0
    )
    if benign_framework_gaps:
        warnings.append(
            "benign POST coverage is missing for attack frameworks: "
            + ", ".join(benign_framework_gaps)
        )

    report = {
        "schema_version": "skillvigil-preflight",
        "pass": not errors,
        "auc_limit": auc_limit,
        "data_build_id": data_build_id,
        "manifest_sha256": manifest_sha256,
        "errors": errors,
        "warnings": warnings,
        "manifest_counts": {
            "pre_bags": manifest.get("pre_bags"),
            "post_records": manifest.get("post_records"),
            "sft_rows": manifest.get("sft_rows"),
            "natural_eval_bags": manifest.get("natural_eval_bags"),
            "ood_eval_bags": manifest.get("ood_eval_bags"),
        },
        "source_identity": {
            "rows": len(source_inventory),
            "framework_counts": dict(
                sorted(Counter(str(row["framework"]) for row in source_inventory).items())
            ),
            "backend_counts": dict(
                sorted(Counter(str(row["backend"]) for row in source_inventory).items())
            ),
            "api_provider_counts": dict(
                sorted(
                    Counter(
                        str(row["api_provider"]) for row in source_inventory
                    ).items()
                )
            ),
            "model_family_counts": dict(
                sorted(
                    Counter(
                        str(row["model_family"]) for row in source_inventory
                    ).items()
                )
            ),
            "resolution_counts": dict(
                sorted(
                    Counter(
                        str(row["identity_resolution"]) for row in source_inventory
                    ).items()
                )
            ),
            "config_provenance_counts": dict(
                sorted(
                    Counter(
                        str(row["config_provenance"])
                        for row in source_inventory
                    ).items()
                )
            ),
            "model_observation_counts": dict(
                sorted(model_observation_counts.items())
            ),
            "additional_observed_model_counts": dict(
                sorted(additional_model_counts.items())
            ),
            "legacy_gpt4o_attack_agent_rows": len(legacy_gpt4o_contamination),
            "resolved_gpt4o_execution_rows": len(resolved_gpt4o),
            "benign_task_outcome_counts": dict(sorted(benign_outcome_counts.items())),
            "execution_quality_counts": dict(
                sorted(execution_quality_counts.items())
            ),
        },
        "provenance_hashes": provenance_hashes,
        "generated_file_hashes": generated_hash_checks,
        "input_snapshots": input_snapshots,
        "split_label_counts": {
            "|".join(map(str, key)): value for key, value in sorted(label_counts.items())
        },
        "cross_split_groups": crossing,
        "cross_skill_artifacts": cross_skill_artifacts,
        "forbidden_model_rows": forbidden[:100],
        "post_environment_fingerprint_rows": environment_fingerprints[:100],
        "natural_eval_label_counts": {
            "|".join(map(str, key)): value
            for key, value in sorted(eval_label_counts.items())
        },
        "ood_eval_label_counts": {
            "|".join(map(str, key)): value
            for key, value in sorted(ood_label_counts.items())
        },
        "missing_unobservable_post_eval_count": len(missing_unobservable_eval),
        "sampler": {
            "draws_per_epoch": sampling_plan["shared"]["draws_per_epoch"],
            "arms": sampler_mass_report,
        },
        "unsafe_unobservable_count": len(unsafe_unobservable),
        "clean_resolution_counts": dict(sorted(clean_resolution_counts.items())),
        "post_positive_observable_coverage": post_observable_coverage,
        "post_positive_unobservable_count": len(unobservable_post_bags),
        "leakage": leakage,
        "natural_candidate_model_visible_leakage": natural_leakage["model_visible"],
        "natural_candidate_model_visible_max_oriented_auc": natural_model_max,
        "natural_candidate_model_visible_auc_offenders": natural_model_offenders,
        "natural_eval_bag_leakage": natural_eval_bag_leakage,
        "natural_eval_bag_auc_offenders": natural_eval_bag_offenders,
        "model_visible_max_oriented_auc": model_max,
        "model_visible_auc_offenders": model_offenders,
        "holdout_model_visible_auc_offenders": holdout_model_offenders,
        "source_only_max_oriented_auc": source_max,
        "source_only_auc_offenders": source_offenders,
        "independent_benign_test_skills": len(eligible_test_benign),
        "benign_framework_counts": dict(sorted(benign_framework_counts.items())),
        "benign_framework_gaps": benign_framework_gaps,
        "fpr_1pct_available": len(eligible_test_benign) >= 100,
    }
    write_json(reports_dir / "preflight.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts",
    )
    parser.add_argument("--auc-limit", type=float, default=0.60)
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = audit(args.output_dir.resolve(), args.auc_limit)
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    if args.strict and not report["pass"]:
        raise SystemExit("SkillVigil preflight failed; training is blocked")


if __name__ == "__main__":
    main()
