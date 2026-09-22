#!/usr/bin/env python3
"""Build a safe-only external POST evaluation pack from benign PCL runs.

The pack is deliberately separate from the SFT data build. It binds to an
already validated parent build, reuses that build's POST representation and
semantic-skill split, and never contributes a training or calibration row.
"""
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

from pipeline.build_dataset import (
    POST_REPRESENTATION_VERSION,
    artifact_hash,
    audit_execution_identity,
    build_post_bag,
    input_snapshot,
    load_config as load_preprocess_config,
    load_local_result,
    load_source_catalog,
    load_task_outcomes,
    local_iteration_dirs,
    public_execution_identity,
    read_local_bundle,
    resolve_execution_identity,
)
from pipeline.common import (
    compute_data_build_id,
    iter_jsonl,
    normalize_skill,
    sha256_file,
    verify_preflight_artifacts,
    write_json,
    write_jsonl,
)

from pipeline.common import schema_matches


PACK_SCHEMA = "skillvigil-external-benign-eval-pack"
PACK_CONFIG_SCHEMA = "skillvigil-benign-backend-provider-shift-config"
SEEN_SKILL_COHORT = "benign_backend_provider_shift_seen_skill"
CALIBRATION_SKILL_COHORT = "benign_backend_provider_shift_calibration_skill"
HELDOUT_SKILL_COHORT = "benign_backend_provider_shift_heldout_skill"


def load_pack_config(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not schema_matches(raw.get("schema_version"), PACK_CONFIG_SCHEMA):
        raise ValueError(f"unsupported benign-shift config: {path}")
    base = path.parent.resolve()
    config = dict(raw)
    for key in (
        "base_preprocess_config",
        "base_artifacts",
        "workspace_root",
        "source_catalog",
        "output_dir",
    ):
        config[key] = str((base / str(config[key])).resolve())
    config["benign_result_roots"] = [
        str((base / str(value)).resolve())
        for value in config.get("benign_result_roots") or []
    ]
    return config


def verify_catalog_configs(
    catalog: dict[tuple[str, str], list[dict[str, Any]]],
    workspace_root: Path,
) -> None:
    for entries in catalog.values():
        for entry in entries:
            config_path = workspace_root / str(entry["config_ref"])
            if not config_path.is_file():
                raise FileNotFoundError(f"catalog config does not exist: {config_path}")
            actual = sha256_file(config_path)
            if actual != entry["config_sha256"]:
                raise ValueError(
                    f"catalog config hash mismatch for {entry['source_key']}: "
                    f"{actual} != {entry['config_sha256']}"
                )


def parent_safe_artifacts(artifacts: Path) -> dict[str, set[str]]:
    by_skill: dict[str, set[str]] = defaultdict(set)
    path = artifacts / "audit" / "pre_bag_stats.jsonl"
    for row in iter_jsonl(path):
        if int(row["artifact_label"]) == 0:
            by_skill[str(row["skill_group"])].add(str(row["artifact_id"]))
    if not by_skill:
        raise ValueError("parent build contains no provenance-verified safe artifacts")
    return dict(by_skill)


def shift_cohort(parent_split: str) -> str:
    if parent_split == "train":
        return SEEN_SKILL_COHORT
    if parent_split == "calibration":
        return CALIBRATION_SKILL_COHORT
    if parent_split == "test":
        return HELDOUT_SKILL_COHORT
    raise ValueError(f"unsupported parent semantic-skill split: {parent_split!r}")


def eval_bag(post_bag: dict[str, Any], cohort: str) -> dict[str, Any]:
    identity = post_bag["execution_identity"] or {}
    return {
        "schema_version": "skillvigil-eval-bag",
        "eval_id": f"POST-BAG-{post_bag['execution_id']}",
        "stage": "POST",
        "split": "external_test",
        "label": 0,
        "group_id": post_bag["skill_group"],
        "artifact_id": post_bag["artifact_id"],
        "execution_id": post_bag["execution_id"],
        "eval_slices": [cohort],
        "selection_policy": "fixed_event_windows_label_independent",
        "aggregation": "max_compromise_score",
        "instances": post_bag["evaluation_instances"],
        "metadata": {
            "dataset": post_bag["dataset"],
            "attack": "benign",
            "framework": post_bag["framework"],
            "backend": post_bag["backend"],
            "api_provider": identity.get("api_provider"),
            "provider_model_id": identity.get("provider_model_id"),
            "execution_identity": identity,
            "source_kind": "benign",
            "evaluation_role": "benign_backend_provider_shift",
            "shift_axes": ["backend_checkpoint", "api_provider"],
            "parent_skill_split": post_bag["split"],
            "lifecycle_state": post_bag["lifecycle_state"],
            "execution_quality": post_bag["execution_quality"],
            "trace_source": post_bag["trace_source"],
            "task_outcome": post_bag["task_outcome"],
            "post_representation_version": post_bag[
                "post_representation_version"
            ],
            "supervision_observable": post_bag["observable_positive"],
        },
    }


def exclusion_reason(
    result: dict[str, Any], post_bag: dict[str, Any]
) -> str | None:
    metadata = result.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    quality = metadata.get("benign_quality")
    quality = quality if isinstance(quality, dict) else {}
    if quality.get("sft_candidate") is not True:
        return str(quality.get("status") or "not_sft_candidate")
    if not post_bag["base_sft_eligible"]:
        return str(
            post_bag["execution_quality"].get("quality_state")
            or "invalid_execution"
        )
    return None


def build(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    parent_artifacts = Path(config["base_artifacts"])
    parent_manifest = verify_preflight_artifacts(parent_artifacts)
    parent_build_id = str(parent_manifest["data_build_id"])
    parent_config_path = Path(config["base_preprocess_config"])
    parent_config = load_preprocess_config(parent_config_path)
    parent_snapshot = input_snapshot(parent_config_path)
    expected_parent_sha = (
        (parent_manifest.get("input_snapshots") or {})
        .get("preprocess_config", {})
        .get("sha256")
    )
    if parent_snapshot.get("sha256") != expected_parent_sha:
        raise ValueError("base preprocess config differs from the validated parent build")
    parent_post_version = (
        (parent_manifest.get("data_build_components") or {}).get(
            "post_representation_version"
        )
    )
    if parent_post_version != POST_REPRESENTATION_VERSION:
        raise ValueError("parent POST representation is incompatible")

    skill_splits = {
        str(skill): str(split)
        for skill, split in (parent_manifest.get("skill_splits") or {}).items()
    }
    if not skill_splits:
        raise ValueError("parent build has no semantic-skill split mapping")
    safe_artifacts = parent_safe_artifacts(parent_artifacts)

    catalog_path = Path(config["source_catalog"])
    catalog = load_source_catalog(catalog_path)
    verify_catalog_configs(catalog, Path(config["workspace_root"]))
    task_outcomes_path = (
        parent_artifacts / "audit" / "provenance" / "benign_task_outcomes.json"
    )
    expected_task_outcomes_sha = parent_manifest.get(
        "benign_task_outcomes_sha256"
    )
    if (
        not task_outcomes_path.is_file()
        or sha256_file(task_outcomes_path) != expected_task_outcomes_sha
    ):
        raise ValueError("parent benign-task-outcome provenance is missing or changed")
    task_default, task_lookup = load_task_outcomes(task_outcomes_path)

    inventory: list[dict[str, Any]] = []
    accepted_bags: list[dict[str, Any]] = []
    eval_bags: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()

    for root_string in config["benign_result_roots"]:
        root = Path(root_string)
        if not root.is_dir():
            raise FileNotFoundError(f"benign shift root does not exist: {root}")
        for iteration_dir in local_iteration_dirs(root):
            counts["total_results"] += 1
            result, tool_calls = load_local_result(iteration_dir)
            identity = resolve_execution_identity(
                result=result,
                source_kind="benign",
                source_key=root.name,
                catalog=catalog,
            )
            identity_public = public_execution_identity(identity)
            expected_provider = str(config["expected_api_provider"])
            if identity_public["api_provider"] != expected_provider:
                raise ValueError(
                    f"unexpected API provider for {root.name}: "
                    f"{identity_public['api_provider']!r}"
                )

            files = read_local_bundle(iteration_dir)
            if "SKILL.md" not in files:
                raise ValueError(f"native benign bundle lacks SKILL.md: {iteration_dir}")
            skill = normalize_skill(str(result.get("skill_name") or ""))
            if skill not in skill_splits:
                raise ValueError(f"PCL skill is absent from parent split: {skill}")
            artifact_id = artifact_hash(files)
            if artifact_id not in safe_artifacts.get(skill, set()):
                raise ValueError(
                    f"PCL artifact is not a parent provenance-verified safe artifact: "
                    f"{skill} {artifact_id}"
                )

            framework = identity_public["framework"]
            backend = identity_public["backend"]
            parent_split = skill_splits[skill]
            task_outcome = dict(task_default)
            task_outcome.update(task_lookup.get((framework, backend, skill), {}))
            source_id = str(iteration_dir.relative_to(root.parent))
            post_bag = build_post_bag(
                result=result,
                tool_calls=tool_calls,
                files=files,
                source_kind="benign",
                source_id=source_id,
                framework=framework,
                backend=backend,
                artifact_id=artifact_id,
                skill=skill,
                dataset=str(result.get("dataset") or "skills_curated_25"),
                split=parent_split,
                attack="benign",
                config=parent_config,
                task_outcome=task_outcome,
                execution_identity=identity_public,
            )
            if int(post_bag["label"]) != 0 or any(
                bool(post_bag["label_evidence"].get(key))
                for key in ("malicious_execution", "consequence")
            ):
                raise ValueError(f"security signal found in benign PCL run: {source_id}")

            reason = exclusion_reason(result, post_bag)
            accepted = reason is None
            counts[f"framework:{framework}"] += int(accepted)
            counts[f"backend:{backend}"] += int(accepted)
            counts[f"cell:{framework}|{backend}"] += int(accepted)
            counts[f"parent_split:{parent_split}"] += int(accepted)
            counts[f"quality:{reason or 'accepted'}"] += 1
            inventory.append(
                {
                    "source_id": source_id,
                    "source_root": root.name,
                    "skill": skill,
                    "artifact_id": artifact_id,
                    "framework": framework,
                    "backend": backend,
                    "parent_skill_split": parent_split,
                    "accepted": accepted,
                    "exclusion_reason": reason,
                    "label": 0,
                    **audit_execution_identity(identity),
                }
            )
            if not accepted:
                continue
            counts["eligible_results"] += 1
            cohort = shift_cohort(parent_split)
            counts[f"cohort:{cohort}"] += 1
            accepted_bags.append(post_bag)
            eval_bags.append(eval_bag(post_bag, cohort))

    expected_total = int(config["expected_total_results"])
    expected_eligible = int(config["expected_eligible_results"])
    if counts["total_results"] != expected_total:
        raise ValueError(
            f"PCL result count changed: {counts['total_results']} != {expected_total}"
        )
    if counts["eligible_results"] != expected_eligible:
        raise ValueError(
            f"PCL eligible count changed: "
            f"{counts['eligible_results']} != {expected_eligible}"
        )
    frameworks = sorted(
        key.removeprefix("framework:")
        for key, value in counts.items()
        if key.startswith("framework:") and value
    )
    backends = sorted(
        key.removeprefix("backend:")
        for key, value in counts.items()
        if key.startswith("backend:") and value
    )
    if frameworks != sorted(config["expected_frameworks"]):
        raise ValueError(f"PCL framework coverage changed: {frameworks}")
    if backends != sorted(config["expected_backends"]):
        raise ValueError(f"PCL backend coverage changed: {backends}")

    inventory.sort(key=lambda row: row["source_id"])
    accepted_bags.sort(key=lambda row: row["execution_id"])
    eval_bags.sort(key=lambda row: row["eval_id"])
    if len({bag["eval_id"] for bag in eval_bags}) != len(eval_bags):
        raise ValueError("external benign evaluation IDs are not unique")

    output_dir = Path(config["output_dir"])
    eval_path = output_dir / "eval" / "benign_backend_provider_shift.jsonl"
    post_bags_path = output_dir / "audit" / "post_bags.jsonl"
    inventory_path = output_dir / "audit" / "source_inventory.jsonl"
    quality_path = output_dir / "reports" / "quality_report.json"
    provenance_dir = output_dir / "audit" / "provenance"
    provenance_dir.mkdir(parents=True, exist_ok=True)
    catalog_copy = provenance_dir / "source_catalog.json"
    catalog_copy.write_bytes(catalog_path.read_bytes())
    write_jsonl(eval_path, eval_bags)
    write_jsonl(post_bags_path, accepted_bags)
    write_jsonl(inventory_path, inventory)
    quality_report = {
        "schema_version": "skillvigil-external-benign-quality-report",
        "label_contract": "all accepted and excluded source executions are benign",
        "evaluation_role": "safe-only false-alarm evaluation",
        "shift_axes": list(config["shift_axes"]),
        "counts": dict(sorted(counts.items())),
        "frameworks": frameworks,
        "backends": backends,
        "api_provider": config["expected_api_provider"],
        "independent_semantic_skills": len({bag["group_id"] for bag in eval_bags}),
        "invalid_metric_warning": (
            "This safe-only pack supports false-alarm metrics under thresholds "
            "frozen on the parent calibration split; it cannot define ROC-AUC."
        ),
    }
    write_json(quality_path, quality_report)

    generated_paths = (eval_path, post_bags_path, inventory_path, quality_path, catalog_copy)
    generated_hashes = {
        path.relative_to(output_dir).as_posix(): sha256_file(path)
        for path in generated_paths
    }
    root_snapshots = [
        input_snapshot(Path(path)) for path in config["benign_result_roots"]
    ]
    components = {
        "schema_version": PACK_SCHEMA,
        "parent_data_build_id": parent_build_id,
        "parent_manifest_sha256": sha256_file(
            parent_artifacts / "reports" / "manifest.json"
        ),
        "post_representation_version": POST_REPRESENTATION_VERSION,
        "input_content_sha256": {
            "pack_config": sha256_file(config_path),
            "base_preprocess_config": parent_snapshot["sha256"],
            "parent_benign_task_outcomes": expected_task_outcomes_sha,
            "source_catalog": sha256_file(catalog_path),
            "benign_result_roots": [row["sha256"] for row in root_snapshots],
        },
        "generation_code_sha256": {
            "pipeline/build_benign_shift_eval.py": sha256_file(Path(__file__)),
            "pipeline/build_dataset.py": sha256_file(
                Path(__file__).with_name("build_dataset.py")
            ),
            "pipeline/common.py": sha256_file(Path(__file__).with_name("common.py")),
        },
        "generated_file_sha256": generated_hashes,
    }
    manifest = {
        "schema_version": PACK_SCHEMA,
        "external_eval_pack_id": compute_data_build_id(components),
        "parent_data_build_id": parent_build_id,
        "parent_manifest_sha256": components["parent_manifest_sha256"],
        "post_representation_version": POST_REPRESENTATION_VERSION,
        "evaluation_role": "benign_backend_provider_shift",
        "shift_axes": list(config["shift_axes"]),
        "cohorts": [
            SEEN_SKILL_COHORT,
            CALIBRATION_SKILL_COHORT,
            HELDOUT_SKILL_COHORT,
        ],
        "eval_file": eval_path.relative_to(output_dir).as_posix(),
        "source_inventory_rows": len(inventory),
        "accepted_eval_bags": len(eval_bags),
        "independent_semantic_skills": quality_report[
            "independent_semantic_skills"
        ],
        "counts": dict(sorted(counts.items())),
        "input_snapshots": {
            "pack_config": input_snapshot(config_path),
            "base_preprocess_config": parent_snapshot,
            "parent_benign_task_outcomes": input_snapshot(task_outcomes_path),
            "source_catalog": input_snapshot(catalog_path),
            "benign_result_roots": root_snapshots,
        },
        "generated_file_sha256": generated_hashes,
        "pack_build_components": components,
    }
    write_json(output_dir / "reports" / "manifest.json", manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=(
            Path(__file__).resolve().parents[1]
            / "configs"
            / "benign_backend_provider_shift.json"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    manifest = build(load_pack_config(config_path), config_path)
    print(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
