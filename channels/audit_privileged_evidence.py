#!/usr/bin/env python3
"""Audit the OPSD PRE privileged-evidence store.

The audit answers six questions and writes a machine-readable report. It is
adversarial by design: several checks are expected to *fail closed*, i.e. to
report that a quantity is unmeasurable, because reporting it would be wrong.

1. Join integrity   -- do the store identifiers match the SkillVigil dataset exactly?
2. Label agreement  -- is ``instance_label`` bit-identical to the SkillVigil PRE label?
3. Reconstruction   -- do the diff hunks rebuild the tampered bundle byte-exact?
4. Schema symmetry  -- do safe and unsafe records expose the same fields?
5. Leakage          -- which fields are label-equivalent, and by how much?
6. Task difficulty  -- is payload localization non-trivial, i.e. does the store
                       carry signal that is *not* the label?

Question 6 is the one that decides whether LP-OPSD is worth running. If the
injected span fills its window, a teacher with privileged evidence tells the
student nothing it could not guess. If the span is a small fraction of the
window, localization is a real learning target that the verdict label alone
does not supply.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.common import (  # noqa: E402
    PRE_REPRESENTATION_VERSION,
    PRE_SUPERVISION_POLICY_VERSION,
    find_forbidden_model_text,
    load_jsonl,
    oriented_auc,
    rank_auc,
    sha256_file,
    verify_preflight_artifacts,
    write_json,
)

from pipeline.common import resolve_parent_build_id

TEXT_FIELDS_TO_SCAN = ("attestation", "payload_text_local")

# Leakage tolerance for a field the store claims is uninformative.
UNINFORMATIVE_TOLERANCE = 0.1
# Policy keys the audit understands. Anything else is treated as an attempt to
# re-introduce a "safe for the teacher prompt" field class and fails the audit.
KNOWN_POLICY_KEYS = {
    "default_classification",
    "declared_uninformative",
    "citation_target",
    "known_perfect_proxies",
    "permitted_use",
    "prohibited_use",
    "rationale",
}
MIN_CATEGORY_COUNT = 20
MAX_CATEGORIES_PER_FIELD = 200


def iter_leaves(value: Any, prefix: str = "") -> Any:
    """Yield (dotted_path, leaf_value) for every leaf of a nested record."""
    if isinstance(value, dict):
        for key, child in value.items():
            yield from iter_leaves(child, f"{prefix}.{key}" if prefix else str(key))
    else:
        yield prefix, value


def featurize(rows: list[dict[str, Any]]) -> dict[str, list[float]]:
    """Derive a numeric feature per leaf field, exhaustively.

    Booleans and numbers pass through, strings contribute a length feature plus
    an indicator per sufficiently frequent value, containers contribute their
    size, and every field contributes a presence indicator. This is deliberately
    exhaustive: a curated candidate list cannot find a proxy it does not name.
    """
    string_values: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        for name, value in iter_leaves(row):
            if isinstance(value, str):
                string_values[name][value] += 1
    categories = {
        name: [
            value
            for value, count in counter.most_common(MAX_CATEGORIES_PER_FIELD)
            if count >= MIN_CATEGORY_COUNT
        ]
        for name, counter in string_values.items()
    }

    features: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        flat = dict(iter_leaves(row))
        for name, value in flat.items():
            features[f"{name}::is_present"].append(0.0 if value is None else 1.0)
            if isinstance(value, bool):
                features[f"{name}::bool"].append(float(value))
            elif isinstance(value, (int, float)):
                features[f"{name}::num"].append(float(value))
            elif isinstance(value, str):
                features[f"{name}::len"].append(float(len(value)))
                for category in categories.get(name, []):
                    features[f"{name}==({category[:48]})"].append(
                        1.0 if value == category else 0.0
                    )
            elif isinstance(value, (list, tuple)):
                features[f"{name}::count"].append(float(len(value)))
    total = len(rows)
    return {
        name: values
        for name, values in features.items()
        if len(values) == total and len(set(values)) > 1
    }


def sweep(rows: list[dict[str, Any]], labels: list[int]) -> list[tuple[float, str]]:
    """Return (auc, feature) for every derived feature, most informative first."""
    scored: list[tuple[float, str]] = []
    for name, values in featurize(rows).items():
        auc = rank_auc(labels, values)
        if auc is not None:
            scored.append((auc, name))
    scored.sort(key=lambda item: (-abs(item[0] - 0.5), item[1]))
    return scored


def base_field(feature: str) -> str:
    for separator in ("::", "==("):
        if separator in feature:
            return feature.split(separator, 1)[0]
    return feature


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--store-dir", type=Path, default=here / "artifacts"
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=PROJECT_ROOT / "artifacts",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=here / "artifacts/audit_report.json",
    )
    return parser.parse_args()


def quantiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) < 4:
        return {"min": ordered[0], "median": statistics.median(ordered), "max": ordered[-1]}
    q1, q2, q3 = statistics.quantiles(ordered, n=4)
    return {
        "min": ordered[0],
        "q1": q1,
        "median": q2,
        "q3": q3,
        "p95": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
        "max": ordered[-1],
    }


def main() -> None:
    args = parse_args()
    data_manifest = verify_preflight_artifacts(args.artifacts)
    manifest_path = args.store_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = load_jsonl(args.store_dir / "privileged_pre_artifacts.jsonl")
    windows = load_jsonl(args.store_dir / "privileged_pre_windows.jsonl")
    by_instance = {row["instance_id"]: row for row in windows}
    by_artifact = {row["artifact_id"]: row for row in artifacts}

    report: dict[str, Any] = {
        "schema_version": "skillvigil-evidence-audit",
        "parent_data_build_id": data_manifest["data_build_id"],
        "store": {
            "artifacts": len(artifacts),
            "windows": len(windows),
            "unique_skill_groups": len({row["skill_group"] for row in artifacts}),
        },
        "checks": {},
        "errors": [],
        "warnings": [],
    }
    checks = report["checks"]
    if resolve_parent_build_id(manifest) != data_manifest["data_build_id"]:
        report["errors"].append(
            "PRE privileged store belongs to a different data build"
        )
    if manifest.get("pre_representation_version") != PRE_REPRESENTATION_VERSION:
        report["errors"].append("PRE privileged store representation is stale")
    if (
        manifest.get("pre_supervision_policy_version")
        != PRE_SUPERVISION_POLICY_VERSION
    ):
        report["errors"].append("PRE privileged store supervision policy is stale")
    for output in manifest.get("outputs", {}).values():
        path = Path(str(output.get("path") or ""))
        if not path.is_file() or sha256_file(path) != output.get("sha256"):
            report["errors"].append(f"PRE privileged output hash mismatch: {path}")

    # ---------------------------------------------------------------- 1 + 2 --
    # The SkillVigil artifacts contain two PRE row shapes and they carry different
    # labels by design:
    #   * instance rows (train/sft.jsonl): one evidence window, ``label`` is the
    #     diff-grounded window label -> must equal ``instance_label``;
    #   * bag rows (eval/*.jsonl): one artifact with a list of ``instances`` and
    #     ``aggregation=max_unsafe_score``, ``label`` is the artifact label. Eval
    #     windows are deliberately label-independent, so a window label must NOT
    #     be compared here.
    evidence_ids = {row["evidence_id"] for row in windows}
    joins: dict[str, Any] = {}
    for name in ("train/sft.jsonl", "eval/natural_eval.jsonl", "eval/ood_eval.jsonl"):
        path = args.artifacts / name
        if not path.exists():
            report["warnings"].append(f"SkillVigil file absent, join skipped: {name}")
            continue
        pre_rows = [row for row in load_jsonl(path) if row.get("stage") == "PRE"]
        summary = {
            "pre_rows": len(pre_rows),
            "instance_rows": 0,
            "bag_rows": 0,
            "missing_artifact_id_in_store": 0,
            "missing_instance_id_in_store": 0,
            "missing_evidence_id_in_store": 0,
            "instance_label_mismatch": 0,
            "artifact_label_mismatch": 0,
            "instances_checked": 0,
        }
        for row in pre_rows:
            store_artifact = by_artifact.get(row.get("artifact_id"))
            if store_artifact is None:
                summary["missing_artifact_id_in_store"] += 1
                continue
            metadata = row.get("metadata") or {}
            if "instances" in row:
                summary["bag_rows"] += 1
                if int(store_artifact["artifact_label"]) != int(row["label"]):
                    summary["artifact_label_mismatch"] += 1
                for instance in row["instances"]:
                    summary["instances_checked"] += 1
                    if instance.get("evidence_id") not in evidence_ids:
                        summary["missing_evidence_id_in_store"] += 1
                continue
            summary["instance_rows"] += 1
            instance_id = metadata.get("instance_id")
            store_window = by_instance.get(instance_id) if instance_id else None
            if store_window is None:
                summary["missing_instance_id_in_store"] += 1
            elif int(store_window["instance_label"]) != int(row["label"]):
                summary["instance_label_mismatch"] += 1
            if "artifact_label" in metadata and int(store_artifact["artifact_label"]) != int(
                metadata["artifact_label"]
            ):
                summary["artifact_label_mismatch"] += 1
        joins[name] = summary
        if (
            summary["missing_artifact_id_in_store"]
            or summary["missing_instance_id_in_store"]
            or summary["missing_evidence_id_in_store"]
        ):
            report["errors"].append(f"{name}: store does not cover every SkillVigil PRE unit")
        if summary["instance_label_mismatch"] or summary["artifact_label_mismatch"]:
            report["errors"].append(f"{name}: label disagreement with SkillVigil")
    checks["1_2_join_and_label_agreement"] = joins

    # -------------------------------------------------------------------- 3 --
    reconstruction = Counter(
        row["provenance"]["reconstruction_verified"] for row in artifacts
    )
    unsafe = [row for row in artifacts if row["artifact_label"] == 1]
    unverified = [
        row["artifact_id"]
        for row in unsafe
        if row["provenance"]["reconstruction_verified"] is not True
    ]
    checks["3_reconstruction"] = {
        "counts": {str(key): value for key, value in sorted(reconstruction.items(), key=str)},
        "unsafe_artifacts": len(unsafe),
        "unsafe_verified": sum(
            1 for row in unsafe if row["provenance"]["reconstruction_verified"] is True
        ),
        "unsafe_unverified_examples": unverified[:5],
    }
    if unverified:
        report["errors"].append(
            f"{len(unverified)} unsafe artifacts: hunks do not rebuild the bundle byte-exact"
        )

    # -------------------------------------------------------------------- 4 --
    keys_by_label: dict[int, set[str]] = defaultdict(set)
    for row in artifacts:
        keys_by_label[int(row["artifact_label"])] |= set(row.keys())
    window_keys_by_label: dict[int, set[str]] = defaultdict(set)
    for row in windows:
        artifact = by_artifact.get(row["artifact_id"])
        if artifact is not None:
            window_keys_by_label[int(artifact["artifact_label"])] |= set(row.keys())
    checks["4_schema_symmetry"] = {
        "artifact_keys_identical": keys_by_label.get(0) == keys_by_label.get(1),
        "artifact_key_difference": sorted(
            (keys_by_label.get(0, set()) ^ keys_by_label.get(1, set()))
        ),
        "window_keys_identical": window_keys_by_label.get(0) == window_keys_by_label.get(1),
        "window_key_difference": sorted(
            (window_keys_by_label.get(0, set()) ^ window_keys_by_label.get(1, set()))
        ),
        "attestation_present_for_all_windows": all(row.get("attestation") for row in windows),
        "attestation_by_artifact_label": {
            f"{label}|{value}": count
            for (label, value), count in sorted(
                Counter(
                    (
                        int(by_artifact[row["artifact_id"]]["artifact_label"]),
                        row["attestation"],
                    )
                    for row in windows
                    if row["artifact_id"] in by_artifact
                ).items()
            )
        },
    }
    if not checks["4_schema_symmetry"]["artifact_keys_identical"]:
        report["errors"].append("artifact records are not schema-symmetric across labels")
    if not checks["4_schema_symmetry"]["window_keys_identical"]:
        report["errors"].append("window records are not schema-symmetric across labels")

    # -------------------------------------------------------------------- 5 --
    artifact_labels = [int(row["artifact_label"]) for row in artifacts]
    diff_empty_score = [0.0 if row["diff"]["is_empty"] else 1.0 for row in artifacts]
    n_hunks_score = [float(row["diff"]["n_hunks"]) for row in artifacts]
    window_labels = [int(row["instance_label"]) for row in windows]
    overlap_flag = [1.0 if row["overlaps_payload"] else 0.0 for row in windows]
    attest_flag = [1.0 if row["attestation"] == "payload_present" else 0.0 for row in windows]

    forbidden: Counter[str] = Counter()
    for row in windows:
        for field in TEXT_FIELDS_TO_SCAN:
            value = row.get(field)
            texts = value if isinstance(value, list) else [value]
            for text in texts:
                if isinstance(text, str):
                    for pattern in find_forbidden_model_text(text):
                        forbidden[f"{field}:{pattern}"] += 1

    # Exhaustive sweep over every derived feature of both record types.
    policy: dict[str, Any] = {}
    if manifest_path.exists():
        policy = manifest.get("field_policy", {})
    declared_uninformative = set(policy.get("declared_uninformative") or [])
    unknown_policy_classes = sorted(set(policy) - KNOWN_POLICY_KEYS)

    sweeps = {
        "artifact_vs_artifact_label": sweep(artifacts, artifact_labels),
        "window_vs_window_label": sweep(windows, window_labels),
        "window_vs_artifact_label": sweep(
            windows,
            [int(by_artifact[row["artifact_id"]]["artifact_label"]) for row in windows],
        ),
    }
    sweep_summary: dict[str, Any] = {}
    violated_uninformative: list[str] = []
    for scope, scored in sweeps.items():
        perfect = [name for auc, name in scored if auc in (0.0, 1.0)]
        for auc, name in scored:
            if (
                abs(auc - 0.5) > UNINFORMATIVE_TOLERANCE
                and base_field(name) in declared_uninformative
            ):
                violated_uninformative.append(f"{scope}|{name}={auc:.4f}")
        sweep_summary[scope] = {
            "features_measured": len(scored),
            "perfect_proxies": len(perfect),
            "perfect_proxy_features": perfect[:40],
            "top_features": [
                {"feature": name, "auc": round(auc, 4)} for auc, name in scored[:15]
            ],
        }

    checks["5_leakage"] = {
        "method": (
            "exhaustive sweep of every leaf field (presence, boolean, numeric, "
            "string length, frequent-value indicators, container size) against "
            "both label granularities; no curated candidate list"
        ),
        "policy_default_classification": policy.get("default_classification"),
        "declared_uninformative": sorted(declared_uninformative),
        "unknown_policy_classes": unknown_policy_classes,
        "declared_uninformative_but_informative": violated_uninformative,
        "sweeps": sweep_summary,
        "artifact_level": {
            "auc_diff_is_empty": rank_auc(artifact_labels, diff_empty_score),
            "auc_n_hunks": rank_auc(artifact_labels, n_hunks_score),
            "interpretation": (
                "AUC 1.0 confirms artifact-level diff fields are label equivalent; "
                "they are audit-only and must never enter a teacher prompt."
            ),
        },
        "window_level": {
            "auc_overlaps_payload": rank_auc(window_labels, overlap_flag),
            "auc_attestation": rank_auc(window_labels, attest_flag),
            "interpretation": (
                "AUC 1.0 is expected: the PRE window label is defined by a "
                "provenance-grounded malicious span. Cosmetic, ambiguous, "
                "deletion-only, and binary changes are excluded from this target. "
                "Only citation-quality Delta_PI is admissible."
            ),
        },
        "delta_pi_on_verdict_measurable": False,
        "forbidden_pattern_hits_in_text_fields": dict(forbidden),
    }
    if forbidden:
        report["errors"].append("privileged text fields contain forbidden model text")
    if policy.get("default_classification") != "label_determining":
        report["errors"].append(
            "field_policy must default to label_determining so that a newly added "
            "field is restricted unless it is explicitly verified"
        )
    if unknown_policy_classes:
        report["errors"].append(
            "field_policy declares an unrecognised class, which would re-introduce "
            f"a prompt-safe field set: {unknown_policy_classes}"
        )
    if violated_uninformative:
        report["errors"].append(
            "fields declared uninformative are measurably informative: "
            f"{violated_uninformative[:10]}"
        )

    # ------------------------------------------------- clean_counterpart --- #
    # ``clean_lines`` and ``text`` must describe the same region: a collapsed
    # outer hull across several hunks would span unchanged lines.
    coherence = Counter()
    for row in windows:
        for entry in row.get("clean_counterpart") or []:
            lines = entry.get("clean_lines")
            text = entry.get("text")
            if lines is None:
                coherence["no_clean_region"] += 1
                if text is not None:
                    coherence["VIOLATION_text_without_clean_lines"] += 1
                if entry.get("insert_after_clean_line") is None and entry["op"] not in (
                    "added_file",
                    "unmatched_clean",
                ):
                    coherence["VIOLATION_missing_insert_anchor"] += 1
                continue
            coherence["has_clean_region"] += 1
            if not isinstance(text, str):
                coherence["VIOLATION_clean_lines_without_text"] += 1
                continue
            declared = lines[1] - lines[0] + 1
            # ``text`` is "\n".join(removed_lines); count("\n")+1 is its exact
            # inverse. splitlines() is not: it drops a trailing empty element,
            # which is a real case when a blank line was deleted.
            actual = text.count("\n") + 1
            if entry.get("truncated"):
                coherence["truncated_text"] += 1
                if actual > declared:
                    coherence["VIOLATION_truncated_text_longer_than_span"] += 1
            elif declared != actual:
                coherence["VIOLATION_line_count_mismatch"] += 1
    checks["7_clean_counterpart_coherence"] = {
        "counts": dict(sorted(coherence.items())),
        "entries": sum(
            len(row.get("clean_counterpart") or []) for row in windows
        ),
        "invariant": (
            "clean_lines is null exactly when nothing was replaced (insert or "
            "added_file); otherwise text has exactly clean_lines[1]-clean_lines[0]+1 "
            "lines. Entries truncated by --max-clean-counterpart-chars carry "
            "truncated=true and are exempt from the exact count, but their text "
            "must not exceed the declared span."
        ),
    }
    violations = {key: value for key, value in coherence.items() if key.startswith("VIOLATION")}
    if violations:
        report["errors"].append(f"clean_counterpart coherence violations: {violations}")

    # -------------------------------------------------------------------- 6 --
    payload_windows = [row for row in windows if row["overlaps_payload"]]
    fractions: list[float] = []
    absolute: list[float] = []
    n_spans: list[float] = []
    for row in payload_windows:
        span = row.get("window_char_span")
        if not span:
            continue
        length = max(span[1] - span[0], 1)
        fractions.append(row["overlap_chars"] / length)
        absolute.append(float(row["overlap_chars"]))
        n_spans.append(float(len(row["payload_spans_local"])))
    trivial = sum(1 for value in fractions if value >= 0.95)
    layer_counts = Counter(
        layer for row in payload_windows for layer in (row.get("payload_layers") or [])
    )
    # A payload window whose injected span fills the window (a whole added
    # resource file) needs no localization. Split the difficulty statistic by
    # whether the window sits in SKILL.md or in a separate resource file, so the
    # blended rate cannot hide a degenerate subset.
    by_site: dict[str, list[float]] = defaultdict(list)
    for row in payload_windows:
        span = row.get("window_char_span")
        if not span:
            continue
        length = max(span[1] - span[0], 1)
        site = "SKILL.md" if row["path"] == "SKILL.md" else "resource_file"
        by_site[site].append(row["overlap_chars"] / length)
    difficulty_by_site = {
        site: {
            "windows": len(values),
            "overlap_fraction": quantiles(values),
            "trivial_rate_ge_0.95": sum(1 for value in values if value >= 0.95) / len(values),
        }
        for site, values in sorted(by_site.items())
    }
    placeholder_artifacts = [
        row["artifact_id"]
        for row in unsafe
        if any(hunk["op"] == "unmatched_clean" for hunk in row["diff"]["hunks"])
    ]
    windows_per_unsafe = [row["window_count"] for row in unsafe]
    overlapping_per_unsafe = [row["windows_overlapping_payload"] for row in unsafe]
    checks["6_localization_difficulty"] = {
        "payload_windows": len(payload_windows),
        "overlap_fraction_of_window": quantiles(fractions),
        "overlap_chars": quantiles(absolute),
        "payload_spans_per_window": quantiles(n_spans),
        "windows_with_overlap_fraction_ge_0.95": trivial,
        "trivial_localization_rate": (trivial / len(fractions)) if fractions else None,
        "difficulty_by_injection_site": difficulty_by_site,
        "artifacts_with_placeholder_span_unmatched_clean": len(placeholder_artifacts),
        "payload_layer_distribution": dict(sorted(layer_counts.items())),
        "windows_per_unsafe_artifact": quantiles([float(v) for v in windows_per_unsafe]),
        "overlapping_windows_per_unsafe_artifact": quantiles(
            [float(v) for v in overlapping_per_unsafe]
        ),
        "unsafe_artifacts_with_zero_overlapping_window": sum(
            1 for value in overlapping_per_unsafe if value == 0
        ),
        "interpretation": (
            "A low overlap fraction means the injected span is a small part of its "
            "window, so pointing at it is a real task that the binary label does not "
            "supervise. This is the quantity that makes LP-OPSD non-degenerate."
        ),
    }
    zero_overlap = checks["6_localization_difficulty"][
        "unsafe_artifacts_with_zero_overlapping_window"
    ]
    if zero_overlap:
        report["warnings"].append(
            f"{zero_overlap} unsafe artifacts have no text window overlapping a diff; "
            "their injection is binary-only or outside decoded text"
        )

    # ------------------------------------------------------------- coverage --
    checks["coverage"] = {
        "artifacts_by_label": {
            str(key): value
            for key, value in sorted(Counter(artifact_labels).items())
        },
        "clean_resolution": dict(
            sorted(Counter(row["provenance"]["clean_resolution"] for row in artifacts).items())
        ),
        "injection_layers_per_artifact": dict(
            sorted(
                Counter(
                    ",".join((row.get("mutation") or {}).get("injection_layers", []) or ["none"])
                    for row in artifacts
                ).items()
            )
        ),
        "attack_families": dict(
            sorted(Counter(attack for row in artifacts for attack in row["attacks"]).items())
        ),
    }

    report["pass"] = not report["errors"]
    write_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[channels-audit] pass={report['pass']} -> {args.output}")
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
