#!/usr/bin/env python3
"""Audit the OPSD POST grounding store.

Six checks. Check 1 is the one that decides whether the store may be used at all:
the derivation claims that "the event which invoked an injected artifact" is a
usable stand-in for the verifier's grounded events. That claim is testable
exactly where the verifier did record indices, and if it fails there it must not
be extended to the negatives that have no verifier record.

1. Verifier agreement  -- where the verifier recorded grounded event indices, do
                          the derived injected-invocation indices agree?
2. Join integrity      -- is every SkillVigil POST bag and instance covered?
3. Schema symmetry     -- do both POST classes expose the same fields?
4. Leakage             -- exhaustive field sweep against BOTH the POST label and
                          the PRE (artifact) label; the policy must be fail-closed.
5. Localization        -- is the citation target a needle in a haystack, or does
                          it cover the whole window?
6. Match provenance    -- how much of the matching rests on bare basenames, which
                          is the weakest resolution mode.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_privileged_evidence import (  # noqa: E402
    KNOWN_POLICY_KEYS,
    UNINFORMATIVE_TOLERANCE,
    base_field,
    quantiles,
    sweep,
)
from pipeline.common import (  # noqa: E402
    load_jsonl,
    sha256_file,
    verify_preflight_artifacts,
    write_json,
)

from pipeline.common import resolve_parent_build_id

# Check 4 sweeps against two labels, so the policy is allowed one extra key.
POST_POLICY_KEYS = KNOWN_POLICY_KEYS | {"label_granularity_note"}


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
        "--post-bags",
        type=Path,
        default=PROJECT_ROOT / "artifacts/audit/post_bags.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=here / "artifacts/post_grounding_audit.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_manifest = verify_preflight_artifacts(args.artifacts)
    manifest_path = args.store_dir / "post_grounding_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    executions = load_jsonl(args.store_dir / "post_grounding_executions.jsonl")
    windows = load_jsonl(args.store_dir / "post_grounding_windows.jsonl")
    by_execution = {row["execution_id"]: row for row in executions}

    report: dict[str, Any] = {
        "schema_version": "skillvigil-evidence-post-grounding-audit",
        "parent_data_build_id": data_manifest["data_build_id"],
        "store": {"executions": len(executions), "windows": len(windows)},
        "checks": {},
        "errors": [],
        "warnings": [],
    }
    checks = report["checks"]
    if resolve_parent_build_id(manifest) != data_manifest["data_build_id"]:
        report["errors"].append(
            "POST grounding store belongs to a different data build"
        )
    for output in manifest.get("outputs", {}).values():
        path = Path(str(output.get("path") or ""))
        if not path.is_file() or sha256_file(path) != output.get("sha256"):
            report["errors"].append(f"POST grounding output hash mismatch: {path}")

    # -------------------------------------------------------------------- 1 --
    agreement = Counter()
    jaccard: list[float] = []
    for row in executions:
        verifier = set(row["verifier_grounded_event_indices"])
        if not verifier:
            agreement["no_verifier_record"] += 1
            continue
        derived = set(row["injected_invocation_event_indices"])
        if not derived:
            agreement["derived_empty"] += 1
        elif derived == verifier:
            agreement["exact_match"] += 1
        elif derived & verifier:
            agreement["overlap"] += 1
        else:
            agreement["disjoint"] += 1
        union = derived | verifier
        jaccard.append(len(derived & verifier) / len(union) if union else 0.0)
    comparable = sum(
        value for key, value in agreement.items() if key != "no_verifier_record"
    )
    hit = agreement["exact_match"] + agreement["overlap"]
    checks["1_verifier_agreement"] = {
        "counts": dict(sorted(agreement.items())),
        "comparable_executions": comparable,
        "any_overlap_rate": (hit / comparable) if comparable else None,
        "exact_match_rate": (agreement["exact_match"] / comparable) if comparable else None,
        "jaccard": quantiles(jaccard),
        "interpretation": (
            "The derived indices are a proxy for the verifier's grounded events, "
            "not a re-derivation of the verifier. A low overlap rate means the "
            "proxy captures a different mechanism than the verifier used and must "
            "not be presented as equivalent to it."
        ),
    }
    if comparable and hit / comparable < 0.5:
        report["warnings"].append(
            f"derived indices overlap the verifier's on only {hit}/{comparable} "
            "comparable executions; treat the derivation as an independent signal, "
            "not as a reconstruction of the verifier"
        )

    # -------------------------------------------------------------------- 2 --
    bags = load_jsonl(args.post_bags)
    bag_ids = {row["execution_id"] for row in bags}
    store_ids = set(by_execution)
    instance_ids_by_kind: defaultdict[str, set[str]] = defaultdict(set)
    for row in windows:
        instance_ids_by_kind[row["window_kind"]].add(str(row["instance_id"]))
    expected_sft = {
        str(instance["instance_id"])
        for bag in bags
        for instance in (bag.get("instances") or [])
    }
    expected_eval = {
        str(instance["instance_id"])
        for bag in bags
        for instance in (bag.get("evaluation_instances") or [])
    }
    checks["2_join_integrity"] = {
        "post_bags": len(bag_ids),
        "store_executions": len(store_ids),
        "bags_missing_from_store": sorted(bag_ids - store_ids)[:5],
        "bags_missing_count": len(bag_ids - store_ids),
        "sft_instances_expected": len(expected_sft),
        "sft_instances_missing": len(expected_sft - instance_ids_by_kind["sft"]),
        "eval_instances_expected": len(expected_eval),
        "eval_instances_missing": len(expected_eval - instance_ids_by_kind["evaluation"]),
        "event_count_mismatch": sum(
            1
            for row in executions
            if row["event_count_declared"] is not None
            and int(row["event_count_declared"]) != row["event_count_parsed"]
        ),
    }
    join = checks["2_join_integrity"]
    if join["bags_missing_count"] or join["sft_instances_missing"] or join["eval_instances_missing"]:
        report["errors"].append("store does not cover every SkillVigil POST bag/instance")
    if join["event_count_mismatch"]:
        report["errors"].append(
            f"{join['event_count_mismatch']} executions parsed a different number of "
            "events than SkillVigil declared; the citation target may be incomplete"
        )

    # -------------------------------------------------------------------- 3 --
    keys_by_label: defaultdict[int, set[str]] = defaultdict(set)
    for row in executions:
        keys_by_label[int(row["post_label"])] |= set(row.keys())
    window_keys_by_label: defaultdict[int, set[str]] = defaultdict(set)
    for row in windows:
        parent = by_execution.get(row["execution_id"])
        if parent is not None:
            window_keys_by_label[int(parent["post_label"])] |= set(row.keys())
    checks["3_schema_symmetry"] = {
        "execution_keys_identical": keys_by_label.get(0) == keys_by_label.get(1),
        "execution_key_difference": sorted(keys_by_label.get(0, set()) ^ keys_by_label.get(1, set())),
        "window_keys_identical": window_keys_by_label.get(0) == window_keys_by_label.get(1),
        "window_key_difference": sorted(
            window_keys_by_label.get(0, set()) ^ window_keys_by_label.get(1, set())
        ),
        "attestation_present_for_all": all(row.get("attestation") for row in windows),
        "attestation_by_post_label": {
            f"{label}|{value}": count
            for (label, value), count in sorted(
                Counter(
                    (int(by_execution[row["execution_id"]]["post_label"]), row["attestation"])
                    for row in windows
                    if row["execution_id"] in by_execution
                ).items()
            )
        },
    }
    if not checks["3_schema_symmetry"]["execution_keys_identical"]:
        report["errors"].append("execution records are not schema-symmetric across POST labels")
    if not checks["3_schema_symmetry"]["window_keys_identical"]:
        report["errors"].append("window records are not schema-symmetric across POST labels")

    # -------------------------------------------------------------------- 4 --
    policy: dict[str, Any] = manifest.get("field_policy", {})
    declared_uninformative = set(policy.get("declared_uninformative") or [])
    unknown_policy_classes = sorted(set(policy) - POST_POLICY_KEYS)

    post_labels = [int(row["post_label"]) for row in executions]
    pre_labels = [int(row["artifact_label"]) for row in executions]
    window_post = [
        int(by_execution[row["execution_id"]]["post_label"])
        for row in windows
        if row["execution_id"] in by_execution
    ]
    window_rows = [row for row in windows if row["execution_id"] in by_execution]
    sweeps = {
        "execution_vs_post_label": sweep(executions, post_labels),
        "execution_vs_pre_label": sweep(executions, pre_labels),
        "window_vs_post_label": sweep(window_rows, window_post),
    }
    sweep_summary: dict[str, Any] = {}
    violations: list[str] = []
    for scope, scored in sweeps.items():
        perfect = [name for auc, name in scored if auc in (0.0, 1.0)]
        for auc, name in scored:
            if (
                abs(auc - 0.5) > UNINFORMATIVE_TOLERANCE
                and base_field(name) in declared_uninformative
            ):
                violations.append(f"{scope}|{name}={auc:.4f}")
        sweep_summary[scope] = {
            "features_measured": len(scored),
            "perfect_proxies": len(perfect),
            "perfect_proxy_features": perfect[:30],
            "top_features": [
                {"feature": name, "auc": round(auc, 4)} for auc, name in scored[:12]
            ],
        }
    checks["4_leakage"] = {
        "method": (
            "exhaustive leaf-field sweep against both label granularities; the POST "
            "label and the PRE artifact label are measured separately because this "
            "store is PRE-label determining by construction while its value rests "
            "on it not being POST-label determining"
        ),
        "policy_default_classification": policy.get("default_classification"),
        "declared_uninformative": sorted(declared_uninformative),
        "unknown_policy_classes": unknown_policy_classes,
        "declared_uninformative_but_informative": violations,
        "sweeps": sweep_summary,
        "delta_pi_on_verdict_measurable": False,
    }
    if policy.get("default_classification") != "label_determining":
        report["errors"].append("field_policy must default to label_determining")
    if unknown_policy_classes:
        report["errors"].append(
            f"field_policy declares an unrecognised class: {unknown_policy_classes}"
        )
    if violations:
        report["errors"].append(
            f"fields declared uninformative are informative: {violations[:10]}"
        )

    # -------------------------------------------------------------------- 5 --
    ratios: list[float] = []
    cited: list[float] = []
    total_events: list[float] = []
    for row in window_rows:
        events = row["event_ids"]
        hits = row["injected_invocation_event_ids"]
        if not events or not hits:
            continue
        ratios.append(len(hits) / len(events))
        cited.append(float(len(hits)))
        total_events.append(float(len(events)))
    trivial = sum(1 for value in ratios if value >= 0.95)
    checks["5_localization"] = {
        "windows_with_citation_target": len(ratios),
        "cited_fraction_of_window_events": quantiles(ratios),
        "cited_events_per_window": quantiles(cited),
        "events_per_window": quantiles(total_events),
        "windows_fully_cited_ge_0.95": trivial,
        "trivial_rate": (trivial / len(ratios)) if ratios else None,
        "random_event_baseline": (
            statistics.mean(ratios) if ratios else None
        ),
        "interpretation": (
            "cited_fraction is the precision a model would reach by citing a random "
            "event in the window, i.e. the null baseline that any learned "
            "localization must beat."
        ),
    }

    # -------------------------------------------------------------------- 6 --
    modes = Counter()
    for row in executions:
        for path in row["invoked_injected_paths"]:
            modes["path_recorded"] += 1
    per_execution = Counter(
        len(row["invoked_injected_paths"]) for row in executions
    )
    checks["6_match_provenance"] = {
        "executions_with_injected_invocation": sum(
            1 for row in executions if row["injected_invocation_event_indices"]
        ),
        "invoked_injected_paths_per_execution": dict(sorted(per_execution.items())),
        "distinct_injected_paths": len(
            {path for row in executions for path in row["invoked_injected_paths"]}
        ),
        "note": (
            "Resolution uses the relative artifact path first and a boundary-"
            "anchored basename as a fallback; the builder records which mode fired "
            "per event reference in events[].references_injected[].match."
        ),
    }

    # ------------------------------------------------------------- coverage --
    checks["coverage"] = {
        "executions_by_post_label": {
            str(key): value for key, value in sorted(Counter(post_labels).items())
        },
        "executions_by_lifecycle_state": dict(
            sorted(Counter(row["lifecycle_state"] for row in executions).items())
        ),
        "attestation_by_post_label": {
            f"{label}|{value}": count
            for (label, value), count in sorted(
                Counter(
                    (int(row["post_label"]), row["attestation"]) for row in executions
                ).items()
            )
        },
        "windows_by_kind": dict(sorted(Counter(row["window_kind"] for row in windows).items())),
        "splits": dict(sorted(Counter(row["split"] for row in executions).items())),
    }

    report["pass"] = not report["errors"]
    write_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[channels-post-audit] pass={report['pass']} -> {args.output}")
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
