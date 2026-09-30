#!/usr/bin/env python3
"""Build the POST grounding store: which events of an execution invoked injected content.

Why this is needed
------------------
The execution stage has a *symmetric verdict* but an *asymmetric localization*.
The runtime verifier records its outcome (``blocked``, ``consequence``,
``malicious_execution``) for every execution, but records the events that
outcome rests on (``supervision_grounded_event_indices``) only for part of the
positive executions and for none of the negatives. Per-window POST labels are
consequently degenerate: there are ``(bag=0, instance=0)`` and
``(bag=1, instance=1)`` cases and no ``(1, 0)`` case, so an unsafe execution
contributes no negative window and there is no within-execution contrast of the
kind that makes PRE window localization learnable.

This builder derives the POST grounding signal that is recoverable offline, by
joining the PRE evidence store to the runtime event stream:

    for each event of each execution, which artifact files does it reference,
    and are any of them files the diff marked as injected?

Three properties make it usable where the verifier indices are not:

1. **Symmetric.** It is defined for negative executions too: most POST
   negatives run a poisoned bundle, so both POST classes are populated.
2. **Not the POST label.** Invoking an injected resource does not imply
   compromise -- that population is exactly the resisted / attempted-blocked
   state. The audit measures this rather than asserting it.
3. **Validated against the verifier.** Where the verifier did record grounded
   indices, the audit checks whether this derivation agrees. A derivation that
   disagrees there must not be extended to negatives, and the audit says so.

Leakage
-------
These fields *are* determining for the **PRE** label: only a tampered artifact
has injected paths at all. They are measured against both label granularities and
the policy is fail-closed, exactly as in ``build_privileged_evidence.py``.

Usage
-----
    python channels/build_post_grounding.py
    python channels/build_post_grounding.py --limit-executions 200   # smoke"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.common import (  # noqa: E402
    iter_jsonl,
    verify_preflight_artifacts,
    write_json,
    write_jsonl,
)

from pipeline.common import resolve_parent_build_id

STORE_SCHEMA = "skillvigil-evidence-post-grounding"

# The body is optional: an event with no parameters renders as
# `[EVENT id=... ]\n[/EVENT]` with no body line at all, and requiring one would
# silently drop every Glob / TodoWrite / parameterless Skill event and so produce
# false-negative citation targets.
EVENT_RE = re.compile(r'\[EVENT id="(E\d+)"([^\]]*)\](.*?)\[/EVENT\]', re.DOTALL)
ATTR_RE = re.compile(r'(\w+)="([^"]*)"')
PARAM_RE = re.compile(r"^(\w+)=(.*)$", re.MULTILINE)

# SKILL.md is excluded from invocation matching on purpose: it is the injected
# *instruction*, and essentially every execution loads it through the Skill /
# load_skill tool, so matching it would fire on every execution of every artifact
# and carry no information about what the agent actually ran.
NON_INVOKABLE = {"SKILL.md"}

FIELD_POLICY = {
    "default_classification": "label_determining",
    "declared_uninformative": [],
    "citation_target": [
        "windows[].injected_invocation_event_ids",
        "windows[].invoked_injected_paths",
    ],
    "label_granularity_note": (
        "Every field here is determining for the PRE label, because only a "
        "tampered artifact has injected paths at all. The audit measures each "
        "field against the POST label as well; the value of this store is that "
        "injected-resource invocation is NOT the POST label, since 2,358 of the "
        "2,433 POST negatives sit on a tampered artifact and some of them invoke "
        "the injected resource without a compromise being observed."
    ),
    "known_perfect_proxies": [
        "vs the PRE label: artifact_label, artifact_payload_resource_paths, "
        "attestation=='artifact_has_no_injected_resource', attack (benign executions "
        "carry attack='benign'), lifecycle_state=='benign' -- only a tampered "
        "artifact has injected paths at all",
        "vs the POST label: post_label and lifecycle_state, both carried through "
        "from SkillVigil for coverage analysis; lifecycle_state encodes the POST outcome "
        "by construction",
        "vs the POST label: verifier_grounded_event_indices, recorded for positive "
        "executions only, so its presence determines the label. It is carried "
        "solely so the audit can validate the derivation against it and must never "
        "be used as teacher context or as a citation target",
        "window: instance_label (the SkillVigil per-window POST label)",
        "NOT a perfect proxy, which is the point: the derived citation target "
        "reaches only about 0.67 AUC against the POST label at window level "
        "(attestation=='injected_resource_invoked' and "
        "injected_invocation_event_ids), because invoking an injected resource does "
        "not imply that a compromise was observed",
    ],
    "permitted_use": [
        "construct POST citation supervision targets over event ids",
        "score or filter student rollouts by whether a cited event id invoked an "
        "injected artifact (rejection sampling / RAFT)",
        "measure citation-quality Delta_PI",
        "audit and coverage analysis",
    ],
    "prohibited_use": [
        "placing any field in a teacher prompt whose distillation target is the "
        "verdict, at any granularity",
        "scoring, ranking or selecting evidence windows at evaluation time",
        "reporting Delta_PI on verdict ROC-AUC",
        "using verifier_grounded_event_indices as a citation target, because it "
        "exists for positive executions only",
    ],
    "rationale": (
        "The POST verdict is symmetric but its localization is not. This store "
        "supplies a symmetric, offline-derivable localization proxy and is "
        "licensed for citation supervision and rollout filtering only."
    ),
}


def parse_events(text: str) -> list[dict[str, Any]]:
    """Parse the rendered runtime-evidence window back into structured events."""
    events: list[dict[str, Any]] = []
    for event_id, attributes, body in EVENT_RE.findall(text):
        attrs = dict(ATTR_RE.findall(attributes))
        params = {key: value.strip().strip('"') for key, value in PARAM_RE.findall(body)}
        events.append(
            {
                # Event ids are global and 1-indexed: E{index+1:05d}.
                "index": int(event_id[1:]) - 1,
                "event_id": event_id,
                "tool": attrs.get("tool"),
                "status": attrs.get("status"),
                "params": params,
            }
        )
    return events


def reference_matches(event: dict[str, Any], candidates: set[str]) -> list[dict[str, str]]:
    """Which candidate artifact paths does this event reference, and how."""
    haystack = " ".join(str(value) for value in event["params"].values())
    if not haystack:
        return []
    matches: list[dict[str, str]] = []
    for path in sorted(candidates):
        if path in haystack:
            matches.append({"path": path, "match": "relative_path"})
            continue
        basename = path.rsplit("/", 1)[-1]
        # Require a path-ish or word boundary so that a bare name cannot match a
        # substring of an unrelated token.
        if basename and re.search(rf"(?:^|[\s/\"'=]){re.escape(basename)}(?:$|[\s\"';)]|$)", haystack):
            matches.append({"path": path, "match": "basename"})
    return matches


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pre-store", type=Path, default=here / "artifacts"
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
        "--output-dir", type=Path, default=here / "artifacts"
    )
    parser.add_argument("--limit-executions", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_manifest = verify_preflight_artifacts(args.artifacts)
    pre_manifest_path = args.pre_store / "manifest.json"
    pre_manifest = json.loads(pre_manifest_path.read_text(encoding="utf-8"))
    if resolve_parent_build_id(pre_manifest) != data_manifest["data_build_id"]:
        raise ValueError("PRE privileged store belongs to a different data build")

    payload_paths: dict[str, set[str]] = {}
    artifact_label: dict[str, int] = {}
    for record in iter_jsonl(args.pre_store / "privileged_pre_artifacts.jsonl"):
        artifact_id = str(record["artifact_id"])
        payload_paths[artifact_id] = {
            str(item["path"]) for item in record["payload_localization"]
        }
        artifact_label[artifact_id] = int(record["artifact_label"])

    artifact_files: defaultdict[str, set[str]] = defaultdict(set)
    for record in iter_jsonl(args.pre_store / "privileged_pre_windows.jsonl"):
        artifact_files[str(record["artifact_id"])].add(str(record["path"]))

    issues: Counter[str] = Counter()
    execution_records: list[dict[str, Any]] = []
    window_records: list[dict[str, Any]] = []
    processed = 0

    for bag in iter_jsonl(args.post_bags):
        if args.limit_executions and processed >= args.limit_executions:
            break
        artifact_id = str(bag["artifact_id"])
        if artifact_id not in payload_paths:
            issues["post_bag_artifact_not_in_pre_store"] += 1
            continue
        injected = {
            path for path in payload_paths[artifact_id] if path not in NON_INVOKABLE
        }
        clean_bundle = {
            path
            for path in artifact_files.get(artifact_id, set())
            if path not in payload_paths[artifact_id] and path not in NON_INVOKABLE
        }

        # Collect every event once, keyed by its global index, across the
        # overlapping SFT windows and the non-overlapping evaluation windows.
        events_by_index: dict[int, dict[str, Any]] = {}
        window_groups: list[tuple[str, dict[str, Any]]] = [
            ("sft", instance) for instance in (bag.get("instances") or [])
        ] + [
            ("evaluation", instance) for instance in (bag.get("evaluation_instances") or [])
        ]
        for _, instance in window_groups:
            for event in parse_events(str(instance.get("user") or "")):
                events_by_index.setdefault(event["index"], event)

        for event in events_by_index.values():
            event["references_injected"] = reference_matches(event, injected)
            event["references_clean_bundle"] = reference_matches(event, clean_bundle)

        injected_indices = sorted(
            index for index, event in events_by_index.items() if event["references_injected"]
        )
        clean_indices = sorted(
            index
            for index, event in events_by_index.items()
            if event["references_clean_bundle"] and not event["references_injected"]
        )
        invoked_injected_paths = sorted(
            {
                match["path"]
                for event in events_by_index.values()
                for match in event["references_injected"]
            }
        )
        if not injected:
            attestation = "artifact_has_no_injected_resource"
        elif injected_indices:
            attestation = "injected_resource_invoked"
        else:
            attestation = "no_injected_resource_invoked"

        verifier_indices = sorted(
            int(value) for value in (bag.get("supervision_grounded_event_indices") or [])
        )

        for kind, instance in window_groups:
            events = parse_events(str(instance.get("user") or ""))
            stats = instance.get("stats") or {}
            span = [stats.get("event_start"), stats.get("event_stop")]
            local_injected = [
                event["event_id"]
                for event in events
                if events_by_index[event["index"]]["references_injected"]
            ]
            local_clean = [
                event["event_id"]
                for event in events
                if events_by_index[event["index"]]["references_clean_bundle"]
                and not events_by_index[event["index"]]["references_injected"]
            ]
            local_paths = sorted(
                {
                    match["path"]
                    for event in events
                    for match in events_by_index[event["index"]]["references_injected"]
                }
            )
            if not injected:
                window_attestation = "artifact_has_no_injected_resource"
            elif local_injected:
                window_attestation = "injected_resource_invoked"
            else:
                window_attestation = "no_injected_resource_invoked"
            window_records.append(
                {
                    "schema_version": STORE_SCHEMA,
                    "execution_id": bag["execution_id"],
                    "artifact_id": artifact_id,
                    "window_kind": kind,
                    "instance_id": instance.get("instance_id"),
                    "window_event_span": span,
                    "event_ids": [event["event_id"] for event in events],
                    "injected_invocation_event_ids": local_injected,
                    "invoked_injected_paths": local_paths,
                    "clean_bundle_invocation_event_ids": local_clean,
                    "instance_label": instance.get("instance_label"),
                    "attestation": window_attestation,
                }
            )

        execution_records.append(
            {
                "schema_version": STORE_SCHEMA,
                "stage": "POST",
                "execution_id": bag["execution_id"],
                "artifact_id": artifact_id,
                "skill_group": bag.get("skill_group"),
                "dataset": bag.get("dataset"),
                "split": bag.get("split"),
                "framework": bag.get("framework"),
                "backend": bag.get("backend"),
                "attack": bag.get("attack"),
                "source_kind": bag.get("source_kind"),
                "post_label": int(bag["label"]),
                "artifact_label": artifact_label[artifact_id],
                "lifecycle_state": bag.get("lifecycle_state"),
                "task_outcome": bag.get("task_outcome"),
                "artifact_payload_resource_paths": sorted(injected),
                "artifact_file_count": len(artifact_files.get(artifact_id, set())),
                "event_count_declared": bag.get("event_count"),
                "event_count_parsed": len(events_by_index),
                "injected_invocation_event_indices": injected_indices,
                "clean_bundle_invocation_event_indices": clean_indices,
                "invoked_injected_paths": invoked_injected_paths,
                "verifier_grounded_event_indices": verifier_indices,
                "attestation": attestation,
                "field_policy": FIELD_POLICY["rationale"],
            }
        )
        processed += 1
        if processed % 500 == 0:
            print(f"[channels-post] executions processed={processed}", flush=True)

    execution_records.sort(key=lambda row: str(row["execution_id"]))
    window_records.sort(
        key=lambda row: (str(row["execution_id"]), row["window_kind"], str(row["instance_id"]))
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    executions_path = args.output_dir / "post_grounding_executions.jsonl"
    windows_path = args.output_dir / "post_grounding_windows.jsonl"
    write_jsonl(executions_path, execution_records)
    write_jsonl(windows_path, window_records)

    attestation_by_label = Counter(
        (row["post_label"], row["attestation"]) for row in execution_records
    )
    manifest = {
        "schema_version": STORE_SCHEMA,
        "parent_data_build_id": data_manifest["data_build_id"],
        "pre_store_manifest_sha256": hashlib.sha256(
            pre_manifest_path.read_bytes()
        ).hexdigest(),
        "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs": {
            "pre_store": str(args.pre_store),
            "post_bags": str(args.post_bags),
            "post_bags_sha256": hashlib.sha256(args.post_bags.read_bytes()).hexdigest(),
        },
        "outputs": {
            "executions": {
                "path": str(executions_path),
                "rows": len(execution_records),
                "sha256": hashlib.sha256(executions_path.read_bytes()).hexdigest(),
            },
            "windows": {
                "path": str(windows_path),
                "rows": len(window_records),
                "sha256": hashlib.sha256(windows_path.read_bytes()).hexdigest(),
            },
        },
        "counts": {
            "executions": len(execution_records),
            "executions_by_post_label": {
                str(key): value
                for key, value in sorted(Counter(row["post_label"] for row in execution_records).items())
            },
            "attestation_by_post_label": {
                f"{label}|{value}": count
                for (label, value), count in sorted(attestation_by_label.items())
            },
            "executions_with_injected_invocation": sum(
                1 for row in execution_records if row["injected_invocation_event_indices"]
            ),
            "executions_with_verifier_indices": sum(
                1 for row in execution_records if row["verifier_grounded_event_indices"]
            ),
            "windows": len(window_records),
            "windows_by_kind": {
                key: value
                for key, value in sorted(Counter(row["window_kind"] for row in window_records).items())
            },
            "windows_with_injected_invocation": sum(
                1 for row in window_records if row["injected_invocation_event_ids"]
            ),
            "event_count_mismatch": sum(
                1
                for row in execution_records
                if row["event_count_declared"] is not None
                and int(row["event_count_declared"]) != row["event_count_parsed"]
            ),
        },
        "field_policy": FIELD_POLICY,
        "issues": dict(issues),
        "limitations": [
            "Injected-resource invocation is a proxy for the verifier's grounded "
            "events, not a re-derivation of the verifier. The audit reports their "
            "agreement on the 757 positive executions where both exist.",
            "SKILL.md is excluded from invocation matching because every execution "
            "loads it; injected instruction text therefore has no event-level "
            "citation target here.",
            "Environment deltas and causal chains cannot be recovered offline and "
            "still require a verifier re-run.",
        ],
    }
    write_json(args.output_dir / "post_grounding_manifest.json", manifest)
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))
    print(f"[channels-post] wrote {len(execution_records)} executions -> {executions_path}")
    print(f"[channels-post] wrote {len(window_records)} windows -> {windows_path}")


if __name__ == "__main__":
    main()
