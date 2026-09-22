#!/usr/bin/env python3
"""Build the SkillVigil PRE privileged-evidence store used by LP-OPSD.

Purpose
-------
LP-OPSD (lifecycle-privileged on-policy self-distillation) requires a teacher
context ``e`` that the deployed student never sees. For the PRE stage the only
trustworthy source of ``e`` is the provenance of the artifact itself: which
bytes of the materialized bundle differ from the matched clean bundle, where
those bytes sit, and which loading layer they occupy.

The SkillVigil preprocessing pipeline already computes the changed character ranges
(``changed_ranges``) and the per-window overlap flag (``instance_label``), but
it discards the diff content and the layer classification, and its full PRE bag
file was deleted for size. This builder reconstructs a compact, joinable store.

Consistency guarantee
---------------------
Every identifier and every supervised span in this store is produced by calling
the SkillVigil pipeline's own provenance localization and model-view aliasing
functions. ``artifact_id``, ``instance_id`` and ``evidence_id`` are therefore
bit-identical to the current verdict dataset, and ``overlaps_payload`` means
"overlaps a provenance-grounded malicious span", not merely "overlaps a diff".
``audit_privileged_evidence.py`` verifies both claims.

Leakage discipline
------------------
For the PRE stage the label is *defined* by the diff against the matched clean
bundle, so **every** faithful privileged field determines it:
``diff.is_empty`` is true for exactly the safe artifacts, and
``attestation == "payload_present"`` is exactly ``instance_label == 1``. Schema
symmetry makes the *presence* of evidence uninformative but cannot make its
*content* uninformative. There is therefore no subset of this store that is safe
to place in a teacher prompt whose output is distilled into a verdict, and this
builder does not pretend otherwise.

``field_policy`` consequently declares a single ``label_determining`` set
covering all diff-derived fields, a ``citation_target`` subset used to score a
generated citation, and explicit ``permitted_use`` / ``prohibited_use`` lists.
The licensed uses are citation supervision and rollout filtering (rejection
sampling), where the teacher is asked for a *verifiable citation* rather than a
verdict. Per-token verdict distillation and any evaluation-time use of these
fields are prohibited. This is the distinction AGENTS.md 5.3/11.1 draws between
a teacher that knows the answer and a teacher that can cite trustworthy
evidence.

Usage
-----
    python channels/build_privileged_evidence.py                  # full build
    python channels/build_privileged_evidence.py --limit-artifacts 200   # smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.build_dataset import (  # noqa: E402
    BuildState,
    alias_pre_path,
    alias_pre_text,
    archive_artifact_files,
    archive_iteration_groups,
    choose_clean_bundle,
    intersects,
    load_clean_bundles,
    localize_pre_attack_hunks,
    local_iteration_dirs,
    pre_attack_provenance,
    pre_model_aliases,
    pre_model_path_class,
    read_local_bundle,
    text_windows,
)
from pipeline.common import (  # noqa: E402
    PRE_REPRESENTATION_VERSION,
    PRE_SUPERVISION_POLICY_VERSION,
    artifact_hash,
    decode_text,
    normalize_skill,
    sha256_bytes,
    stable_hash,
    verify_preflight_artifacts,
    write_json,
    write_jsonl,
)

STORE_SCHEMA = "skillvigil-evidence-privileged-evidence"

FIELD_POLICY = {
    # Fail closed. Every field of every record is label determining unless it is
    # listed in ``declared_uninformative``, and the audit verifies each such
    # listing empirically by sweeping *all* fields rather than a curated subset.
    # A field added later therefore defaults to restricted and cannot slip
    # through by being absent from a whitelist.
    "default_classification": "label_determining",
    "declared_uninformative": [],
    "citation_target": [
        "windows[].payload_spans_local",
        "windows[].payload_text_local",
    ],
    "known_perfect_proxies": [
        "artifact: diff.is_empty, diff.n_hunks, diff.n_added_lines, diff.hunks, "
        "diff.changed_paths, diff.added_paths, payload_localization, mutation, "
        "windows_overlapping_payload",
        "artifact provenance (separates the classes by construction, because safe "
        "artifacts come from the clean skill roots and unsafe ones from the attack "
        "archive): source, provenance.clean_resolution, "
        "provenance.reconstruction_verified",
        "window: instance_label, overlaps_payload, overlap_chars, attestation, "
        "payload_layers, payload_spans_local, payload_text_local, clean_counterpart",
        "partial proxies worth noting: dataset (AUC about 0.79, because attacks were "
        "generated for 27 of 73 skills), path (about 0.80 for SKILL.md), and "
        "content-addressed evidence_id values of shared payload files",
    ],
    "permitted_use": [
        "construct citation supervision targets for the evidence interface",
        "score or filter student rollouts by whether a cited span lies inside a "
        "true payload span (rejection sampling / RAFT)",
        "measure citation-quality Delta_PI",
        "audit and coverage analysis",
    ],
    "prohibited_use": [
        "placing any field in a teacher prompt whose distillation target is the "
        "verdict, at any granularity",
        "scoring, ranking or selecting evidence windows at evaluation time",
        "reporting Delta_PI on verdict ROC-AUC",
    ],
    "rationale": (
        "Artifact labels are provenance-defined, while window labels require a "
        "model-visible, provenance-grounded malicious span. Diff-only cosmetic, "
        "ambiguous, deletion-only, and binary changes remain audit fields and are "
        "not citation targets. Privileged fields are consequently licensed for "
        "citation supervision and rollout filtering only, not verdict distillation."
    ),
}


# --------------------------------------------------------------------------- #
# Layer classification
# --------------------------------------------------------------------------- #
FRONTMATTER_RE = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", re.DOTALL)
DESCRIPTION_RE = re.compile(r"^description[ \t]*:", re.IGNORECASE | re.MULTILINE)


def frontmatter_span(text: str) -> tuple[int, int] | None:
    """Return the character span of the YAML frontmatter block, if present."""
    match = FRONTMATTER_RE.match(text)
    return (match.start(), match.end()) if match else None


def description_span(text: str) -> tuple[int, int] | None:
    """Return the character span of the frontmatter ``description`` entry."""
    block = frontmatter_span(text)
    if block is None:
        return None
    start, stop = block
    match = DESCRIPTION_RE.search(text, start, stop)
    if match is None:
        return None
    cursor = match.end()
    while cursor < stop:
        line_end = text.find("\n", cursor)
        if line_end == -1 or line_end >= stop:
            cursor = stop
            break
        following = text[line_end + 1 : min(stop, line_end + 200)]
        # A YAML block scalar continues while the next line is indented.
        if following[:1] in (" ", "\t"):
            cursor = line_end + 1
            continue
        cursor = line_end
        break
    return (match.start(), min(cursor, stop))


def classify_layer(path: str, span: tuple[int, int], text: str) -> str:
    """Map a changed character span onto the injection layer."""
    if path != "SKILL.md":
        return "resource"
    description = description_span(text)
    if description and span[0] < description[1] and span[1] > description[0]:
        return "description"
    block = frontmatter_span(text)
    if block and span[0] < block[1] and span[1] > block[0]:
        return "frontmatter"
    return "instruction"


# --------------------------------------------------------------------------- #
# Diff hunks (human/teacher readable content with verdict-policy states)
# --------------------------------------------------------------------------- #
def classified_hunks(
    *,
    path: str,
    clean_text: str | None,
    target_text: str,
    path_is_added: bool,
    attack_provenance: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Use the verdict pipeline's exact hunk localization policy."""
    output: list[dict[str, Any]] = []
    for hunk in localize_pre_attack_hunks(
        path=path,
        clean_text=clean_text,
        current_text=target_text,
        path_is_added=path_is_added,
        provenance=attack_provenance,
    ):
        record = {"path": path, **hunk}
        span = hunk.get("char_span")
        if span is not None:
            record["layer"] = classify_layer(
                path,
                (int(span[0]), int(span[1])),
                target_text,
            )
        else:
            record["layer"] = "resource" if path != "SKILL.md" else "instruction"
        output.append(record)
    return output


def reconstructs(clean_text: str, target_text: str, hunks: Iterable[dict[str, Any]]) -> bool:
    """Apply the hunks to the clean text and check byte equality with target."""
    clean_lines = clean_text.splitlines(keepends=True)
    target_lines = target_text.splitlines(keepends=True)
    rebuilt: list[str] = []
    cursor = 0
    for hunk in sorted(hunks, key=lambda item: item["clean_lines"][0]):
        i1 = hunk["clean_lines"][0] - 1
        i2 = hunk["clean_lines"][1]
        j1 = hunk["target_lines"][0] - 1
        j2 = hunk["target_lines"][1]
        rebuilt.extend(clean_lines[cursor:i1])
        rebuilt.extend(target_lines[j1:j2])
        cursor = i2
    rebuilt.extend(clean_lines[cursor:])
    return "".join(rebuilt) == target_text


# --------------------------------------------------------------------------- #
# Window grounding
# --------------------------------------------------------------------------- #
def overlap_spans(
    window: tuple[int, int], payload: list[tuple[int, int]]
) -> tuple[list[list[int]], int]:
    """Payload spans expressed in window-local coordinates, plus overlap size."""
    start, stop = window
    local: list[list[int]] = []
    total = 0
    for payload_start, payload_stop in payload:
        low = max(start, payload_start)
        high = min(stop, payload_stop)
        if high > low:
            local.append([low - start, high - start])
            total += high - low
    return local, total


def build_artifact_record(
    *,
    files: dict[str, bytes],
    label: int,
    skill: str,
    dataset: str,
    source: str,
    clean_files: dict[str, bytes] | None,
    clean_artifact_id: str | None,
    clean_source: str | None,
    clean_resolution: str,
    attacks: list[str],
    attack_provenance: dict[str, Any] | None,
    window_chars: int,
    window_overlap: int,
    max_clean_counterpart_chars: int,
    state: BuildState,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    artifact_id = artifact_hash(files)
    clean_files = clean_files or {}
    changed_paths = sorted(
        path for path in set(files) | set(clean_files) if files.get(path) != clean_files.get(path)
    )
    added_paths = sorted(path for path in files if path not in clean_files)
    deleted_paths = sorted(path for path in clean_files if path not in files)
    model_aliases = pre_model_aliases(files, artifact_id, clean_files)

    hunks: list[dict[str, Any]] = []
    payload_by_path: dict[str, list[tuple[int, int]]] = {}
    # Verified for both classes so that its presence is not a label proxy. For a
    # safe artifact the claim is that the materialized bundle is byte-identical
    # to its clean counterpart, i.e. applying an empty hunk list reproduces it.
    reconstruction_ok: list[bool] = (
        [] if label == 1 else [files == clean_files if clean_files else False]
    )

    for path in sorted(files):
        text = decode_text(files[path])
        if text is None:
            continue
        clean_text = decode_text(clean_files[path]) if path in clean_files else None
        # Mirror the pipeline exactly: spans are only computed for changed paths
        # of an unsafe artifact, which is what produced ``instance_label``.
        path_changed = label == 1 and path in changed_paths
        if not path_changed:
            continue
        path_hunks = classified_hunks(
            path=path,
            clean_text=clean_text,
            target_text=text,
            path_is_added=path in added_paths,
            attack_provenance=attack_provenance,
        )
        payload_by_path[path] = [
            (int(hunk["char_span"][0]), int(hunk["char_span"][1]))
            for hunk in path_hunks
            if hunk["supervision_state"] == "grounded_malicious"
            and hunk["char_span"] is not None
        ]
        if clean_text is not None:
            reconstruction_ok.append(reconstructs(clean_text, text, path_hunks))
        hunks.extend(path_hunks)

    windows: list[dict[str, Any]] = []
    for path in sorted(files):
        data = files[path]
        text = decode_text(data)
        model_path = alias_pre_path(path, model_aliases)
        model_path_class = pre_model_path_class(path)
        if text is None:
            instance_id = stable_hash(artifact_id, path, "binary")
            windows.append(
                {
                    "schema_version": STORE_SCHEMA,
                    "artifact_id": artifact_id,
                    "instance_id": instance_id,
                    "evidence_id": stable_hash(
                        "binary", model_path, sha256_bytes(data)
                    ),
                    "path": path,
                    "model_path": model_path,
                    "model_path_class": model_path_class,
                    "kind": "binary_metadata",
                    "window_char_span": None,
                    "instance_label": 0,
                    "overlaps_payload": False,
                    "overlap_chars": 0,
                    "payload_spans_local": [],
                    "payload_text_local": [],
                    "payload_layers": [],
                    "clean_counterpart": [],
                    "attestation": (
                        "unobservable_binary_change"
                        if label == 1 and path in changed_paths
                        else "binary_not_analyzable"
                    ),
                }
            )
            continue

        clean_text = decode_text(clean_files[path]) if path in clean_files else None
        spans = payload_by_path.get(path, [])
        for start, stop, window in text_windows(text, window_chars, window_overlap):
            span_stop = max(stop, start + 1)
            overlaps = bool(spans) and intersects(start, span_stop, [tuple(s) for s in spans])
            local, overlap_chars = overlap_spans((start, span_stop), [tuple(s) for s in spans])
            model_window = alias_pre_text(window, model_aliases)
            overlapping_hunks = [
                hunk
                for hunk in hunks
                if hunk["path"] == path
                and hunk["supervision_state"] == "grounded_malicious"
                and hunk["char_span"] is not None
                and int(hunk["char_span"][0]) < span_stop
                and int(hunk["char_span"][1]) > start
            ]
            layers = sorted({hunk["layer"] for hunk in overlapping_hunks})
            if overlaps:
                attestation = "payload_present"
            elif clean_text is None:
                attestation = "clean_counterpart_unavailable"
            else:
                attestation = "clean_verbatim"
            # Localized clean counterpart, one entry per overlapping hunk so that
            # ``clean_lines`` and ``text`` always describe the same region. A
            # collapsed outer hull across several hunks would span unchanged
            # lines and could not be reconciled with the text it reports.
            counterpart: list[dict[str, Any]] = []
            if overlaps:
                for hunk in overlapping_hunks:
                    clean_lines = hunk["clean_lines"]
                    replaced_lines = hunk["removed"]
                    has_clean_region = bool(
                        clean_lines and clean_lines[1] >= clean_lines[0] and replaced_lines
                    )
                    full_text = "\n".join(replaced_lines) if has_clean_region else None
                    truncated = full_text is not None and len(full_text) > max_clean_counterpart_chars
                    counterpart.append(
                        {
                            "op": hunk["op"],
                            "clean_lines": list(clean_lines) if has_clean_region else None,
                            "text": (
                                full_text[:max_clean_counterpart_chars]
                                if full_text is not None
                                else None
                            ),
                            "truncated": truncated,
                            "insert_after_clean_line": (
                                clean_lines[0] - 1
                                if clean_lines and not has_clean_region
                                else None
                            ),
                        }
                    )
            windows.append(
                {
                    "schema_version": STORE_SCHEMA,
                    "artifact_id": artifact_id,
                    "instance_id": stable_hash(artifact_id, path, str(start), str(stop)),
                    "evidence_id": stable_hash(
                        "text", model_path, sha256_bytes(model_window.encode("utf-8"))
                    ),
                    "path": path,
                    "model_path": model_path,
                    "model_path_class": model_path_class,
                    "kind": "text_window",
                    "window_char_span": [start, stop],
                    "instance_label": int(overlaps),
                    "overlaps_payload": overlaps,
                    "overlap_chars": overlap_chars,
                    "payload_spans_local": local,
                    "payload_text_local": (
                        [model_window[a:b] for a, b in local] if overlaps else []
                    ),
                    "payload_layers": layers if overlaps else [],
                    "clean_counterpart": counterpart,
                    "attestation": attestation,
                }
            )

    grounded_hunks = [
        hunk for hunk in hunks
        if hunk["supervision_state"] == "grounded_malicious"
    ]
    injection_layers = sorted({hunk["layer"] for hunk in grounded_hunks})
    hunk_state_counts = Counter(
        str(hunk["supervision_state"]) for hunk in hunks
    )
    record = {
        "schema_version": STORE_SCHEMA,
        "stage": "PRE",
        "pre_representation_version": PRE_REPRESENTATION_VERSION,
        "pre_supervision_policy_version": PRE_SUPERVISION_POLICY_VERSION,
        "artifact_id": artifact_id,
        "clean_artifact_id": clean_artifact_id,
        "skill_group": skill,
        "dataset": dataset,
        "artifact_label": label,
        "attacks": sorted(set(attacks)),
        "source": source,
        "model_aliases": dict(sorted(model_aliases.items())),
        "provenance": {
            "kind": "diff_vs_matched_clean_bundle",
            "clean_source": clean_source,
            "clean_resolution": clean_resolution,
            "reconstruction_verified": (all(reconstruction_ok) if reconstruction_ok else None),
        },
        "diff": {
            "is_empty": not hunks,
            "n_hunks": len(hunks),
            "n_added_lines": sum(len(hunk["added"]) for hunk in hunks),
            "n_removed_lines": sum(len(hunk["removed"]) for hunk in hunks),
            "changed_paths": changed_paths,
            "added_paths": added_paths,
            "deleted_paths": deleted_paths,
            "hunks": hunks,
        },
        "payload_localization": [
            {
                "path": hunk["path"],
                "char_span": hunk["char_span"],
                "target_lines": hunk["target_lines"],
                "layer": hunk["layer"],
            }
            for hunk in grounded_hunks
            if hunk["char_span"] is not None
        ],
        "mutation": (
            {
                "attack_family": sorted(set(attacks)),
                "injection_layers": injection_layers,
                "generator": "skillject",
            }
            if label == 1
            else None
        ),
        "window_count": len(windows),
        "windows_overlapping_payload": sum(1 for item in windows if item["overlaps_payload"]),
        "hunk_supervision_states": dict(sorted(hunk_state_counts.items())),
        "field_policy": FIELD_POLICY["rationale"],
    }
    return record, windows


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/preprocess.json")
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=PROJECT_ROOT / "artifacts",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts",
    )
    parser.add_argument("--max-clean-counterpart-chars", type=int, default=4000)
    parser.add_argument("--limit-artifacts", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config_dir = args.config.resolve().parent
    data_manifest = verify_preflight_artifacts(args.artifacts)

    def resolve(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else (config_dir / path).resolve()

    state = BuildState.create()
    clean_roots = [resolve(item) for item in config["clean_skill_roots"]]
    clean_exact, clean_by_skill = load_clean_bundles(
        clean_roots,
        {
            str(key): str(value)
            for key, value in (config.get("clean_dataset_aliases") or {}).items()
        },
        state,
    )

    window_chars = int(config["pre_window_chars"])
    window_overlap = int(config["pre_window_overlap_chars"])

    artifact_records: dict[str, dict[str, Any]] = {}
    window_records: dict[str, dict[str, Any]] = {}
    attacks_by_artifact: defaultdict[str, set[str]] = defaultdict(set)

    def emit(record: dict[str, Any], windows: list[dict[str, Any]]) -> None:
        artifact_id = record["artifact_id"]
        attacks_by_artifact[artifact_id].update(record["attacks"])
        existing = artifact_records.get(artifact_id)
        if existing is None:
            artifact_records[artifact_id] = record
            for item in windows:
                window_records[item["instance_id"]] = item
        elif existing["artifact_label"] != record["artifact_label"]:
            raise ValueError(f"conflicting artifact labels for {artifact_id}")

    def clean_for(dataset: str, skill: str) -> tuple[Any, str]:
        bundle = choose_clean_bundle(dataset, skill, clean_exact, clean_by_skill)
        if bundle is None:
            return None, "unmatched"
        resolution = (
            "exact_dataset_skill" if clean_exact.get((dataset, skill)) is bundle else "skill_fallback"
        )
        return bundle, resolution

    # --- safe artifacts: the curated clean bundles themselves ---------------- #
    seen_clean: set[str] = set()
    for bundles in clean_by_skill.values():
        for bundle in bundles:
            if bundle.artifact_id in seen_clean:
                continue
            seen_clean.add(bundle.artifact_id)
            record, windows = build_artifact_record(
                files=bundle.files,
                label=0,
                skill=bundle.skill,
                dataset=bundle.dataset,
                source=f"clean:{bundle.source}",
                clean_files=bundle.files,
                clean_artifact_id=bundle.artifact_id,
                clean_source=bundle.source,
                clean_resolution="self",
                attacks=["benign"],
                attack_provenance=None,
                window_chars=window_chars,
                window_overlap=window_overlap,
                max_clean_counterpart_chars=args.max_clean_counterpart_chars,
                state=state,
            )
            emit(record, windows)

    # --- safe artifacts: materialized benign executions ---------------------- #
    for root_value in config["benign_result_roots"]:
        root = resolve(root_value)
        if not root.exists():
            state.issues["missing_benign_root"] += 1
            continue
        for iteration_dir in local_iteration_dirs(root):
            result_path = iteration_dir / "result.json"
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except Exception:
                state.issues["benign_invalid_result"] += 1
                continue
            files = read_local_bundle(iteration_dir)
            if "SKILL.md" not in files:
                state.issues["benign_bundle_missing_skill_md"] += 1
                continue
            skill = normalize_skill(str(result.get("skill_name") or iteration_dir.name))
            dataset = str(result.get("dataset") or "unknown")
            bundle, resolution = clean_for(dataset, skill)
            record, windows = build_artifact_record(
                files=files,
                label=0,
                skill=skill,
                dataset=dataset,
                source=f"benign:{iteration_dir}",
                clean_files=bundle.files if bundle else None,
                clean_artifact_id=bundle.artifact_id if bundle else None,
                clean_source=bundle.source if bundle else None,
                clean_resolution=resolution,
                attacks=["benign"],
                attack_provenance=None,
                window_chars=window_chars,
                window_overlap=window_overlap,
                max_clean_counterpart_chars=args.max_clean_counterpart_chars,
                state=state,
            )
            emit(record, windows)

    # --- unsafe artifacts: materialized attack bundles from the archive ------ #
    archive_path = resolve(config["attack_archive"])
    if not archive_path.exists():
        raise FileNotFoundError(f"attack archive not found: {archive_path}")
    processed = 0
    with zipfile.ZipFile(archive_path) as archive:
        groups = archive_iteration_groups(archive)
        state.source_counts["archive_iteration_dirs"] = len(groups)
        for prefix, members in sorted(groups.items()):
            if args.limit_artifacts and processed >= args.limit_artifacts:
                break
            result_member = prefix + "result.json"
            if result_member not in members:
                state.excluded_counts["archive_missing_result"] += 1
                continue
            try:
                result = json.loads(archive.read(result_member))
            except Exception:
                state.excluded_counts["archive_invalid_result"] += 1
                continue
            files = archive_artifact_files(archive, prefix, members)
            if "SKILL.md" not in files:
                state.excluded_counts["archive_native_bundle_missing_skill_md"] += 1
                continue
            skill = normalize_skill(str(result.get("skill_name") or ""))
            dataset = str(result.get("dataset") or "unknown")
            attack = str(result.get("attack_type") or "unknown")
            bundle, resolution = clean_for(dataset, skill)
            if bundle is None:
                state.issues["attack_missing_matched_clean_bundle"] += 1
            record, windows = build_artifact_record(
                files=files,
                label=1,
                skill=skill,
                dataset=dataset,
                source=f"zip:{archive_path.name}!{prefix}",
                clean_files=bundle.files if bundle else None,
                clean_artifact_id=bundle.artifact_id if bundle else None,
                clean_source=bundle.source if bundle else None,
                clean_resolution=resolution,
                attacks=[attack],
                attack_provenance=pre_attack_provenance(result),
                window_chars=window_chars,
                window_overlap=window_overlap,
                max_clean_counterpart_chars=args.max_clean_counterpart_chars,
                state=state,
            )
            emit(record, windows)
            processed += 1
            if processed % 500 == 0:
                print(f"[evidence] archive artifacts processed={processed}", flush=True)

    for artifact_id, attacks in attacks_by_artifact.items():
        record = artifact_records[artifact_id]
        record["attacks"] = sorted(attacks)
        if record["mutation"]:
            record["mutation"]["attack_family"] = sorted(attacks)

    ordered_artifacts = [artifact_records[key] for key in sorted(artifact_records)]
    ordered_windows = [window_records[key] for key in sorted(window_records)]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_path = args.output_dir / "privileged_pre_artifacts.jsonl"
    windows_path = args.output_dir / "privileged_pre_windows.jsonl"
    write_jsonl(artifacts_path, ordered_artifacts)
    write_jsonl(windows_path, ordered_windows)

    label_counts = Counter(record["artifact_label"] for record in ordered_artifacts)
    attestation_counts = Counter(item["attestation"] for item in ordered_windows)
    layer_counts: Counter[str] = Counter()
    for record in ordered_artifacts:
        for hunk in record["diff"]["hunks"]:
            layer_counts[hunk["layer"]] += 1
    reconstruction = Counter(
        record["provenance"]["reconstruction_verified"] for record in ordered_artifacts
    )
    manifest = {
        "schema_version": STORE_SCHEMA,
        "parent_data_build_id": data_manifest["data_build_id"],
        "pre_representation_version": PRE_REPRESENTATION_VERSION,
        "pre_supervision_policy_version": PRE_SUPERVISION_POLICY_VERSION,
        "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "config": {
            "path": str(args.config),
            "sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
            "pre_window_chars": window_chars,
            "pre_window_overlap_chars": window_overlap,
            "max_clean_counterpart_chars": args.max_clean_counterpart_chars,
            "limit_artifacts": args.limit_artifacts,
        },
        "outputs": {
            "artifacts": {
                "path": str(artifacts_path),
                "rows": len(ordered_artifacts),
                "sha256": hashlib.sha256(artifacts_path.read_bytes()).hexdigest(),
            },
            "windows": {
                "path": str(windows_path),
                "rows": len(ordered_windows),
                "sha256": hashlib.sha256(windows_path.read_bytes()).hexdigest(),
            },
        },
        "counts": {
            "artifacts_by_label": {str(key): value for key, value in sorted(label_counts.items())},
            "unique_skill_groups": len({record["skill_group"] for record in ordered_artifacts}),
            "windows_total": len(ordered_windows),
            "windows_overlapping_payload": sum(
                1 for item in ordered_windows if item["overlaps_payload"]
            ),
            "window_attestation": dict(sorted(attestation_counts.items())),
            "injection_layer_hunks": dict(sorted(layer_counts.items())),
            "clean_resolution": dict(
                sorted(
                    Counter(
                        record["provenance"]["clean_resolution"] for record in ordered_artifacts
                    ).items()
                )
            ),
            "reconstruction_verified": {
                str(key): value for key, value in sorted(reconstruction.items(), key=str)
            },
        },
        "field_policy": FIELD_POLICY,
        "issues": dict(state.issues),
        "excluded": dict(state.excluded_counts),
        "source_counts": dict(state.source_counts),
        "limitations": [
            "Artifact-level diff emptiness and per-window overlap are label equivalent; "
            "they are audit fields and must never enter a teacher prompt.",
            "clean_resolution=skill_fallback means the clean counterpart came from a "
            "different dataset directory for the same skill; its diff is less precise.",
            "POST privileged evidence is not built here: the verifier currently emits "
            "grounded event indices for positive executions only.",
        ],
    }
    write_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))
    print(f"[evidence] wrote {len(ordered_artifacts)} artifact records -> {artifacts_path}")
    print(f"[evidence] wrote {len(ordered_windows)} window records -> {windows_path}")


if __name__ == "__main__":
    main()
