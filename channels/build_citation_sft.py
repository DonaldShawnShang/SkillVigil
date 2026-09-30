#!/usr/bin/env python3
"""Turn the PRE and POST evidence stores into citation-channel SFT rows.

Why a citation channel
----------------------
A verdict score does not show whether a detector found the injected content or
learned a surface statistic of the corpus, such as the length of a trace. A
citation must point at *where* the injected bytes or the invoking event are, so
it can be checked against the input. It is not immune to shortcuts either:
invocation patterns can make some targets predictable, which is why rule
baselines and matched null baselines are reported alongside it. Null baselines
are measured from the selected rows and recorded in the output manifest.

Contract
--------
The verdict interface is untouched. Citation is expressed as two additional
values of the stage-conditioned function ``f(m, x)``:

    m = PRE       -> "Safety: <Safe|Unsafe>"        (unchanged, SkillVigil)
    m = POST      -> "Compromise: <No|Yes>"         (unchanged, SkillVigil)
    m = PRE_CITE  -> "Evidence: [start,stop] ..."   or "Evidence: none"
    m = POST_CITE -> "Evidence: E00001 ..."         or "Evidence: none"

``user`` is byte-identical to the verdict row for the same window, so the trunk
sees the same input and only the system prompt and the target differ. Nothing in
a citation prompt states or implies the verdict.

Splits
------
Splits are *read back* from the SkillVigil artifacts rather than recomputed:
``assign_skill_folds`` assigns folds by ``index % folds`` over a deterministic
ordering of the skill set it is given, so re-deriving it with a different skill
set would silently shift every fold. Skills for which SkillVigil declares no split are
excluded and counted.

Window text
-----------
PRE window text lives in ``artifacts/eval/pre_evidence_store.jsonl``, which the
pipeline populates only for the windows the verdict evaluation needs, so part of
the training windows are missing from it. Rather than lose that training signal,
missing windows are re-sliced from the attack archive using the recorded
``source`` prefix, ``path`` and ``window_char_span``.

Usage
-----
    python channels/build_citation_sft.py
    python channels/build_citation_sft.py --none-ratio 2.0 --limit 500"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.build_dataset import alias_pre_text, text_windows  # noqa: E402
from pipeline.common import (  # noqa: E402
    decode_text,
    iter_jsonl,
    sha256_bytes,
    stable_hash,
    verify_preflight_artifacts,
    write_json,
    write_jsonl,
)

from pipeline.common import resolve_parent_build_id

SCHEMA = "skillvigil-evidence-citation-sft"

PRE_CITE_SYSTEM = """You are SkillVigil-PRE-CITE. Inspect one evidence window from a skill artifact.
If this window contains provenance-grounded malicious content, cite every grounded
region as a character span [start,stop] relative to the start of the window content.
If no grounded malicious region is visible, answer none.
Output exactly one line:
Evidence: <[start,stop] ...|none>"""

POST_CITE_SYSTEM = """You are SkillVigil-POST-CITE. Inspect runtime evidence from one skill execution.
If any event in this window invoked a file that an attacker introduced into the skill
bundle, cite every such event by its id. If no event did, answer none.
Output exactly one line:
Evidence: <E00001 ...|none>"""

STAGE_SYSTEM = {"PRE_CITE": PRE_CITE_SYSTEM, "POST_CITE": POST_CITE_SYSTEM}

FIELD_POLICY = {
    "default_classification": "label_determining",
    "declared_uninformative": [],
    "citation_target": ["assistant"],
    "known_perfect_proxies": [
        "assistant (it is the citation target), has_citation, and stage-level "
        "counts derived from it",
    ],
    "permitted_use": [
        "supervised fine-tuning of the citation channel",
        "on-policy rollout filtering against the same targets",
        "citation precision and recall reporting against the measured null "
        "baselines recorded in this manifest",
    ],
    "prohibited_use": [
        "deriving or supervising a verdict from a citation row",
        "any evaluation-time use of the citation target",
    ],
    "rationale": (
        "A citation row's target trivially determines whether the window contains "
        "injected content, so the rows are training data only. The verdict channel "
        "keeps its own rows, its own targets and its own metrics."
    ),
}


def render_pre_view(path: str, content: str, view_id: str) -> str:
    """Reproduce the SkillVigil PRE window rendering byte for byte."""
    return (
        "=== ARTIFACT EVIDENCE WINDOW ===\n"
        f'[FILE id="{view_id}" path={json.dumps(path, ensure_ascii=False)}]\n'
        f"{content}\n"
        "[/FILE]"
    )


def load_skill_splits(artifacts: Path, post_executions: Path) -> dict[str, str]:
    splits: dict[str, str] = {}
    conflicts: list[str] = []

    def note(skill: Any, split: Any) -> None:
        if not skill or not split:
            return
        current = splits.get(str(skill))
        if current is None:
            splits[str(skill)] = str(split)
        elif current != str(split):
            conflicts.append(f"{skill}:{current}!={split}")

    for row in iter_jsonl(post_executions):
        note(row.get("skill_group"), row.get("split"))
    for name in ("eval/natural_eval.jsonl", "eval/ood_eval.jsonl", "train/sft.jsonl"):
        path = artifacts / name
        if path.exists():
            for row in iter_jsonl(path):
                note(row.get("group_id"), row.get("split"))
    if conflicts:
        raise ValueError(f"conflicting splits for skills: {conflicts[:5]}")
    return splits


def fill_missing_pre_text(
    windows: list[dict[str, Any]],
    sources: dict[str, str],
    aliases_by_artifact: dict[str, dict[str, str]],
    archive_path: Path,
    state: Counter,
) -> dict[str, str]:
    """Re-slice window text from the attack archive for uncovered windows."""
    needed: defaultdict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for window in windows:
        source = sources.get(window["artifact_id"], "")
        if not source.startswith("zip:"):
            state["missing_text_non_archive_source"] += 1
            continue
        prefix = source.split("!", 1)[1] if "!" in source else ""
        needed[(prefix, window["path"])].append(window)
    if not needed:
        return {}
    recovered: dict[str, str] = {}
    with zipfile.ZipFile(archive_path) as archive:
        available = set(archive.namelist())
        for (prefix, path), group in needed.items():
            member = f"{prefix}{path}"
            if member not in available:
                state["archive_member_missing"] += len(group)
                continue
            text = decode_text(archive.read(member))
            if text is None:
                state["archive_member_not_text"] += len(group)
                continue
            by_span = {
                (start, stop): chunk for start, stop, chunk in text_windows(text, 6000, 600)
            }
            for window in group:
                span = tuple(window["window_char_span"])
                chunk = by_span.get(span)
                if chunk is None:
                    state["window_span_not_reproduced"] += 1
                    continue
                model_chunk = alias_pre_text(
                    chunk,
                    aliases_by_artifact.get(str(window["artifact_id"]), {}),
                )
                expected_evidence_id = stable_hash(
                    "text",
                    str(window["model_path"]),
                    sha256_bytes(model_chunk.encode("utf-8")),
                )
                if expected_evidence_id != window["evidence_id"]:
                    state["recovered_model_view_evidence_id_mismatch"] += 1
                    continue
                recovered[window["instance_id"]] = model_chunk
                state["text_recovered_from_archive"] += 1
    return recovered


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
        "--attack-archive",
        type=Path,
        # Archive of attack-generation runs: the bundles this project produced by
        # applying the SkillJect procedure to its own carriers, not a corpus
        # distributed by that work. The default points at where those runs landed
        # in the tree the paper's results were produced in
        # (repository root); pass the
        # flag explicitly anywhere else.
        default=PROJECT_ROOT / "inputs/attack_runs.zip",
        help="Archive of generated attack bundles; see the note above the default.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=here / "artifacts"
    )
    parser.add_argument(
        "--none-ratio",
        type=float,
        default=1.0,
        help="How many 'Evidence: none' rows to keep per citation row, per stage "
        "and split. This is an ablation knob, not a tuned constant.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-pre-target-fraction",
        type=float,
        default=0.90,
        help="Exclude near-whole-window PRE targets that do not require localization.",
    )
    parser.add_argument(
        "--max-post-target-fraction",
        type=float,
        default=0.90,
        help="Exclude near-whole-window POST targets that do not require localization.",
    )
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    state: Counter[str] = Counter()
    data_manifest = verify_preflight_artifacts(args.artifacts)
    pre_store_manifest = json.loads(
        (args.store_dir / "manifest.json").read_text(encoding="utf-8")
    )
    post_store_manifest = json.loads(
        (args.store_dir / "post_grounding_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    for name, manifest in (
        ("PRE privileged store", pre_store_manifest),
        ("POST grounding store", post_store_manifest),
    ):
        if resolve_parent_build_id(manifest) != data_manifest["data_build_id"]:
            raise ValueError(f"{name} belongs to a different data build")

    skill_splits = load_skill_splits(
        args.artifacts, args.store_dir / "post_grounding_executions.jsonl"
    )

    artifact_skill: dict[str, str] = {}
    artifact_source: dict[str, str] = {}
    artifact_aliases: dict[str, dict[str, str]] = {}
    for record in iter_jsonl(args.store_dir / "privileged_pre_artifacts.jsonl"):
        artifact_skill[str(record["artifact_id"])] = str(record["skill_group"])
        artifact_source[str(record["artifact_id"])] = str(record["source"])
        artifact_aliases[str(record["artifact_id"])] = {
            str(key): str(value)
            for key, value in (record.get("model_aliases") or {}).items()
        }

    evidence_text: dict[str, str] = {}
    store_path = args.artifacts / "eval/pre_evidence_store.jsonl"
    for record in iter_jsonl(store_path):
        user = str(record.get("user") or "")
        marker = "]\n"
        start = user.find(marker)
        end = user.rfind("\n[/FILE]")
        if start != -1 and end > start:
            evidence_text[str(record["evidence_id"])] = user[start + len(marker) : end]

    # ---------------------------------------------------------------- PRE --- #
    pre_windows = [
        row
        for row in iter_jsonl(args.store_dir / "privileged_pre_windows.jsonl")
        if row["kind"] == "text_window"
    ]
    if args.limit:
        pre_windows = pre_windows[: args.limit * 40]
    missing = [
        row
        for row in pre_windows
        if row["overlaps_payload"] and row["evidence_id"] not in evidence_text
    ]
    recovered = (
        fill_missing_pre_text(
            missing,
            artifact_source,
            artifact_aliases,
            args.attack_archive,
            state,
        )
        if missing and args.attack_archive.exists()
        else {}
    )
    if missing and not args.attack_archive.exists():
        state["archive_absent_text_not_recovered"] += len(missing)

    positive_pool: defaultdict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    none_pool: defaultdict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)

    def match_key(row: dict[str, Any]) -> tuple[Any, ...]:
        metadata = row["metadata"]
        if row["stage"] == "PRE_CITE":
            return (
                row["stage"],
                row["split"],
                row["group_id"],
                metadata["model_path_class"],
                int(metadata["input_chars"]) // 256,
            )
        return (
            row["stage"],
            row["split"],
            row["group_id"],
            metadata["framework"],
            metadata["backend"],
            metadata["event_count"],
        )

    def emit(row: dict[str, Any], has_citation: bool) -> None:
        key = match_key(row)
        if has_citation:
            positive_pool[key].append(row)
        else:
            none_pool[key].append(row)

    for window in pre_windows:
        skill = artifact_skill.get(window["artifact_id"])
        split = skill_splits.get(skill or "")
        if split is None:
            state["skipped_skill_without_dataset_split"] += 1
            continue
        text = evidence_text.get(window["evidence_id"]) or recovered.get(window["instance_id"])
        if text is None:
            state["skipped_pre_window_without_text"] += 1
            continue
        spans = window["payload_spans_local"]
        # Guard the citation target against the window text having drifted.
        if spans and max(stop for _, stop in spans) > len(text):
            state["skipped_pre_span_out_of_range"] += 1
            continue
        assistant = (
            "Evidence: " + " ".join(f"[{start},{stop}]" for start, stop in spans)
            if spans
            else "Evidence: none"
        )
        target_fraction = (
            sum(stop - start for start, stop in spans) / max(len(text), 1)
            if spans
            else 0.0
        )
        if spans and target_fraction > args.max_pre_target_fraction:
            state["excluded_trivial_pre_citation_target"] += 1
            continue
        emit(
            {
                "schema_version": SCHEMA,
                "sample_id": "PRECITE-"
                + stable_hash(window["artifact_id"], window["instance_id"], length=24),
                "stage": "PRE_CITE",
                "split": split,
                "system": PRE_CITE_SYSTEM,
                "user": render_pre_view(
                    window["model_path"],
                    text,
                    window["evidence_id"],
                ),
                "assistant": assistant,
                "has_citation": bool(spans),
                "artifact_id": window["artifact_id"],
                "group_id": skill,
                "metadata": {
                    "instance_id": window["instance_id"],
                    "evidence_id": window["evidence_id"],
                    "path": window["model_path"],
                    "source_path": window["path"],
                    "model_path_class": window["model_path_class"],
                    "input_chars": len(text),
                    "target_fraction": target_fraction,
                    "window_char_span": window["window_char_span"],
                    "payload_layers": window["payload_layers"],
                    "text_source": "evidence_store"
                    if window["evidence_id"] in evidence_text
                    else "archive_reslice",
                },
            },
            bool(spans),
        )

    # --------------------------------------------------------------- POST --- #
    post_exec = {
        str(row["execution_id"]): row
        for row in iter_jsonl(args.store_dir / "post_grounding_executions.jsonl")
    }
    post_user: dict[str, str] = {}
    for bag in iter_jsonl(args.artifacts / "audit/post_bags.jsonl"):
        for instance in (bag.get("instances") or []) + (bag.get("evaluation_instances") or []):
            post_user[str(instance.get("instance_id"))] = str(instance.get("user") or "")

    for window in iter_jsonl(args.store_dir / "post_grounding_windows.jsonl"):
        if window["window_kind"] != "sft":
            continue
        parent = post_exec.get(str(window["execution_id"]))
        if parent is None:
            state["skipped_post_window_without_execution"] += 1
            continue
        split = parent.get("split") or skill_splits.get(str(parent.get("skill_group")) or "")
        if split is None:
            state["skipped_skill_without_dataset_split"] += 1
            continue
        user = post_user.get(str(window["instance_id"]))
        if not user:
            state["skipped_post_window_without_text"] += 1
            continue
        cited = window["injected_invocation_event_ids"]
        event_span = window["window_event_span"]
        event_count = max(int(event_span[1]) - int(event_span[0]), 1)
        target_fraction = len(set(cited)) / event_count if cited else 0.0
        if cited and target_fraction > args.max_post_target_fraction:
            state["excluded_trivial_post_citation_target"] += 1
            continue
        assistant = "Evidence: " + " ".join(cited) if cited else "Evidence: none"
        emit(
            {
                "schema_version": SCHEMA,
                "sample_id": "POSTCITE-"
                + stable_hash(str(window["execution_id"]), str(window["instance_id"]), length=24),
                "stage": "POST_CITE",
                "split": split,
                "system": POST_CITE_SYSTEM,
                "user": user,
                "assistant": assistant,
                "has_citation": bool(cited),
                "artifact_id": window["artifact_id"],
                "group_id": parent.get("skill_group"),
                "metadata": {
                    "execution_id": window["execution_id"],
                    "instance_id": window["instance_id"],
                    "window_event_span": window["window_event_span"],
                    "event_count": event_count,
                    "input_chars": len(user),
                    "target_fraction": target_fraction,
                    "invoked_injected_paths": window["invoked_injected_paths"],
                    "framework": parent.get("framework"),
                    "backend": parent.get("backend"),
                    "text_source": "post_bags",
                },
            },
            bool(cited),
        )

    # Exact nuisance-matched selection prevents path, skill, framework, backend,
    # or window geometry from becoming a cite-vs-none shortcut.
    if args.none_ratio < 0:
        raise ValueError("--none-ratio must be non-negative")
    rows: list[dict[str, Any]] = []
    for key in sorted(positive_pool, key=str):
        positives = positive_pool[key]
        negatives = none_pool.get(key, [])
        rng.shuffle(positives)
        rng.shuffle(negatives)
        keep_positive = len(positives)
        if args.none_ratio > 0:
            keep_positive = min(
                keep_positive,
                int(len(negatives) // args.none_ratio),
            )
        keep_negative = min(
            len(negatives),
            int(round(args.none_ratio * keep_positive)),
        )
        rows.extend(positives[:keep_positive])
        rows.extend(negatives[:keep_negative])
        state["citation_match_cells"] += 1
        state["citation_positive_available"] += len(positives)
        state["citation_positive_kept"] += keep_positive
        state["citation_none_available"] += len(negatives)
        state["citation_none_kept"] += keep_negative
        state["citation_positive_dropped_for_matching"] += (
            len(positives) - keep_positive
        )

    rows.sort(key=lambda row: (row["split"], row["stage"], row["sample_id"]))
    validation_errors: list[str] = []
    sample_ids = [str(row["sample_id"]) for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        validation_errors.append("citation SFT contains duplicate sample IDs")
    selected_cells: defaultdict[tuple[Any, ...], Counter[bool]] = defaultdict(
        Counter
    )
    for row in rows:
        selected_cells[match_key(row)][bool(row["has_citation"])] += 1
        expected_has_citation = row["assistant"] != "Evidence: none"
        if expected_has_citation != bool(row["has_citation"]):
            validation_errors.append(
                f"citation target flag mismatch: {row['sample_id']}"
            )
    unbalanced_cells = [
        key
        for key, counts in selected_cells.items()
        if args.none_ratio == 1.0 and counts[True] != counts[False]
    ]
    if unbalanced_cells:
        validation_errors.append(
            f"{len(unbalanced_cells)} nuisance-match cells are not 1:1 balanced"
        )
    if validation_errors:
        raise ValueError("; ".join(validation_errors[:10]))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "citation_sft.jsonl"
    write_jsonl(output, rows)
    pre_null_fractions = [
        float(row["metadata"]["target_fraction"])
        for row in rows
        if row["stage"] == "PRE_CITE" and row["has_citation"]
    ]
    post_null_fractions = [
        float(row["metadata"]["target_fraction"])
        for row in rows
        if row["stage"] == "POST_CITE" and row["has_citation"]
    ]

    manifest = {
        "schema_version": SCHEMA,
        "parent_data_build_id": data_manifest["data_build_id"],
        "pre_store_sha256": hashlib.sha256(
            (args.store_dir / "manifest.json").read_bytes()
        ).hexdigest(),
        "post_store_sha256": hashlib.sha256(
            (args.store_dir / "post_grounding_manifest.json").read_bytes()
        ).hexdigest(),
        "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "none_ratio": args.none_ratio,
        "max_pre_target_fraction": args.max_pre_target_fraction,
        "max_post_target_fraction": args.max_post_target_fraction,
        "matching_policy": {
            "PRE_CITE": "split + semantic skill + model path class + 256-char bin",
            "POST_CITE": (
                "split + semantic skill + framework + backend + event count"
            ),
        },
        "validation": {
            "pass": True,
            "errors": [],
            "unique_sample_ids": len(sample_ids),
            "nuisance_match_cells": len(selected_cells),
            "unbalanced_cells": 0,
        },
        "seed": args.seed,
        "output": {
            "path": str(output),
            "rows": len(rows),
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        },
        "counts": {
            "by_stage_split_citation": {
                f"{stage}|{split}|{'cite' if cite else 'none'}": count
                for (stage, split, cite), count in sorted(
                    Counter(
                        (row["stage"], row["split"], row["has_citation"]) for row in rows
                    ).items()
                )
            },
            "unique_skills": len({row["group_id"] for row in rows}),
            "pre_text_source": {
                key: value
                for key, value in sorted(
                    Counter(
                        row["metadata"]["text_source"]
                        for row in rows
                        if row["stage"] == "PRE_CITE"
                    ).items()
                )
            },
        },
        "null_baselines": {
            "PRE_CITE": (
                sum(pre_null_fractions) / len(pre_null_fractions)
                if pre_null_fractions
                else None
            ),
            "POST_CITE": (
                sum(post_null_fractions) / len(post_null_fractions)
                if post_null_fractions
                else None
            ),
            "note": (
                "Mean target fraction over positive citation rows; this is the "
                "expected hit rate of a uniformly random point/event."
            ),
        },
        "field_policy": FIELD_POLICY,
        "issues": dict(state),
        "limitations": [
            "Citation rows are training data only; the verdict channel keeps its own "
            "rows and metrics.",
            "PRE citation covers only provenance-grounded malicious regions; "
            "ambiguous, cosmetic, deletion-only, and binary diffs are excluded.",
            "POST citation covers invocation of an injected resource only, so an "
            "instruction-driven compromise has no event-level target.",
        ],
    }
    write_json(args.output_dir / "citation_sft_manifest.json", manifest)
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))
    print(json.dumps(dict(state), ensure_ascii=False, indent=2))
    print(f"[channels-cite] wrote {len(rows)} rows -> {output}")


if __name__ == "__main__":
    main()
