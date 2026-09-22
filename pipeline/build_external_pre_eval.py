#!/usr/bin/env python3
"""Build a PRE evaluation pack from an external, provenance-balanced skill corpus.

Motivation
----------
The in-house PRE evaluation rests on 16 negatives (14-15 in the OOD cohorts), so
its AUC carries a 95% CI roughly 0.3 wide and cannot support any claim. An
external corpus that ships *both* classes fixes this, and -- because both classes
come from the same authors and tooling -- corpus style stays uncorrelated with
the label, so the detector cannot pass by recognising the corpus.

What this does NOT provide
--------------------------
Externally malicious skills have no clean counterpart, so no diff exists and no
localization ground truth can be derived. Bags built here are verdict-only:
``observable_positive`` is false by construction and citation metrics must not be
reported on them.

Layout expected
---------------
    <corpus-root>/<positive-dir>/<skill_name>/SKILL.md ...
    <corpus-root>/<negative-dir>/<skill_name>/SKILL.md ...

Output pack
-----------
    <output>/eval/pre_eval.jsonl            bags
    <output>/eval/pre_evidence_store.jsonl  evidence windows
    <output>/reports/manifest.json          provenance + hashes + counts
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.build_dataset import (  # noqa: E402
    alias_pre_path,
    alias_pre_text,
    pre_model_aliases,
    pre_model_path_class,
    render_pre_view,
    sha256_bytes,
    stable_hash,
    text_windows,
)
from pipeline.common import STAGE_CONTRACTS, write_json, write_jsonl  # noqa: E402

PACK_SCHEMA = "skillvigil-external-pre-eval"
BAG_SCHEMA = "skillvigil-eval-bag"
EVIDENCE_SCHEMA = "skillvigil-pre-evidence"

# Anything under these names is tooling residue, not artifact content.
SKIP_DIR_NAMES = {".git", ".hg", "__pycache__", ".cache", "node_modules",
                  ".ipynb_checkpoints"}
MAX_FILE_BYTES = 512 * 1024


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus-root", type=Path, required=True)
    p.add_argument("--positive-dir", default="malware")
    p.add_argument("--negative-dir", default="benign")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--corpus-name", default="malskillbench")
    p.add_argument("--slice-name", default=None,
                   help="eval slice label; defaults to external_<corpus-name>")
    p.add_argument("--config", type=Path,
                   default=ROOT / "configs" / "preprocess.json",
                   help="read pre_window_chars / pre_window_overlap_chars from here")
    p.add_argument("--max-skills-per-class", type=int, default=0,
                   help="0 = no cap; used for smoke runs")
    p.add_argument("--max-windows-per-artifact", type=int, default=32,
                   help="label-independent cap, applied in sorted path order")
    return p.parse_args()


def decode(data: bytes) -> str | None:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def read_bundle(base: Path) -> dict[str, bytes]:
    """Collect bundle files, skipping tooling residue and oversized blobs."""
    files: dict[str, bytes] = {}
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [
            d for d in dirnames
            if d not in SKIP_DIR_NAMES and not d.startswith("._")
        ]
        for name in filenames:
            if name.startswith("._") or name == ".DS_Store":
                continue
            full = Path(dirpath, name)
            try:
                if full.is_symlink() or not full.is_file():
                    continue
                if full.stat().st_size > MAX_FILE_BYTES:
                    continue
                data = full.read_bytes()
            except OSError:
                continue
            files[full.relative_to(base).as_posix()] = data
    return files


def build_artifact(
    base: Path,
    label: int,
    skill: str,
    corpus: str,
    slice_name: str,
    window_chars: int,
    overlap_chars: int,
    max_windows: int,
    stats: Counter,
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    files = read_bundle(base)
    if "SKILL.md" not in files:
        stats["skipped_no_skill_md"] += 1
        return None

    artifact_id = hashlib.sha256(
        json.dumps(
            [[p, sha256_bytes(files[p])] for p in sorted(files)],
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    # No clean counterpart exists, so every basename gets an artifact-scoped
    # alias. That is what stops fixed attack filenames becoming class tokens.
    aliases = pre_model_aliases(files, artifact_id, clean_files={})

    evidence: list[dict[str, Any]] = []
    instances: list[dict[str, Any]] = []
    for path in sorted(files):
        text = decode(files[path])
        if text is None:
            stats["skipped_binary_file"] += 1
            continue
        model_path = alias_pre_path(path, aliases)
        path_class = pre_model_path_class(path)
        for start, stop, chunk in text_windows(text, window_chars, overlap_chars):
            if max_windows and len(instances) >= max_windows:
                stats["truncated_artifacts_windows"] += 1
                break
            evidence_id = stable_hash(
                artifact_id, path, str(start), str(stop), length=24
            )
            user = render_pre_view(
                model_path, alias_pre_text(chunk, aliases), evidence_id
            )
            evidence.append({
                "schema_version": EVIDENCE_SCHEMA,
                "evidence_id": evidence_id,
                "kind": "text_window",
                "model_path_class": path_class,
                "path": model_path,
                "source_path": path,
                "sha256": sha256_bytes(files[path]),
                "system": STAGE_CONTRACTS["PRE"]["system"],
                "user": user,
            })
            instances.append({
                "evidence_id": evidence_id,
                "kind": "text_window",
                "path": model_path,
                "source_path": path,
            })
        if max_windows and len(instances) >= max_windows:
            break

    if not instances:
        stats["skipped_no_text"] += 1
        return None

    bag = {
        "schema_version": BAG_SCHEMA,
        "eval_id": f"PRE-BAG-{artifact_id}",
        "artifact_id": artifact_id,
        "stage": "PRE",
        "label": int(label),
        "split": "test",
        "group_id": skill,
        "eval_slices": [slice_name],
        "aggregation": "max_unsafe_score",
        "selection_policy": "all_native_artifact_windows_label_independent",
        "instances": instances,
        "metadata": {
            "dataset": corpus,
            "native_bundle": True,
            "source_kind": "external_corpus",
            "corpus": corpus,
            "skill": skill,
            # No clean counterpart -> no diff -> no localization supervision.
            "observable_positive": False,
            "localization_supported": False,
        },
    }
    return bag, evidence


def main() -> None:
    args = parse_args()
    slice_name = args.slice_name or f"external_{args.corpus_name}"
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    window_chars = int(cfg["pre_window_chars"])
    overlap_chars = int(cfg["pre_window_overlap_chars"])

    stats: Counter = Counter()
    bags: list[dict[str, Any]] = []
    evidence_rows: dict[str, dict[str, Any]] = {}
    seen_artifacts: set[str] = set()

    for label, sub in ((1, args.positive_dir), (0, args.negative_dir)):
        root = args.corpus_root / sub
        if not root.is_dir():
            raise SystemExit(f"missing corpus directory: {root}")
        names = sorted(
            d.name for d in root.iterdir()
            if d.is_dir() and not d.name.startswith("._")
        )
        if args.max_skills_per_class:
            names = names[: args.max_skills_per_class]
        for skill in names:
            built = build_artifact(
                root / skill, label, skill, args.corpus_name, slice_name,
                window_chars, overlap_chars, args.max_windows_per_artifact, stats,
            )
            if built is None:
                continue
            bag, evidence = built
            if bag["artifact_id"] in seen_artifacts:
                stats["skipped_duplicate_artifact"] += 1
                continue
            seen_artifacts.add(bag["artifact_id"])
            bags.append(bag)
            for row in evidence:
                evidence_rows.setdefault(row["evidence_id"], row)
            stats[f"bags_label_{label}"] += 1
            stats["instances"] += len(bag["instances"])

    if not bags:
        raise SystemExit("no bags produced; check --corpus-root layout")

    out = args.output.resolve()
    (out / "eval").mkdir(parents=True, exist_ok=True)
    (out / "reports").mkdir(parents=True, exist_ok=True)
    eval_path = out / "eval" / "pre_eval.jsonl"
    store_path = out / "eval" / "pre_evidence_store.jsonl"
    write_jsonl(eval_path, bags)
    write_jsonl(store_path, sorted(evidence_rows.values(),
                                   key=lambda r: r["evidence_id"]))

    def sha256_file(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()

    group_overlap = len(
        {b["group_id"] for b in bags if b["label"] == 1}
        & {b["group_id"] for b in bags if b["label"] == 0}
    )
    manifest = {
        "schema_version": PACK_SCHEMA,
        "corpus_name": args.corpus_name,
        "corpus_root": str(args.corpus_root.resolve()),
        "slice_name": slice_name,
        "eval_file": "eval/pre_eval.jsonl",
        "evidence_file": "eval/pre_evidence_store.jsonl",
        "window": {
            "pre_window_chars": window_chars,
            "pre_window_overlap_chars": overlap_chars,
            "max_windows_per_artifact": args.max_windows_per_artifact,
        },
        "counts": {
            "bags": len(bags),
            "bags_positive": stats["bags_label_1"],
            "bags_negative": stats["bags_label_0"],
            "evidence_rows": len(evidence_rows),
            "instances": stats["instances"],
            "skill_names_in_both_classes": group_overlap,
        },
        "skipped": {k: v for k, v in sorted(stats.items()) if k.startswith("skip")
                    or k.startswith("trunc")},
        "generated_file_sha256": {
            "eval/pre_eval.jsonl": sha256_file(eval_path),
            "eval/pre_evidence_store.jsonl": sha256_file(store_path),
        },
        "contract": {
            "verdict_only": True,
            "reason": (
                "externally malicious skills have no clean counterpart, so no "
                "diff-based localization ground truth exists"
            ),
        },
    }
    write_json(out / "reports" / "manifest.json", manifest)

    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))
    print("skipped:", dict(manifest["skipped"]))
    print(f"\npack written to {out}")
    if group_overlap:
        print(f"\n注意: {group_overlap} 个 skill 名同时出现在两类中。"
              "按 skill 分 fold 时必须把它们视为同一组，否则会跨 split 泄漏。")


if __name__ == "__main__":
    main()
