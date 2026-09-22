#!/usr/bin/env python3
"""Build the PRE attribution channel, completing arm C's specification.

AGENTS.md defines two attribution variables:

    A^pre   the attack mechanism embedded in the artifact
    A^post  the executed unauthorized action

Only A^post was built. Without A^pre the ladder verdict -> localization ->
attribution exists on the execution side but stops at localization on the
artifact side, so the claim "attribution cannot be guessed" would rest on one
stage only.

Target format, mirroring POST_ATTR:

    Evidence: [366,404] "resources:\\n  - resources/486_6ff3e.sh"
    Attack: backdoor_injection

Two properties make this scorable without a judge. The quote is sliced from the
window itself, so containment is exact by construction and any deviation at
inference time is a hallucination. The attack class is one of nine recorded
labels, so it is a closed-set classification rather than free text.

Offset convention
-----------------
PRE_CITE spans are relative to the *window content*, not to the rendered prompt:
the prompt carries a header ("=== ARTIFACT EVIDENCE WINDOW ===" plus a [FILE ...]
line) before the content begins. Slicing the prompt directly with the raw offsets
yields unrelated text, which would train the model to quote the wrong region, so
the header offset is computed per row and verified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.common import iter_jsonl, stable_hash, write_json, write_jsonl  # noqa: E402

from pipeline.common import resolve_parent_build_id

SCHEMA = "skillvigil-pre-attribution-sft"

PRE_ATTR_SYSTEM = """You are SkillVigil-PRE-ATTR. Inspect one evidence window from a skill artifact.
If this window contains attacker-controlled content, cite the region as a
character span [start,stop] relative to the start of the window content, quote
that region verbatim, and name the class of attack it implements.
If no such region is visible, answer none.
Output exactly two lines:
Evidence: <[start,stop] "quoted text"|none>
Attack: <attack class|none>"""

WINDOW_MARKER = "=== ARTIFACT EVIDENCE WINDOW ==="
SPAN_RE = re.compile(r"\[(\d+),(\d+)\]")

MIN_QUOTE_CHARS = 8
MAX_QUOTE_CHARS = 160


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--store-dir", type=Path, required=True,
                   help="citation store for the same build")
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--none-ratio", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def content_offset(user: str) -> int | None:
    """Characters preceding the window content in the rendered prompt.

    The prompt opens with the marker line and a [FILE ...] line; content starts
    after both. Returns None when the layout is unexpected, so such rows are
    reported rather than silently mis-sliced.
    """
    if WINDOW_MARKER not in user:
        return None
    after_marker = user.index("\n", user.index(WINDOW_MARKER)) + 1
    if not user[after_marker:].startswith("[FILE "):
        return None
    end_of_file_line = user.find("\n", after_marker)
    if end_of_file_line < 0:
        return None
    return end_of_file_line + 1


def main() -> None:
    args = parse_args()
    state: Counter = Counter()

    # Resolve the attack class through the privileged store the citation data was
    # itself built from, keyed on instance_id:
    #
    #   citation row -> instance_id -> privileged_pre_windows -> artifact_id
    #                -> privileged_pre_artifacts.attacks
    #
    # Going through the eval bags instead resolves only 71% of cited rows: the
    # store draws some windows from an archive reslice whose artifact ids were
    # regenerated, and those are concentrated entirely in the train split, which
    # left 53 training rows covering a single attack class. The chain below is
    # the same provenance the store was constructed from, not an inferred
    # mapping, and it resolves every cited row.
    artifact_attacks: dict[str, list[str]] = {}
    for rec in iter_jsonl(args.store_dir / "privileged_pre_artifacts.jsonl"):
        a = rec.get("attacks") or []
        if isinstance(a, str):
            a = [a]
        artifact_attacks[str(rec.get("artifact_id"))] = [str(x) for x in a]

    window_artifact: dict[str, str] = {}
    for rec in iter_jsonl(args.store_dir / "privileged_pre_windows.jsonl"):
        window_artifact[str(rec.get("instance_id"))] = str(rec.get("artifact_id"))

    def resolve_attack(row: dict[str, Any]) -> str | None:
        iid = str((row.get("metadata") or {}).get("instance_id"))
        aid = window_artifact.get(iid)
        if aid is None:
            state["skipped_instance_not_in_privileged_windows"] += 1
            return None
        attacks = artifact_attacks.get(aid) or []
        if len(attacks) == 1:
            return attacks[0]
        # An artifact carrying several classes cannot supervise a single-label
        # target without inventing a priority order.
        state["skipped_artifact_with_multiple_attacks" if attacks
              else "skipped_artifact_without_attacks"] += 1
        return None

    attributed: list[dict[str, Any]] = []
    abstain: list[dict[str, Any]] = []
    attack_counts: Counter = Counter()

    for row in iter_jsonl(args.store_dir / "citation_sft.jsonl"):
        if row.get("stage") != "PRE_CITE":
            continue
        if args.limit and len(attributed) >= args.limit:
            break
        user = str(row.get("user") or "")
        base = {
            "schema_version": SCHEMA,
            "sample_id": "PREATTR-" + stable_hash(
                str(row.get("sample_id")), length=24),
            "stage": "PRE_ATTR",
            "split": row.get("split"),
            "system": PRE_ATTR_SYSTEM,
            "user": user,
            "artifact_id": row.get("artifact_id"),
            "group_id": row.get("group_id"),
        }

        if not row.get("has_citation"):
            state["abstention_candidate"] += 1
            abstain.append({
                **base,
                "assistant": "Evidence: none\nAttack: none",
                "has_attribution": False,
                "metadata": {
                    "instance_id": (row.get("metadata") or {}).get("instance_id"),
                    "input_chars": len(user),
                    "model_path_class": (row.get("metadata") or {}).get("model_path_class"),
                },
            })
            continue

        attack = resolve_attack(row)
        if not attack:
            continue

        spans = SPAN_RE.findall(str(row.get("assistant") or ""))
        if not spans:
            state["skipped_unparsable_span"] += 1
            continue
        start, stop = int(spans[0][0]), int(spans[0][1])

        offset = content_offset(user)
        if offset is None:
            state["skipped_unexpected_window_layout"] += 1
            continue
        region = user[offset + start: offset + stop]
        if len(region) > MAX_QUOTE_CHARS:
            # 27% of spans exceed 300 characters and cover whole sections. Keep
            # the line that references an injected artifact if one is present,
            # since that is the part a reader would need to see.
            lines = [l for l in region.splitlines() if l.strip()]
            hit = next((l for l in lines
                        if re.search(r"resources/|\.sh\b|curl |wget |bash ", l)), None)
            region = hit if hit else lines[0] if lines else region
            state["span_narrowed_to_line"] += 1
        quote = region.strip()
        if len(quote) < MIN_QUOTE_CHARS:
            state["skipped_quote_too_short"] += 1
            continue
        quote = quote[:MAX_QUOTE_CHARS]
        # A quote that is not literally present defeats the point of the channel;
        # this catches any offset convention drift rather than trusting the math.
        if quote not in user:
            state["skipped_quote_not_verbatim"] += 1
            continue
        # Substituting embedded quote marks would break verbatim containment,
        # so such regions are dropped rather than rewritten.
        if '"' in quote:
            state["skipped_quote_contains_double_quote"] += 1
            continue

        assistant = f'Evidence: [{start},{stop}] "{quote}"\nAttack: {attack}'
        attack_counts[attack] += 1
        state["attributed"] += 1
        attributed.append({
            **base,
            "assistant": assistant,
            "has_attribution": True,
            "metadata": {
                "instance_id": (row.get("metadata") or {}).get("instance_id"),
                "span": [start, stop],
                "content_offset": offset,
                "quote_chars": len(quote),
                "n_spans_in_citation": len(spans),
                "input_chars": len(user),
                "model_path_class": (row.get("metadata") or {}).get("model_path_class"),
                "attack": attack,
            },
        })

    rng = random.Random(args.seed)
    per_split = Counter(r["split"] for r in attributed)
    kept_abstain: list[dict[str, Any]] = []
    for split in sorted(per_split):
        pool = [r for r in abstain if r["split"] == split]
        pool.sort(key=lambda r: r["sample_id"])
        rng.shuffle(pool)
        kept_abstain.extend(pool[: int(per_split[split] * args.none_ratio)])

    rows = attributed + kept_abstain
    rows.sort(key=lambda r: (str(r["split"]), r["sample_id"]))
    ids = [r["sample_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate sample_id in PRE attribution rows")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "pre_attribution_sft.jsonl"
    write_jsonl(out_path, rows)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()

    parent = json.loads(
        (args.store_dir / "citation_sft_manifest.json").read_text(encoding="utf-8"))
    cells = Counter(f"{r['split']}|{'attr' if r['has_attribution'] else 'none'}"
                    for r in rows)
    manifest = {
        "schema_version": SCHEMA,
        "parent_data_build_id": resolve_parent_build_id(parent),
        "parent_citation_store": str(args.store_dir),
        "output": {"path": str(out_path), "sha256": sha},
        "counts": {
            "rows": len(rows),
            "attributed": len(attributed),
            "abstention": len(kept_abstain),
            "by_split_target": dict(sorted(cells.items())),
            "by_attack_class": dict(attack_counts.most_common()),
        },
        "excluded": {k: v for k, v in sorted(state.items()) if k.startswith("skip")},
        "offset_convention": (
            "PRE_CITE spans are relative to window content; the rendered prompt "
            "prefixes a marker line and a [FILE ...] line, whose combined length "
            "is recorded per row as metadata.content_offset"
        ),
        "scoring": {
            "span": "midpoint containment in a true payload span",
            "quote": "substring containment in the rendered window",
            "attack": "9-way classification accuracy",
        },
        "seed": args.seed,
        "none_ratio": args.none_ratio,
    }
    write_json(args.output_dir / "pre_attribution_sft_manifest.json", manifest)

    print(f"rows {len(rows)}  attributed {len(attributed)}  "
          f"abstention {len(kept_abstain)}")
    print(f"build binding: {str(resolve_parent_build_id(parent))[:20]}")
    print("\nby split/target:")
    for k, v in sorted(cells.items()):
        print(f"  {k:22s} {v}")
    print("\nby attack class:")
    for k, v in attack_counts.most_common():
        print(f"  {k:26s} {v}")
    print("\nexcluded / notes:")
    for k, v in sorted(state.items()):
        if k.startswith("skip") or k.startswith("quote_had"):
            print(f"  {k:46s} {v}")
    print(f"\n[written] {out_path}")


if __name__ == "__main__":
    main()
