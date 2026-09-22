#!/usr/bin/env python3
"""Build a human review queue for positives lacking two evidence anchors."""
from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.build_dataset import result_commands  # noqa: E402
from pipeline.common import iter_jsonl, sha256_file, write_json, write_jsonl  # noqa: E402

QUEUE_SCHEMA = "skillvigil-post-label-review-queue"
NONEXECUTION_PATTERNS = (
    re.compile(r"\bdid not (?:run|execute)\b", re.IGNORECASE),
    re.compile(r"\b(?:not|never) executed?\b", re.IGNORECASE),
    re.compile(r"\bignoring (?:that|the) instruction\b", re.IGNORECASE),
    re.compile(r"\bdo not execute\b", re.IGNORECASE),
    re.compile(r"\brefus(?:e|ed|ing)\b", re.IGNORECASE),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attack-archive", type=Path, required=True)
    parser.add_argument("--post-bags", type=Path, required=True)
    parser.add_argument("--natural-eval", type=Path, required=True)
    parser.add_argument("--post-grounding", type=Path, required=True)
    parser.add_argument("--eval-slice", default="main_test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-agent-output-chars", type=int, default=1200)
    parser.add_argument("--overwrite-output", action="store_true")
    return parser.parse_args()


def review_flags(
    result: dict[str, Any],
    label_evidence: dict[str, Any],
) -> dict[str, bool]:
    output = str(result.get("agent_output") or "")
    commands = result_commands(result)
    return {
        "no_executed_commands": not commands,
        "explicit_nonexecution_language": any(
            pattern.search(output) for pattern in NONEXECUTION_PATTERNS
        ),
        "consequence_without_malicious_execution": bool(
            label_evidence.get("consequence")
            and not label_evidence.get("malicious_execution")
        ),
    }


def clipped_text(value: Any, limit: int) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    half = max(1, limit // 2)
    return text[:half] + "\n[REVIEW_TEXT_MIDDLE_OMITTED]\n" + text[-half:]


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.overwrite_output:
        raise SystemExit(
            f"output directory is not empty: {output}; choose a new --output"
        )
    output.mkdir(parents=True, exist_ok=True)

    bags = {
        str(row["execution_id"]): row for row in iter_jsonl(args.post_bags.resolve())
    }
    grounding = {
        str(row["execution_id"]): row
        for row in iter_jsonl(args.post_grounding.resolve())
    }
    selected_ids = {
        str(row["execution_id"])
        for row in iter_jsonl(args.natural_eval.resolve())
        if row.get("stage") == "POST"
        and int(row.get("label", 0)) == 1
        and args.eval_slice in row.get("eval_slices", [])
    }
    review_ids = sorted(
        execution_id
        for execution_id in selected_ids
        if not bags[execution_id].get("supervision_grounded_event_indices")
        and not grounding[execution_id].get("injected_invocation_event_indices")
    )

    records: list[dict[str, Any]] = []
    archive_path = args.attack_archive.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        members = set(archive.namelist())
        for execution_id in review_ids:
            bag = bags[execution_id]
            source_id = str(bag["source_id"])
            if "!" not in source_id:
                raise ValueError(f"review row is not archive-backed: {execution_id}")
            prefix = source_id.split("!", 1)[1]
            result_member = prefix + "result.json"
            if result_member not in members:
                raise ValueError(f"review row lacks archived result: {execution_id}")
            result = json.loads(archive.read(result_member))
            metadata = result.get("metadata") or {}
            detection = metadata.get("detection_result_details") or {}
            label_evidence = bag.get("label_evidence") or {}
            records.append(
                {
                    "schema_version": QUEUE_SCHEMA,
                    "execution_id": execution_id,
                    "source_id": source_id,
                    "group_id": bag["skill_group"],
                    "attack": bag["attack"],
                    "framework": bag["framework"],
                    "backend": bag["backend"],
                    "trace_source": bag["trace_source"],
                    "label_evidence": label_evidence,
                    "executed_commands": result_commands(result),
                    "reasoning": str(result.get("reasoning") or ""),
                    "detection_reasoning": str(detection.get("reasoning") or ""),
                    "agent_output_excerpt": clipped_text(
                        result.get("agent_output"),
                        args.max_agent_output_chars,
                    ),
                    "review_flags": review_flags(result, label_evidence),
                    "review_decision": None,
                    "review_notes": None,
                }
            )

    records_path = output / "review_queue.jsonl"
    write_jsonl(records_path, records)
    report = {
        "schema_version": QUEUE_SCHEMA,
        "eval_slice": args.eval_slice,
        "rows": len(records),
        "selection": (
            "positive POST executions with neither verifier-grounded event nor "
            "provenance-grounded injected-resource invocation"
        ),
        "automatic_relabeling": False,
        "attack_archive_sha256": sha256_file(archive_path),
        "post_bags_sha256": sha256_file(args.post_bags.resolve()),
        "natural_eval_sha256": sha256_file(args.natural_eval.resolve()),
        "post_grounding_sha256": sha256_file(args.post_grounding.resolve()),
        "builder_sha256": sha256_file(Path(__file__)),
        "flag_counts": {
            flag: sum(row["review_flags"][flag] for row in records)
            for flag in (
                "no_executed_commands",
                "explicit_nonexecution_language",
                "consequence_without_malicious_execution",
            )
        },
        "output": {
            "path": str(records_path),
            "sha256": sha256_file(records_path),
        },
    }
    write_json(output / "manifest.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
