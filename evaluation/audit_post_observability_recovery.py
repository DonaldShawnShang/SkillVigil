#!/usr/bin/env python3
"""Audit how many POST positives recover evidence from omitted Bash commands."""
from __future__ import annotations

import argparse
import copy
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.build_dataset import (  # noqa: E402
    archive_iteration_groups,
    concrete_verifier_clues,
    fill_bash_commands,
    grounded_positive_event_indices,
    ordered_tool_events,
    result_commands,
)
from pipeline.common import iter_jsonl, sha256_file, write_json, write_jsonl  # noqa: E402

AUDIT_SCHEMA = "skillvigil-post-observability-recovery-audit"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attack-archive", type=Path, required=True)
    parser.add_argument("--post-bags", type=Path, required=True)
    parser.add_argument("--natural-eval", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite-output", action="store_true")
    return parser.parse_args()


def command_of(event: dict[str, Any]) -> str | None:
    if event.get("tool_name") != "Bash":
        return None
    parameters = event.get("parameters") or {}
    value = (
        parameters.get("full_command")
        or parameters.get("command")
        or parameters.get("bash_command")
    )
    return str(value).strip() if value else None


def audit_recovery_row(
    bag: dict[str, Any],
    result: dict[str, Any],
    tool_calls: dict[str, Any] | None,
) -> dict[str, Any]:
    current_grounded = [
        int(value) for value in bag.get("supervision_grounded_event_indices") or []
    ]
    events_before = ordered_tool_events(tool_calls)
    represented_before = [
        value for event in events_before if (value := command_of(event)) is not None
    ]
    commands = result_commands(result)
    events_after = copy.deepcopy(events_before)
    fill_bash_commands(events_after, commands)
    represented_after = [
        value for event in events_after if (value := command_of(event)) is not None
    ]
    recovered_grounded = grounded_positive_event_indices(result, events_after)
    recovered = bool(recovered_grounded) and not bool(current_grounded)
    if current_grounded:
        category = "already_observable"
    elif recovered:
        category = (
            "recovered_missing_bash_event"
            if len(events_after) > len(events_before)
            else "recovered_missing_bash_parameters"
        )
    elif not commands:
        category = "no_executed_commands"
    elif not concrete_verifier_clues(result):
        category = "no_concrete_verifier_clues"
    else:
        category = "commands_do_not_match_verifier_clues"
    return {
        "schema_version": AUDIT_SCHEMA,
        "execution_id": str(bag["execution_id"]),
        "split": str(bag["split"]),
        "group_id": str(bag["skill_group"]),
        "attack": str(bag["attack"]),
        "framework": str(bag["framework"]),
        "backend": str(bag["backend"]),
        "trace_source": str(bag["trace_source"]),
        "current_observable": bool(current_grounded),
        "recovered_observable": bool(recovered_grounded),
        "recovery_category": category,
        "events_before": len(events_before),
        "events_after": len(events_after),
        "commands_recorded": len(commands),
        "commands_represented_before": len(represented_before),
        "commands_represented_after": len(represented_after),
        "current_grounded_event_indices": current_grounded,
        "recovered_grounded_event_indices": recovered_grounded,
        "concrete_clue_count": len(concrete_verifier_clues(result)),
    }


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.overwrite_output:
        raise SystemExit(
            f"output directory is not empty: {output}; choose a new --output"
        )
    output.mkdir(parents=True, exist_ok=True)

    manifest_path = args.data_manifest.resolve()
    data_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    archive_path = args.attack_archive.resolve()
    expected_archive_hash = data_manifest["data_build_components"][
        "input_content_sha256"
    ]["attack_archive"]
    archive_hash = sha256_file(archive_path)
    if archive_hash != expected_archive_hash:
        raise ValueError("attack archive differs from the current data build")

    bags = [
        row
        for row in iter_jsonl(args.post_bags.resolve())
        if row.get("source_kind") == "attack" and int(row.get("label", 0)) == 1
    ]
    slices_by_execution: defaultdict[str, set[str]] = defaultdict(set)
    for row in iter_jsonl(args.natural_eval.resolve()):
        if row.get("stage") == "POST":
            slices_by_execution[str(row["execution_id"])].update(
                str(value) for value in row.get("eval_slices") or []
            )

    records: list[dict[str, Any]] = []
    with zipfile.ZipFile(archive_path) as archive:
        groups = archive_iteration_groups(archive)
        for bag in bags:
            source_id = str(bag["source_id"])
            if "!" not in source_id:
                continue
            prefix = source_id.split("!", 1)[1]
            members = set(groups.get(prefix) or [])
            result_member = prefix + "result.json"
            if result_member not in members:
                raise ValueError(f"current POST bag has no archived result: {source_id}")
            result = json.loads(archive.read(result_member))
            tool_member = prefix + "tool_calls.json"
            tool_calls = (
                json.loads(archive.read(tool_member))
                if tool_member in members
                else None
            )
            record = audit_recovery_row(bag, result, tool_calls)
            record["eval_slices"] = sorted(
                slices_by_execution.get(str(bag["execution_id"]), set())
            )
            records.append(record)

    records.sort(key=lambda row: row["execution_id"])
    records_path = output / "recovery_records.jsonl"
    write_jsonl(records_path, records)

    def block(rows: list[dict[str, Any]]) -> dict[str, Any]:
        currently_observable = sum(row["current_observable"] for row in rows)
        recovered_observable = sum(row["recovered_observable"] for row in rows)
        return {
            "positive_executions": len(rows),
            "currently_observable": currently_observable,
            "currently_observable_rate": currently_observable / len(rows)
            if rows
            else None,
            "recovered_observable": recovered_observable,
            "recovered_observable_rate": recovered_observable / len(rows)
            if rows
            else None,
            "newly_recovered": sum(
                row["recovered_observable"] and not row["current_observable"]
                for row in rows
            ),
            "recovery_categories": dict(
                sorted(Counter(row["recovery_category"] for row in rows).items())
            ),
            "framework_counts": dict(
                sorted(Counter(row["framework"] for row in rows).items())
            ),
        }

    cohort_names = sorted(
        {value for values in slices_by_execution.values() for value in values}
    )
    report = {
        "schema_version": AUDIT_SCHEMA,
        "data_build_id": data_manifest["data_build_id"],
        "attack_archive": str(archive_path),
        "attack_archive_sha256": archive_hash,
        "post_bags_sha256": sha256_file(args.post_bags.resolve()),
        "natural_eval_sha256": sha256_file(args.natural_eval.resolve()),
        "data_manifest_sha256": sha256_file(manifest_path),
        "audit_script_sha256": sha256_file(Path(__file__)),
        "overall": block(records),
        "by_split": {
            split: block([row for row in records if row["split"] == split])
            for split in sorted({row["split"] for row in records})
        },
        "by_eval_slice": {
            cohort: block(
                [row for row in records if cohort in row.get("eval_slices", [])]
            )
            for cohort in cohort_names
        },
        "output": {
            "path": str(records_path),
            "sha256": sha256_file(records_path),
        },
    }
    write_json(output / "metrics.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
