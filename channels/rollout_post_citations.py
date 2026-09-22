#!/usr/bin/env python3
"""Generate label-blind POST citation rollouts on public verdict windows.

This program deliberately never reads citation targets, privileged grounding
stores, or POST labels. It applies a frozen citation-capable checkpoint to the
model-visible inputs in ``eval/natural_eval.jsonl`` and writes a sanitized
selector pack for downstream mechanism diagnostics.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from channels.build_citation_sft import POST_CITE_SYSTEM  # noqa: E402
from pipeline.common import (  # noqa: E402
    iter_jsonl,
    render_generation_prompt,
    sha256_file,
    verify_preflight_artifacts,
    write_json,
    write_jsonl,
)

EVENT_RE = re.compile(r"\bE\d{5}\b")
EVENT_BLOCK_RE = re.compile(r'^\[EVENT id="(E\d{5})"', re.MULTILINE)
ROLLOUT_SCHEMA = "skillvigil-post-citation-rollout"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument(
        "--base",
        type=Path,
        default=ROOT / "models/Qwen3-1.7B",
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=ROOT / "artifacts",
    )
    parser.add_argument("--eval-slice", default="main_calibration")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--overwrite-output", action="store_true")
    return parser.parse_args()


def flatten_public_eval_instances(
    bags: list[dict[str, Any]],
    eval_slice: str,
) -> list[dict[str, Any]]:
    """Select inputs without consulting a bag label or privileged field."""
    unique: dict[str, dict[str, Any]] = {}
    for bag in bags:
        if bag.get("stage") != "POST" or eval_slice not in bag.get("eval_slices", []):
            continue
        for instance in bag.get("instances") or []:
            instance_id = str(instance["instance_id"])
            row = {
                "instance_id": instance_id,
                "eval_id": str(bag["eval_id"]),
                "execution_id": str(bag["execution_id"]),
                "group_id": str(bag["group_id"]),
                "split": str(bag["split"]),
                "eval_slices": sorted(str(value) for value in bag["eval_slices"]),
                "user": str(instance["user"]),
            }
            previous = unique.get(instance_id)
            if previous is not None and previous != row:
                raise ValueError(f"conflicting public instance: {instance_id}")
            unique[instance_id] = row
    if not unique:
        raise ValueError(f"no public POST instances matched eval slice {eval_slice!r}")
    return [unique[key] for key in sorted(unique)]


def parse_rollout(user: str, completion: str) -> dict[str, Any]:
    line = completion.strip().splitlines()[0].strip() if completion.strip() else ""
    visible_ids = list(dict.fromkeys(EVENT_BLOCK_RE.findall(user)))
    visible = set(visible_ids)
    if not line.startswith("Evidence:"):
        return {
            "predicted_event_ids": [],
            "missing_event_ids": [],
            "said_none": False,
            "format_valid": False,
            "visible_event_ids": visible_ids,
        }
    body = line[len("Evidence:") :].strip()
    if body == "none":
        return {
            "predicted_event_ids": [],
            "missing_event_ids": [],
            "said_none": True,
            "format_valid": True,
            "visible_event_ids": visible_ids,
        }
    predicted = list(dict.fromkeys(EVENT_RE.findall(body)))
    missing = [event_id for event_id in predicted if event_id not in visible]
    return {
        "predicted_event_ids": [
            event_id for event_id in predicted if event_id in visible
        ],
        "missing_event_ids": missing,
        "said_none": False,
        "format_valid": bool(predicted) and not missing,
        "visible_event_ids": visible_ids,
    }


def adapter_weights(checkpoint: Path) -> Path:
    for name in ("adapter_model.safetensors", "adapter_model.bin"):
        path = checkpoint / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"adapter weights are missing: {checkpoint}")


def checkpoint_run_config(checkpoint: Path) -> Path:
    for path in (checkpoint / "run_config.json", checkpoint.parent / "run_config.json"):
        if path.is_file():
            return path
    raise FileNotFoundError(f"checkpoint run_config.json is missing: {checkpoint}")


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.overwrite_output:
        raise SystemExit(
            f"output directory is not empty: {output}; choose a new --output"
        )
    output.mkdir(parents=True, exist_ok=True)

    artifacts = args.artifacts.resolve()
    data_manifest = verify_preflight_artifacts(artifacts)
    data_build_id = str(data_manifest["data_build_id"])
    source_path = artifacts / "eval/natural_eval.jsonl"
    inputs = flatten_public_eval_instances(
        list(iter_jsonl(source_path)),
        args.eval_slice,
    )

    checkpoint = args.ckpt.resolve()
    run_config_path = checkpoint_run_config(checkpoint)
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    if run_config.get("data_build_id") != data_build_id:
        raise ValueError("localizer checkpoint belongs to a different data build")
    weights = adapter_weights(checkpoint)
    base = args.base.resolve()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    base_model = AutoModelForCausalLM.from_pretrained(
        base,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, checkpoint)
    model.eval()

    records: list[dict[str, Any]] = []
    for offset in range(0, len(inputs), args.batch_size):
        batch = inputs[offset : offset + args.batch_size]
        prompts = [
            render_generation_prompt(tokenizer, POST_CITE_SYSTEM, row["user"])
            for row in batch
        ]
        tokenized = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_length - args.max_new_tokens,
            add_special_tokens=False,
        ).to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **tokenized,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        for index, row in enumerate(batch):
            completion = tokenizer.decode(
                generated[index][tokenized["input_ids"].shape[1] :],
                skip_special_tokens=True,
            ).strip()
            parsed = parse_rollout(row["user"], completion)
            records.append(
                {
                    "schema_version": ROLLOUT_SCHEMA,
                    **row,
                    "completion": completion[:200],
                    **parsed,
                    "input_chars": len(row["user"]),
                }
            )
        done = min(offset + args.batch_size, len(inputs))
        if done % 160 < args.batch_size or done == len(inputs):
            print(f"[post-citation-rollout] {done}/{len(inputs)}", flush=True)

    records_path = output / "post_citation_rollouts.jsonl"
    write_jsonl(records_path, records)
    manifest = {
        "schema_version": ROLLOUT_SCHEMA,
        "data_build_id": data_build_id,
        "eval_slice": args.eval_slice,
        "source": str(source_path),
        "source_sha256": sha256_file(source_path),
        "selection_policy": (
            "all public POST instances in the requested eval slice; label blind"
        ),
        "restricted_inputs_used": [],
        "citation_targets_used": False,
        "checkpoint": str(checkpoint),
        "checkpoint_weights_sha256": sha256_file(weights),
        "checkpoint_run_config": str(run_config_path),
        "checkpoint_run_config_sha256": sha256_file(run_config_path),
        "base_model": str(base),
        "base_config_sha256": sha256_file(base / "config.json"),
        "rollout_script_sha256": sha256_file(Path(__file__)),
        "generation": {
            "batch_size": args.batch_size,
            "max_length": args.max_length,
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
        },
        "rows": len(records),
        "rows_with_visible_prediction": sum(
            bool(row["predicted_event_ids"]) for row in records
        ),
        "format_valid_rows": sum(bool(row["format_valid"]) for row in records),
        "rows_with_missing_event_id": sum(
            bool(row["missing_event_ids"]) for row in records
        ),
        "output": {
            "path": str(records_path),
            "sha256": sha256_file(records_path),
        },
    }
    write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
