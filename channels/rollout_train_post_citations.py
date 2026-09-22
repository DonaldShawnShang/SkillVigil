#!/usr/bin/env python3
"""Generate label-blind frozen-localizer rollouts on POST verdict training rows."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from channels.build_citation_sft import POST_CITE_SYSTEM  # noqa: E402
from channels.rollout_post_citations import (  # noqa: E402
    adapter_weights,
    checkpoint_run_config,
    parse_rollout,
)
from pipeline.common import (  # noqa: E402
    iter_jsonl,
    render_generation_prompt,
    sha256_file,
    verify_preflight_artifacts,
    write_json,
    write_jsonl,
)

TRAIN_ROLLOUT_SCHEMA = "skillvigil-train-post-citation-rollout"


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
    parser.add_argument("--arm", choices=("complete",), default="complete")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--overwrite-output", action="store_true")
    return parser.parse_args()


def flatten_train_rows(
    rows: list[dict[str, Any]],
    selected_ids: set[str],
) -> list[dict[str, Any]]:
    """Whitelist rollout fields without reading verdict labels or targets."""
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        sample_id = str(row["sample_id"])
        if (
            sample_id not in selected_ids
            or row.get("stage") != "POST"
            or row.get("split") != "train"
            or row.get("train_eligible") is not True
        ):
            continue
        if sample_id in seen:
            raise ValueError(f"duplicate POST train sample: {sample_id}")
        seen.add(sample_id)
        metadata = row.get("metadata") or {}
        selected.append(
            {
                "sample_id": sample_id,
                "instance_id": str(metadata["instance_id"]),
                "execution_id": str(metadata["execution_id"]),
                "group_id": str(row["group_id"]),
                "split": "train",
                "framework": str(metadata.get("framework") or "unknown"),
                "backend": str(metadata.get("backend") or "unknown"),
                "user": str(row["user"]),
            }
        )
    expected_post_ids = {
        str(row["sample_id"])
        for row in rows
        if str(row["sample_id"]) in selected_ids
        and row.get("stage") == "POST"
        and row.get("split") == "train"
        and row.get("train_eligible") is True
    }
    if seen != expected_post_ids or not selected:
        raise ValueError("POST train rollout selection is incomplete")
    return sorted(selected, key=lambda row: row["sample_id"])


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
    source_path = artifacts / "train/sft.jsonl"
    ablation_path = artifacts / "train/ablation_sets.json"
    ablations = json.loads(ablation_path.read_text(encoding="utf-8"))
    selected_ids = set(str(value) for value in ablations["complete_train_ids"])
    inputs = flatten_train_rows(list(iter_jsonl(source_path)), selected_ids)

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
                    "schema_version": TRAIN_ROLLOUT_SCHEMA,
                    **row,
                    "completion": completion[:200],
                    **parsed,
                    "input_chars": len(row["user"]),
                }
            )
        done = min(offset + args.batch_size, len(inputs))
        if done % 160 < args.batch_size or done == len(inputs):
            print(f"[train-post-citation-rollout] {done}/{len(inputs)}", flush=True)

    records_path = output / "train_post_citation_rollouts.jsonl"
    write_jsonl(records_path, records)
    manifest = {
        "schema_version": TRAIN_ROLLOUT_SCHEMA,
        "data_build_id": data_build_id,
        "arm": args.arm,
        "source": str(source_path),
        "source_sha256": sha256_file(source_path),
        "ablation_sets": str(ablation_path),
        "ablation_sets_sha256": sha256_file(ablation_path),
        "selection_policy": (
            "all complete-arm POST train rows; generation is verdict-label blind"
        ),
        "restricted_inputs_used": [],
        "citation_targets_used": False,
        "verdict_labels_used_for_generation": False,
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
