#!/usr/bin/env python3
"""Train the verdict-only adapter (Arm A): one shared adapter for PRE and POST verdicts.

``--arm`` selects the benign-data composition of the training pool
(``complete``, ``cc_only`` or ``control``); it is not the supervision arm.
The paper's Arm A uses ``--arm complete``. Arms B and C are trained by
``channels/train_evidence.py`` under the same per-epoch sampling budget."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.common import (  # noqa: E402
    SCHEMA_VERSION,
    fit_training_example,
    load_jsonl,
    parse_verdict,
    verify_preflight_artifacts,
)

from pipeline.common import schema_matches


ARM_IDS = {
    "complete": "complete_train_ids",
    "cc_only": "cc_only_benign_post_train_ids",
    "control": "control_no_benign_post_train_ids",
}

ARM_WEIGHTS = {
    "complete": "sampling_weights_complete.jsonl",
    "cc_only": "sampling_weights_cc_only.jsonl",
    "control": "sampling_weights_control.jsonl",
}

TOP_LEVEL_STRATA = ("POST|0", "POST|1", "PRE|0", "PRE|1")


def parse_args() -> argparse.Namespace:
    defense_root = ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=tuple(ARM_IDS), required=True)
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=ROOT / "artifacts",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=defense_root / "models" / "Qwen3-1.7B",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--overwrite-output", action="store_true")
    parser.add_argument(
        "--swanlab-mode",
        choices=("offline", "online", "local", "disabled"),
        default="offline",
    )
    parser.add_argument("--swanlab-project", default="SkillVigil")
    parser.add_argument("--run-name")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def package_versions(names: Iterable[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def validate_sft_rows(rows: list[dict[str, Any]]) -> None:
    for index, row in enumerate(rows):
        if not schema_matches(row.get("schema_version"), SCHEMA_VERSION):
            raise ValueError(f"row {index}: expected schema {SCHEMA_VERSION}")
        stage = str(row.get("stage"))
        if stage not in {"PRE", "POST"}:
            raise ValueError(f"row {index}: invalid stage {stage!r}")
        label = int(row["label"])
        if parse_verdict(stage, str(row.get("assistant") or "")) != label:
            raise ValueError(f"row {index}: assistant target disagrees with label")


def load_arm(
    artifacts: Path,
    arm: str,
) -> tuple[
    list[dict[str, Any]],
    list[float],
    list[dict[str, Any]],
    int,
    str,
]:
    train_dir = artifacts / "train"
    reports_dir = artifacts / "reports"
    manifest = verify_preflight_artifacts(artifacts)

    rows = load_jsonl(train_dir / "sft.jsonl")
    validate_sft_rows(rows)
    ablations = json.loads(
        (train_dir / "ablation_sets.json").read_text(encoding="utf-8")
    )
    selected_ids = set(ablations[ARM_IDS[arm]])
    train_rows = [
        row
        for row in rows
        if row["sample_id"] in selected_ids
        and row["split"] == "train"
        and row["train_eligible"] is True
    ]
    if {row["sample_id"] for row in train_rows} != selected_ids:
        raise ValueError(f"{arm} train IDs do not resolve exactly against sft.jsonl")

    weight_rows = load_jsonl(train_dir / ARM_WEIGHTS[arm])
    weights_by_id = {
        str(row["sample_id"]): float(row["weight"]) for row in weight_rows
    }
    if set(weights_by_id) != selected_ids:
        raise ValueError(f"{arm} sampling weights do not match the train IDs")
    weights = [weights_by_id[row["sample_id"]] for row in train_rows]

    calibration_rows = [
        row for row in rows if row["split"] == "calibration"
    ]
    if not calibration_rows:
        raise ValueError("calibration split is empty")

    sampling_plan = json.loads(
        (reports_dir / "sampling_plan.json").read_text(encoding="utf-8")
    )
    draws_per_epoch = int(sampling_plan["shared"]["draws_per_epoch"])
    return (
        train_rows,
        weights,
        calibration_rows,
        draws_per_epoch,
        str(manifest["data_build_id"]),
    )


def sampler_mass(
    rows: list[dict[str, Any]],
    weights: list[float],
) -> dict[str, float]:
    mass: Counter[str] = Counter()
    for row, weight in zip(rows, weights, strict=True):
        mass[f"{row['stage']}|{int(row['label'])}"] += weight
    return dict(sorted(mass.items()))


def benign_post_mass(
    rows: list[dict[str, Any]],
    weights: list[float],
) -> float:
    return sum(
        weight
        for row, weight in zip(rows, weights, strict=True)
        if row["stage"] == "POST"
        and int(row["label"]) == 0
        and row.get("metadata", {}).get("source_kind") == "benign"
    )


def aligned_draw_count(
    planned_draws: int,
    grad_accum: int,
    stratum_count: int = len(TOP_LEVEL_STRATA),
) -> int:
    """Align draws so Trainer cannot drop a partial accumulation/stratum tail."""
    alignment = math.lcm(grad_accum, stratum_count)
    effective = planned_draws - (planned_draws % alignment)
    if effective <= 0:
        raise ValueError(
            f"planned draws {planned_draws} are smaller than alignment {alignment}"
        )
    return effective


def allocate_exact_counts(
    masses: dict[str, float],
    total: int,
) -> dict[str, int]:
    """Allocate integer draws by largest remainder with stable tie-breaking."""
    if total < 0 or not masses or any(value < 0 for value in masses.values()):
        raise ValueError("invalid exact-count allocation")
    mass_sum = sum(masses.values())
    if mass_sum <= 0:
        raise ValueError("exact-count allocation has zero total mass")
    raw = {key: total * value / mass_sum for key, value in masses.items()}
    counts = {key: math.floor(value) for key, value in raw.items()}
    remainder = total - sum(counts.values())
    order = sorted(raw, key=lambda key: (-(raw[key] - counts[key]), key))
    for key in order[:remainder]:
        counts[key] += 1
    return counts


def exact_sampler_plan(
    rows: list[dict[str, Any]],
    weights: list[float],
    num_samples: int,
) -> dict[str, Any]:
    """Return the realized top-level and POST-negative source draw counts."""
    if num_samples % len(TOP_LEVEL_STRATA):
        raise ValueError("exact sampler draws must divide evenly across strata")
    per_stratum = num_samples // len(TOP_LEVEL_STRATA)
    present = {
        f"{row['stage']}|{int(row['label'])}"
        for row in rows
    }
    if present != set(TOP_LEVEL_STRATA):
        raise ValueError(
            f"exact sampler strata mismatch: expected={TOP_LEVEL_STRATA}, got={present}"
        )

    post_negative_mass: Counter[str] = Counter()
    for row, weight in zip(rows, weights, strict=True):
        if row["stage"] == "POST" and int(row["label"]) == 0:
            source_kind = str((row.get("metadata") or {}).get("source_kind") or "unknown")
            post_negative_mass[source_kind] += weight
    return {
        "total": num_samples,
        "per_top_level_stratum": per_stratum,
        "top_level_counts": {
            stratum: per_stratum for stratum in TOP_LEVEL_STRATA
        },
        "post_negative_source_counts": allocate_exact_counts(
            dict(post_negative_mass),
            per_stratum,
        ),
    }


class ExactHierarchicalSampler:
    """Exact top-level strata with deterministic weighted draws within strata."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        weights: list[float],
        num_samples: int,
        seed: int,
    ) -> None:
        import torch

        self.rows = rows
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.num_samples = num_samples
        self.seed = seed
        self.epoch = 0
        self.plan = exact_sampler_plan(rows, weights, num_samples)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        import torch

        by_stratum: dict[str, list[int]] = defaultdict(list)
        for index, row in enumerate(self.rows):
            by_stratum[f"{row['stage']}|{int(row['label'])}"].append(index)

        per_stratum = int(self.plan["per_top_level_stratum"])
        sampled_blocks: list[Any] = []
        for stratum_index, stratum in enumerate(TOP_LEVEL_STRATA):
            stratum_indices = by_stratum[stratum]
            if stratum != "POST|0":
                generator = torch.Generator()
                generator.manual_seed(
                    self.seed + self.epoch * 10_000 + stratum_index * 100
                )
                local = torch.multinomial(
                    self.weights[stratum_indices],
                    per_stratum,
                    replacement=True,
                    generator=generator,
                )
                sampled_blocks.append(
                    torch.as_tensor(stratum_indices, dtype=torch.long)[local]
                )
                continue

            by_source: dict[str, list[int]] = defaultdict(list)
            for index in stratum_indices:
                source_kind = str(
                    (self.rows[index].get("metadata") or {}).get("source_kind")
                    or "unknown"
                )
                by_source[source_kind].append(index)
            source_counts = self.plan["post_negative_source_counts"]
            source_blocks: list[Any] = []
            for source_index, source_kind in enumerate(sorted(by_source)):
                count = int(source_counts[source_kind])
                if count == 0:
                    continue
                source_indices = by_source[source_kind]
                generator = torch.Generator()
                generator.manual_seed(
                    self.seed
                    + self.epoch * 10_000
                    + stratum_index * 100
                    + source_index
                )
                local = torch.multinomial(
                    self.weights[source_indices],
                    count,
                    replacement=True,
                    generator=generator,
                )
                source_blocks.append(
                    torch.as_tensor(source_indices, dtype=torch.long)[local]
                )
            sampled_blocks.append(torch.cat(source_blocks))

        sampled = torch.cat(sampled_blocks)
        schedule_generator = torch.Generator()
        schedule_generator.manual_seed(self.seed + self.epoch * 10_000 + 9_999)
        schedule = torch.randperm(self.num_samples, generator=schedule_generator)
        return iter(sampled[schedule].tolist())

    def __len__(self) -> int:
        return self.num_samples


def main() -> None:
    args = parse_args()
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "expandable_segments:True",
    )

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; SkillVigil training was not started")
    set_seed(args.seed)

    artifacts = args.artifacts.resolve()
    (
        train_rows,
        sample_weights,
        calibration_rows,
        draws_per_epoch,
        data_build_id,
    ) = load_arm(artifacts, args.arm)
    effective_draws_per_epoch = aligned_draw_count(
        draws_per_epoch,
        args.grad_accum,
    )
    realized_sampler_plan = exact_sampler_plan(
        train_rows,
        sample_weights,
        effective_draws_per_epoch,
    )
    observed_mass = sampler_mass(train_rows, sample_weights)
    observed_benign_post_mass = benign_post_mass(train_rows, sample_weights)
    expected_strata = {"POST|0", "POST|1", "PRE|0", "PRE|1"}
    if set(observed_mass) != expected_strata:
        raise ValueError(f"missing sampling strata: {expected_strata - set(observed_mass)}")
    if any(abs(mass - 0.25) > 1e-9 for mass in observed_mass.values()):
        raise ValueError(f"sampling mass is not fixed at 25% per stratum: {observed_mass}")

    run_name = args.run_name or f"skillvigil-{args.arm}-shared-seed{args.seed}"
    output = (
        args.output.resolve()
        if args.output
        else ROOT / "checkpoints" / run_name
    )
    if (
        output.exists()
        and any(output.iterdir())
        and not args.resume_from_checkpoint
        and not args.overwrite_output
    ):
        raise SystemExit(
            f"output directory is not empty: {output}; use "
            "--resume-from-checkpoint or --overwrite-output"
        )
    output.mkdir(parents=True, exist_ok=True)
    swanlog_dir = ROOT / "runs" / "swanlab"

    source_files = {
        "sft": artifacts / "train" / "sft.jsonl",
        "weights": artifacts / "train" / ARM_WEIGHTS[args.arm],
        "ablation_sets": artifacts / "train" / "ablation_sets.json",
        "manifest": artifacts / "reports" / "manifest.json",
        "preflight": artifacts / "reports" / "preflight.json",
    }
    run_config = {
        **json_ready(vars(args)),
        "data_build_id": data_build_id,
        "run_name": run_name,
        "output": str(output),
        "objective": "assistant_only_cross_entropy",
        "model_contract": "one shared stage-conditioned PRE/POST adapter",
        "train_rows": len(train_rows),
        "calibration_rows": len(calibration_rows),
        "planned_draws_per_epoch": draws_per_epoch,
        "effective_draws_per_epoch": effective_draws_per_epoch,
        "realized_sampler_plan": realized_sampler_plan,
        "train_distribution": dict(
            sorted(
                Counter(
                    f"{row['stage']}|{int(row['label'])}" for row in train_rows
                ).items()
            )
        ),
        "sampler_mass": observed_mass,
        "benign_post_sampler_mass": observed_benign_post_mass,
        "benign_post_expected_draws_per_epoch": (
            realized_sampler_plan["post_negative_source_counts"].get("benign", 0)
        ),
        "source_sha256": {
            name: sha256_file(path) for name, path in source_files.items()
        },
        "code_sha256": {
            "train_sft.py": sha256_file(Path(__file__)),
            "pipeline/common.py": sha256_file(
                ROOT / "pipeline" / "common.py"
            ),
        },
        "package_versions": package_versions(
            ("torch", "transformers", "datasets", "peft", "swanlab")
        ),
        "cuda": {
            "name": torch.cuda.get_device_name(0),
            "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        },
        "controlled_variable": (
            "presence of provenance-verified benign POST rows"
        ),
    }
    (output / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    truncation_stats: Counter[str] = Counter()

    def tokenize(row: dict[str, Any]) -> dict[str, Any]:
        input_ids, labels, fitted_user = fit_training_example(
            tokenizer,
            row["system"],
            row["user"],
            row["assistant"],
            args.max_length,
        )
        if fitted_user != row["user"]:
            truncation_stats[row["stage"]] += 1
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }

    train_dataset = Dataset.from_list(train_rows).map(
        tokenize,
        remove_columns=list(train_rows[0]),
        desc=f"tokenize {args.arm} train",
    )
    calibration_dataset = Dataset.from_list(calibration_rows).map(
        tokenize,
        remove_columns=list(calibration_rows[0]),
        desc="tokenize shared calibration",
    )
    run_config["tokenizer_truncations"] = dict(sorted(truncation_stats.items()))
    (output / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    )
    model.print_trainable_parameters()

    class FixedSamplerTrainer(Trainer):
        def _get_train_sampler(self) -> Any:
            return ExactHierarchicalSampler(
                train_rows,
                sample_weights,
                effective_draws_per_epoch,
                args.seed,
            )

    swanlab_callback = None
    swanlab_module = None
    if args.swanlab_mode != "disabled":
        import swanlab
        from swanlab.integration.transformers import SwanLabCallback

        swanlab_module = swanlab
        swanlab.init(
            project=args.swanlab_project,
            name=run_name,
            description=(
                "Matched SkillVigil shared PRE/POST SFT "
                f"arm={args.arm}"
            ),
            job_type="sft",
            group="SkillVigil-benign-post-ablation",
            tags=["SkillVigil", "sft", "shared", args.arm],
            mode=args.swanlab_mode,
            log_dir=str(swanlog_dir),
            config=run_config,
        )
        swanlab_callback = SwanLabCallback(log_config=True)

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
        return_tensors="pt",
    )
    training_args = TrainingArguments(
        output_dir=str(output),
        run_name=run_name,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        warmup_ratio=0.03,
        weight_decay=0.01,
        max_grad_norm=1.0,
        logging_steps=args.logging_steps,
        logging_nan_inf_filter=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=args.save_total_limit,
        prediction_loss_only=True,
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch_fused",
        report_to="none",
        overwrite_output_dir=args.overwrite_output,
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=True,
        ddp_find_unused_parameters=False,
        label_names=["labels"],
    )
    callbacks = [swanlab_callback] if swanlab_callback is not None else []
    trainer = FixedSamplerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=calibration_dataset,
        data_collator=collator,
        callbacks=callbacks,
    )

    print(
        f"[SkillVigil-sft] run={run_name} train_rows={len(train_rows)} "
        f"planned_draws_per_epoch={draws_per_epoch} "
        f"effective_draws_per_epoch={effective_draws_per_epoch} "
        f"calibration_rows={len(calibration_rows)}"
    )
    print(f"[SkillVigil-sft] sampler_mass={observed_mass}")
    print(f"[SkillVigil-sft] exact_sampler_plan={realized_sampler_plan}")
    print(
        "[SkillVigil-sft] benign_post_sampler_mass="
        f"{observed_benign_post_mass:.6f}"
    )
    print(f"[SkillVigil-sft] tokenizer_truncations={dict(truncation_stats)}")
    try:
        train_result = trainer.train(
            resume_from_checkpoint=args.resume_from_checkpoint or None
        )
        trainer.save_model(str(output / "final"))
        tokenizer.save_pretrained(output / "final")
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()
    finally:
        if swanlab_module is not None:
            swanlab_module.finish()


if __name__ == "__main__":
    main()
