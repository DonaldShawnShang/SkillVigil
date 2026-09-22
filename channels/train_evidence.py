#!/usr/bin/env python3
"""Train one shared adapter on verdicts and optional citation/attribution targets.

Evidence tasks share a fixed sampling budget with the verdict tasks. Each run
initializes a new LoRA adapter; adding a channel does not continue an earlier run."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.common import (  # noqa: E402
    fit_training_example,
    iter_jsonl,
    parse_verdict,
    verify_preflight_artifacts,
    write_json,
)

from pipeline.common import resolve_parent_build_id
from training.train_sft import allocate_exact_counts  # noqa: E402

ARM_IDS = {"complete": "complete_train_ids", "control": "control_no_benign_post_train_ids"}
VERDICT_STRATA = ("PRE|0", "PRE|1", "POST|0", "POST|1")
CITATION_STRATA = ("PRE_CITE", "POST_CITE")
# Arm C adds attribution on top of citation rather than replacing it, so the
# ladder verdict -> localization -> attribution stays a strict superset chain and
# a change in localization precision cannot be confused with a change of target
# format. Empty unless --attribution is supplied, which keeps arm B byte-identical.
ATTRIBUTION_STRATA = ("POST_ATTR", "PRE_ATTR")


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=tuple(ARM_IDS), default="control")
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=PROJECT_ROOT / "artifacts",
    )
    parser.add_argument(
        "--citation",
        type=Path,
        default=here / "artifacts/citation_sft.jsonl",
    )
    parser.add_argument(
        "--holdout-framework",
        default=None,
        help=(
            "exclude every training row from this agent framework (cc, goose, "
            "opencode, codex); evaluation is unchanged, so its test rows become "
            "an unseen-framework generalization test"
        ),
    )
    parser.add_argument(
        "--holdout-mode",
        default="framework",
        choices=["framework", "size-matched-random"],
        help=(
            "framework: drop the named framework. size-matched-random: drop the "
            "same number of rows uniformly at random, the control that separates "
            "losing a framework from losing training data"
        ),
    )
    parser.add_argument(
        "--holdout-seed", type=int, default=0,
        help="seed for size-matched-random",
    )
    parser.add_argument(
        "--citation-manifest",
        type=Path,
        default=here / "artifacts/citation_sft_manifest.json",
    )
    parser.add_argument(
        "--attribution",
        type=Path,
        action="append",
        help="Arm C attribution file; repeat for POST and PRE. Omit entirely "
        "for arm B, which then runs byte-identically to before this flag "
        "existed.",
    )
    parser.add_argument(
        "--attribution-manifest",
        type=Path,
        action="append",
        help="Manifest for each --attribution, in the same order.",
    )
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models/Qwen3-1.7B")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--citation-mass",
        type=float,
        default=0.5,
        help="Share of sampler mass given to the two citation strata. The verdict "
        "strata split the remainder equally, preserving their relative balance.",
    )
    parser.add_argument(
        "--draws-per-epoch",
        type=int,
        help="Sampler draws per epoch. The default is read from the current "
        "sampling plan so arm A and arm B receive identical compute.",
    )
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--overwrite-output", action="store_true")
    return parser.parse_args()


def stratum_of(row: dict[str, Any]) -> str:
    stage = str(row["stage"])
    if stage in CITATION_STRATA + ATTRIBUTION_STRATA:
        return stage
    return f"{stage}|{int(row['label'])}"


def validate(rows: list[dict[str, Any]]) -> None:
    for index, row in enumerate(rows):
        stage = str(row.get("stage"))
        if stage in ("PRE", "POST"):
            if parse_verdict(stage, str(row.get("assistant") or "")) != int(row["label"]):
                raise ValueError(f"row {index}: verdict target disagrees with label")
        elif stage in CITATION_STRATA + ATTRIBUTION_STRATA:
            assistant = str(row.get("assistant") or "")
            if not assistant.startswith("Evidence: "):
                raise ValueError(f"row {index}: citation target must start with 'Evidence: '")
            if stage in ATTRIBUTION_STRATA:
                # Attribution carries a second line; both fields abstain together,
                # so a row that names an event without naming an attack (or the
                # reverse) is malformed and would train an inconsistent policy.
                if "\nAttack: " not in assistant:
                    raise ValueError(f"row {index}: attribution target lacks an Attack line")
                evidence_line, attack_line = assistant.split("\nAttack: ", 1)
                has = evidence_line != "Evidence: none"
                if has != (attack_line.strip() != "none"):
                    raise ValueError(
                        f"row {index}: Evidence and Attack disagree on abstention")
                flag = bool(row.get("has_attribution"))
            else:
                has = assistant != "Evidence: none"
                flag = bool(row.get("has_citation"))
            if flag != has:
                raise ValueError(f"row {index}: has_* flag disagrees with the target")
        else:
            raise ValueError(f"row {index}: unsupported stage {stage!r}")


class ExactMultiTaskSampler(torch.utils.data.Sampler[int]):
    """Deterministic exact draws over verdict and citation strata."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        weights: list[float],
        target_counts: dict[str, int],
        seed: int,
    ) -> None:
        self.rows = rows
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.target_counts = target_counts
        self.num_samples = sum(target_counts.values())
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _draw(
        self,
        indices: list[int],
        count: int,
        seed_offset: int,
    ) -> torch.Tensor:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch * 10_000 + seed_offset)
        local = torch.multinomial(
            self.weights[indices],
            count,
            replacement=True,
            generator=generator,
        )
        return torch.as_tensor(indices, dtype=torch.long)[local]

    def __iter__(self) -> Iterator[int]:
        by_stratum: defaultdict[str, list[int]] = defaultdict(list)
        for index, row in enumerate(self.rows):
            by_stratum[stratum_of(row)].append(index)

        blocks: list[torch.Tensor] = []
        for stratum_index, stratum in enumerate(sorted(self.target_counts)):
            count = int(self.target_counts[stratum])
            indices = by_stratum[stratum]
            if stratum != "POST|0":
                blocks.append(self._draw(indices, count, stratum_index * 100))
                continue

            by_source: defaultdict[str, list[int]] = defaultdict(list)
            for index in indices:
                source = str(
                    (self.rows[index].get("metadata") or {}).get("source_kind")
                    or "unknown"
                )
                by_source[source].append(index)
            source_masses = {
                source: float(self.weights[source_indices].sum())
                for source, source_indices in by_source.items()
            }
            source_counts = allocate_exact_counts(source_masses, count)
            for source_index, source in enumerate(sorted(by_source)):
                source_count = source_counts[source]
                if source_count:
                    blocks.append(
                        self._draw(
                            by_source[source],
                            source_count,
                            stratum_index * 100 + source_index,
                        )
                    )

        sampled = torch.cat(blocks)
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch * 10_000 + 9_999)
        order = torch.randperm(len(sampled), generator=generator)
        return iter(sampled[order].tolist())

    def __len__(self) -> int:
        return self.num_samples


class StratifiedTrainer(Trainer):
    def __init__(
        self,
        *args: Any,
        exact_sampler: ExactMultiTaskSampler,
        **kwargs: Any,
    ):
        self.exact_sampler = exact_sampler
        super().__init__(*args, **kwargs)

    def _get_train_sampler(self, *args: Any, **kwargs: Any) -> torch.utils.data.Sampler:
        return self.exact_sampler


def main() -> None:
    args = parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    set_seed(args.seed)
    data_manifest = verify_preflight_artifacts(args.artifacts)
    citation_manifest = json.loads(
        args.citation_manifest.read_text(encoding="utf-8")
    )
    if resolve_parent_build_id(citation_manifest) != data_manifest["data_build_id"]:
        raise ValueError("citation SFT belongs to a different data build")
    citation_sha256 = hashlib.sha256(args.citation.read_bytes()).hexdigest()
    if citation_sha256 != citation_manifest.get("output", {}).get("sha256"):
        raise ValueError("citation SFT hash does not match its manifest")
    sampling_plan = json.loads(
        (args.artifacts / "reports/sampling_plan.json").read_text(encoding="utf-8")
    )
    draws_per_epoch = (
        int(args.draws_per_epoch)
        if args.draws_per_epoch is not None
        else int(sampling_plan["shared"]["draws_per_epoch"])
    )
    effective_batch = args.batch_size * args.grad_accum
    if draws_per_epoch % effective_batch:
        raise ValueError(
            "draws per epoch must be divisible by the effective batch: "
            f"{draws_per_epoch} % {effective_batch}"
        )

    ablations = json.loads((args.artifacts / "train/ablation_sets.json").read_text("utf-8"))
    train_ids = set(ablations[ARM_IDS[args.arm]])
    verdict_rows = [row for row in iter_jsonl(args.artifacts / "train/sft.jsonl")]

    def _framework(row):
        return str((row.get("metadata") or {}).get("framework") or "")

    held_out_ids: set[str] = set()
    if args.holdout_framework:
        candidates = sorted(
            str(row["sample_id"]) for row in verdict_rows
            if str(row["sample_id"]) in {str(i) for i in train_ids}
            and _framework(row) == args.holdout_framework
        )
        if args.holdout_mode == "framework":
            held_out_ids = set(candidates)
        else:
            # Same count, chosen without regard to framework: whatever this run
            # loses, it loses from training volume alone.
            pool = sorted(
                str(row["sample_id"]) for row in verdict_rows
                if str(row["sample_id"]) in {str(i) for i in train_ids}
            )
            rng = random.Random(args.holdout_seed)
            held_out_ids = set(rng.sample(pool, min(len(candidates), len(pool))))
        before_ids = len(train_ids)
        train_ids = {i for i in train_ids if str(i) not in held_out_ids}
        if not train_ids:
            raise ValueError("holdout removed every verdict training row")
        print(f"[holdout] {args.holdout_framework} mode={args.holdout_mode}: "
              f"verdict rows {before_ids} -> {len(train_ids)} "
              f"({len(held_out_ids)} removed)", flush=True)

    verdict_train = [row for row in verdict_rows if row["sample_id"] in train_ids]
    verdict_val = [row for row in verdict_rows if row.get("split") == "calibration"]
    if len(verdict_train) != len(train_ids):
        raise ValueError(
            f"arm {args.arm}: matched {len(verdict_train)} of {len(train_ids)} train ids"
        )
    verdict_weight_file = (
        "sampling_weights_complete.jsonl"
        if args.arm == "complete"
        else "sampling_weights_control.jsonl"
    )
    verdict_weight_by_id = {
        str(row["sample_id"]): float(row["weight"])
        for row in iter_jsonl(args.artifacts / "train" / verdict_weight_file)
        if str(row["sample_id"]) not in held_out_ids
    }
    if set(verdict_weight_by_id) != train_ids:
        raise ValueError("verdict weights do not match the selected arm")

    citation_rows = list(iter_jsonl(args.citation))
    # Arm C: attribution rows join the citation pool and share its sampler mass,
    # so the verdict distribution is identical to arm B's at the same
    # --citation-mass and the only changed variable is which evidence targets
    # exist.
    active_evidence_strata = CITATION_STRATA
    attribution_sha256: dict[str, str] = {}
    if args.attribution:
        manifests = args.attribution_manifest or []
        if len(manifests) != len(args.attribution):
            raise ValueError(
                "each --attribution needs a matching --attribution-manifest "
                f"(got {len(args.attribution)} files, {len(manifests)} manifests)"
            )
        seen_strata: set[str] = set()
        for path, manifest_path in zip(args.attribution, manifests):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if resolve_parent_build_id(manifest) != data_manifest["data_build_id"]:
                raise ValueError(
                    f"{path.name} belongs to a different data build")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != manifest.get("output", {}).get("sha256"):
                raise ValueError(f"{path.name} hash does not match its manifest")
            attribution_sha256[path.name] = digest
            rows = list(iter_jsonl(path))
            # Each file must contribute exactly one stratum, otherwise the
            # sampler mass computed per stratum would silently mix two targets.
            strata = {str(r.get("stage")) for r in rows}
            unknown = strata - set(ATTRIBUTION_STRATA)
            if unknown:
                raise ValueError(f"{path.name} carries unknown stages: {unknown}")
            if strata & seen_strata:
                raise ValueError(
                    f"{path.name} repeats stage(s) already supplied: "
                    f"{strata & seen_strata}")
            seen_strata |= strata
            citation_rows = citation_rows + rows
        active_evidence_strata = CITATION_STRATA + tuple(sorted(seen_strata))

    citation_train = [row for row in citation_rows if row["split"] == "train"]
    if args.holdout_framework and args.holdout_mode == "framework":
        # PRE rows carry no framework and are left in place; the holdout is a
        # statement about POST traces only.
        before = len(citation_train)
        citation_train = [
            row for row in citation_train
            if str((row.get("metadata") or {}).get("framework") or "")
            != args.holdout_framework
        ]
        print(f"[holdout] {args.holdout_framework}: evidence rows "
              f"{before} -> {len(citation_train)}", flush=True)
    elif args.holdout_framework:
        rng = random.Random(args.holdout_seed + 1)
        drop = sum(
            1 for row in citation_train
            if str((row.get("metadata") or {}).get("framework") or "")
            == args.holdout_framework
        )
        keep = set(rng.sample(range(len(citation_train)),
                              max(len(citation_train) - drop, 1)))
        before = len(citation_train)
        citation_train = [r for i, r in enumerate(citation_train) if i in keep]
        print(f"[holdout] size-matched-random: evidence rows "
              f"{before} -> {len(citation_train)} (matched to {drop} cc rows)",
              flush=True)
    citation_val = [row for row in citation_rows if row["split"] == "calibration"]

    train_rows = verdict_train + citation_train
    val_rows = verdict_val + citation_val
    validate(train_rows)
    validate(val_rows)

    by_stratum: defaultdict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(train_rows):
        by_stratum[stratum_of(row)].append(index)
    missing = [
        name for name in VERDICT_STRATA + active_evidence_strata
        if not by_stratum.get(name)
    ]
    if missing:
        raise ValueError(f"empty strata: {missing}")

    # Verdict strata keep their equal split of the remaining mass, so arm B's
    # verdict distribution is arm A's distribution scaled by (1 - citation_mass).
    if not 0.0 < args.citation_mass < 1.0:
        raise ValueError("--citation-mass must lie in (0, 1)")
    target = {name: (1.0 - args.citation_mass) / len(VERDICT_STRATA) for name in VERDICT_STRATA}
    citation_total = sum(len(by_stratum[name]) for name in active_evidence_strata)
    for name in active_evidence_strata:
        # Evidence mass is shared in proportion to available rows, so the rarer
        # POST citations are not artificially inflated to parity with PRE.
        target[name] = args.citation_mass * len(by_stratum[name]) / citation_total
    weights = [0.0] * len(train_rows)
    for name, indices in by_stratum.items():
        if name in VERDICT_STRATA:
            original_mass = sum(
                verdict_weight_by_id[str(train_rows[index]["sample_id"])]
                for index in indices
            )
            for index in indices:
                weights[index] = (
                    target[name]
                    * verdict_weight_by_id[str(train_rows[index]["sample_id"])]
                    / original_mass
                )
        else:
            per_row = target[name] / len(indices)
            for index in indices:
                weights[index] = per_row
    target_counts = allocate_exact_counts(target, draws_per_epoch)
    exact_sampler = ExactMultiTaskSampler(
        train_rows,
        weights,
        target_counts,
        args.seed,
    )

    arm_tag = "armC" if args.attribution else "armB"
    output = args.output or (
        Path(__file__).resolve().parent
        / f"checkpoints/SkillVigil-{arm_tag}-{args.arm}-cite{args.citation_mass:g}-seed{args.seed}"
    )
    if output.exists() and any(output.iterdir()) and not args.overwrite_output:
        raise SystemExit(f"output directory is not empty: {output}; use --overwrite-output")
    output.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    truncation: Counter[str] = Counter()

    def tokenize(row: dict[str, Any]) -> dict[str, Any]:
        input_ids, labels, fitted = fit_training_example(
            tokenizer, row["system"], row["user"], row["assistant"], args.max_length
        )
        if fitted != row["user"]:
            truncation[str(row["stage"])] += 1
        return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}

    train_ds = Dataset.from_list(train_rows).map(
        tokenize, remove_columns=list(train_rows[0].keys()), desc="tokenize train"
    )
    val_ds = Dataset.from_list(val_rows).map(
        tokenize, remove_columns=list(val_rows[0].keys()), desc="tokenize val"
    )
    print(f"[{arm_tag}] tokenizer truncations={dict(truncation)}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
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
                "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
            ],
        ),
    )
    model.print_trainable_parameters()

    run_config = {
        "arm": f"{'C' if args.attribution else 'B'}-{args.arm}",
        "controlled_variable": (
            "presence of the attribution channel, holding the citation channel fixed"
            if args.attribution
            else "presence of the citation channel"
        ),
        "baseline_arm": args.arm,
        "citation_mass": args.citation_mass,
        "data_build_id": data_manifest["data_build_id"],
        "target_stratum_mass": target,
        "realized_stratum_draws": target_counts,
        "stratum_rows": {name: len(indices) for name, indices in sorted(by_stratum.items())},
        "train_rows": len(train_rows),
        "verdict_train_rows": len(verdict_train),
        "citation_train_rows": len(citation_train),
        "val_rows": len(val_rows),
        "effective_batch": effective_batch,
        "effective_draws_per_epoch": draws_per_epoch,
        "optimizer_steps_per_epoch": math.ceil(
            draws_per_epoch / effective_batch
        ),
        "null_baselines": citation_manifest["null_baselines"],
        "code_sha256": {
            "train_evidence.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "citation_sft.jsonl": citation_sha256,
            "citation_sft_manifest.json": hashlib.sha256(
                args.citation_manifest.read_bytes()
            ).hexdigest(),
            **attribution_sha256,
        },
        "cuda": {
            "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory
            if torch.cuda.is_available()
            else None,
        },
        # Paths are recorded by hash above rather than by location, so they are
        # dropped here. --attribution is a list of Paths since it repeats, which
        # the plain isinstance check would let through and json cannot encode.
        **{
            key: value
            for key, value in vars(args).items()
            if not isinstance(value, Path)
            and not (isinstance(value, list) and any(isinstance(v, Path) for v in value))
        },
    }
    write_json(output / "run_config.json", run_config)
    summary_keys = (
        "target_stratum_mass",
        "stratum_rows",
        "train_rows",
        "effective_batch",
    )
    print(
        json.dumps({key: run_config[key] for key in summary_keys}, indent=2),
        flush=True,
    )

    trainer = StratifiedTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output),
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.eval_batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.learning_rate,
            warmup_ratio=0.03,
            weight_decay=0.01,
            logging_steps=args.logging_steps,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=args.save_total_limit,
            bf16=True,
            gradient_checkpointing=True,
            optim="adamw_torch_fused",
            report_to="none",
            seed=args.seed,
            data_seed=args.seed,
            remove_unused_columns=True,
            label_names=["labels"],
        ),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer, model=model, padding=True, pad_to_multiple_of=8, return_tensors="pt"
        ),
        exact_sampler=exact_sampler,
    )
    steps = math.ceil(draws_per_epoch / effective_batch)
    print(f"[{arm_tag}] optimizer steps/epoch={steps}", flush=True)
    trainer.train()
    trainer.save_model(str(output / "final"))
    tokenizer.save_pretrained(str(output / "final"))
    print(f"[{arm_tag}] done: {output}")


if __name__ == "__main__":
    main()
