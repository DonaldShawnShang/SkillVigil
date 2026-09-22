#!/usr/bin/env python3
"""Train Evidence-Coupled Verdict Training with vanilla preservation."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.eval_bags import checkpoint_training_provenance  # noqa: E402
from evaluation.eval_external_benign import (  # noqa: E402
    adapter_weights,
    load_reference_run,
)
from pipeline.common import (  # noqa: E402
    STAGE_CONTRACTS,
    fit_scoring_prompt,
    fit_training_example,
    iter_jsonl,
    sha256_file,
    verify_preflight_artifacts,
    write_json,
    write_jsonl,
)

from pipeline.common import schema_matches
from training.build_ecvt_pack import ECVT_PAIR_SCHEMA  # noqa: E402
from training.score_ecvt_teacher import TEACHER_SCHEMA  # noqa: E402
from training.train_sft import (  # noqa: E402
    ExactHierarchicalSampler,
    aligned_draw_count,
    load_arm,
    package_versions,
)

TRAINING_SCHEMA = "skillvigil-ecvt-training"
PAIR_VIEWS = (
    "full",
    "evidence_only",
    "evidence_removed",
    "random_only",
    "random_removed",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-ckpt", type=Path, required=True)
    parser.add_argument(
        "--allow-non-teacher-init",
        action="store_true",
        help=(
            "Allow ECVT to initialize from adapter weights other than the "
            "verdict-preservation teacher. This is an ablation-only escape hatch."
        ),
    )
    parser.add_argument("--teacher-margins", type=Path, required=True)
    parser.add_argument("--teacher-manifest", type=Path, required=True)
    parser.add_argument("--teacher-reference-run", type=Path, required=True)
    parser.add_argument("--pair-pack", type=Path, required=True)
    parser.add_argument("--pair-manifest", type=Path, required=True)
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=ROOT / "artifacts",
    )
    parser.add_argument(
        "--base",
        type=Path,
        default=ROOT / "models/Qwen3-1.7B",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--preservation-weight", type=float, default=1.0)
    parser.add_argument("--coupling-weight", type=float, default=0.5)
    parser.add_argument("--sufficiency-weight", type=float, default=0.25)
    parser.add_argument("--coupling-margin", type=float, default=1.5)
    parser.add_argument("--sufficiency-tolerance", type=float, default=0.25)
    parser.add_argument("--diagnostic-pairs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--overwrite-output", action="store_true")
    return parser.parse_args()


def verdict_token_ids(tokenizer: Any) -> dict[str, tuple[int, int]]:
    output: dict[str, tuple[int, int]] = {}
    for stage, contract in STAGE_CONTRACTS.items():
        negative = tokenizer(
            " " + contract["negative"], add_special_tokens=False
        )["input_ids"]
        positive = tokenizer(
            " " + contract["positive"], add_special_tokens=False
        )["input_ids"]
        if len(negative) != 1 or len(positive) != 1:
            raise ValueError(f"{stage} verdict candidates must each be one token")
        output[stage] = (negative[0], positive[0])
    return output


def verdict_target_position(
    labels: list[int],
    negative_id: int,
    positive_id: int,
) -> int:
    positions = [
        index
        for index, label in enumerate(labels)
        if label in {negative_id, positive_id}
    ]
    if len(positions) != 1 or positions[0] == 0:
        raise ValueError(f"expected one verdict target token, got positions={positions}")
    return positions[0]


def preservation_loss(
    student_margin: Any,
    teacher_margin: Any,
    temperature: float,
) -> Any:
    import torch.nn.functional as functional

    return functional.smooth_l1_loss(
        student_margin / temperature,
        teacher_margin / temperature,
    )


def coupling_objective(
    margins: dict[str, Any],
    teacher_full_margin: Any,
    temperature: float,
    operating_margin: float,
    coupling_margin: float,
    sufficiency_tolerance: float,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as functional

    comprehensiveness = (
        margins["random_removed"] - margins["evidence_removed"]
    ) / temperature
    evidence_specificity = (
        margins["evidence_only"] - margins["random_only"]
    ) / temperature
    sufficiency_gap = torch.abs(
        (margins["full"] - margins["evidence_only"]) / temperature
    )
    return {
        "comprehensiveness": comprehensiveness,
        "evidence_specificity": evidence_specificity,
        "sufficiency_gap": sufficiency_gap,
        "comprehensiveness_hinge": functional.relu(
            coupling_margin - comprehensiveness
        ),
        "evidence_specificity_hinge": functional.relu(
            coupling_margin - evidence_specificity
        ),
        "sufficiency_hinge": functional.relu(
            sufficiency_gap - sufficiency_tolerance
        ),
        "evidence_support": functional.softplus(
            -(margins["evidence_only"] - operating_margin) / temperature
        ),
        "pair_preservation": preservation_loss(
            margins["full"],
            teacher_full_margin,
            temperature,
        ),
    }


def validate_student_initialization(
    student_weights_sha256: str,
    teacher_weights_sha256: str,
    allow_non_teacher_init: bool,
) -> bool:
    matches = student_weights_sha256 == teacher_weights_sha256
    if not matches and not allow_non_teacher_init:
        raise ValueError(
            "ECVT must initialize from the verdict-preservation teacher; pass "
            "--allow-non-teacher-init only for an explicitly named ablation"
        )
    return matches


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.grad_accum <= 0:
        raise ValueError("epochs and grad accumulation must be positive")
    if any(
        value < 0
        for value in (
            args.preservation_weight,
            args.coupling_weight,
            args.sufficiency_weight,
        )
    ):
        raise ValueError("loss weights must be non-negative")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.overwrite_output:
        raise SystemExit(
            f"output directory is not empty: {output}; choose a new --output"
        )
    output.mkdir(parents=True, exist_ok=True)

    # Every model dependency is required to exist locally. This prevents a
    # relative base_model_name_or_path inherited from an older PEFT checkpoint
    # from causing network retries during load or save.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import torch
    from peft import PeftModel
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
        set_seed,
    )

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; ECVT training was not started")
    set_seed(args.seed)
    random.seed(args.seed)

    artifacts = args.artifacts.resolve()
    data_manifest = verify_preflight_artifacts(artifacts)
    data_build_id = str(data_manifest["data_build_id"])
    verdict_rows, verdict_weights, _, draws_per_epoch, loaded_build_id = load_arm(
        artifacts,
        "complete",
    )
    if loaded_build_id != data_build_id:
        raise ValueError("complete arm belongs to a different data build")
    effective_draws = aligned_draw_count(draws_per_epoch, args.grad_accum)
    steps_per_epoch = effective_draws // args.grad_accum
    planned_steps = steps_per_epoch * args.epochs
    total_steps = (
        min(planned_steps, args.max_steps)
        if args.max_steps > 0
        else planned_steps
    )
    if total_steps <= 0:
        raise ValueError("ECVT has no optimizer steps")

    pair_pack = args.pair_pack.resolve()
    pair_manifest_path = args.pair_manifest.resolve()
    pair_manifest = json.loads(pair_manifest_path.read_text(encoding="utf-8"))
    if not schema_matches(pair_manifest.get("schema_version"), ECVT_PAIR_SCHEMA):
        raise ValueError("unsupported ECVT pair manifest")
    if pair_manifest.get("data_build_id") != data_build_id:
        raise ValueError("ECVT pair pack belongs to a different data build")
    if pair_manifest.get("citation_targets_used") is not False:
        raise ValueError("ECVT pair pack used citation targets")
    if pair_manifest.get("restricted_inputs_used") != []:
        raise ValueError("ECVT pair pack used restricted inputs")
    if pair_manifest.get("output", {}).get("sha256") != sha256_file(pair_pack):
        raise ValueError("ECVT pair pack hash differs from its manifest")
    pairs = list(iter_jsonl(pair_pack))
    if not pairs or any(not schema_matches(row.get("schema_version"), ECVT_PAIR_SCHEMA) for row in pairs):
        raise ValueError("ECVT pair rows are empty or invalid")

    teacher_path = args.teacher_margins.resolve()
    teacher_manifest_path = args.teacher_manifest.resolve()
    teacher_manifest = json.loads(
        teacher_manifest_path.read_text(encoding="utf-8")
    )
    if not schema_matches(teacher_manifest.get("schema_version"), TEACHER_SCHEMA):
        raise ValueError("unsupported ECVT teacher manifest")
    if teacher_manifest.get("data_build_id") != data_build_id:
        raise ValueError("ECVT teacher margins belong to a different data build")
    if teacher_manifest.get("verdict_labels_used_for_scoring") is not False:
        raise ValueError("ECVT teacher scoring was not label blind")
    if teacher_manifest.get("output", {}).get("sha256") != sha256_file(
        teacher_path
    ):
        raise ValueError("ECVT teacher margin hash differs from its manifest")
    teacher_margins = {
        str(row["sample_id"]): float(row["margin"])
        for row in iter_jsonl(teacher_path)
    }
    verdict_ids = {str(row["sample_id"]) for row in verdict_rows}
    if set(teacher_margins) != verdict_ids:
        raise ValueError("teacher margins do not cover complete-arm verdict rows")

    base = args.base.resolve()
    base_config_hash = sha256_file(base / "config.json")
    teacher_checkpoint = Path(str(teacher_manifest["checkpoint"])).resolve()
    teacher_weights_hash = str(teacher_manifest["checkpoint_weights_sha256"])
    reference_metrics, post_calibrator, reference_metrics_path = load_reference_run(
        args.teacher_reference_run,
        data_build_id=data_build_id,
        checkpoint_weights_sha256=teacher_weights_hash,
        base_config_sha256=base_config_hash,
    )
    calibrators = reference_metrics["calibrators"]
    for stage in ("PRE", "POST"):
        if stage not in calibrators:
            raise ValueError(f"teacher reference run lacks {stage} calibrator")
    post_temperature = float(post_calibrator["temperature"])
    post_bias = float(post_calibrator["bias"])
    post_threshold = float(post_calibrator["threshold"])
    post_operating_margin = post_bias + post_temperature * math.log(
        post_threshold / (1.0 - post_threshold)
    )

    student_checkpoint = args.student_ckpt.resolve()
    student_weights = adapter_weights(student_checkpoint)
    student_weights_hash = sha256_file(student_weights)
    student_teacher_match = validate_student_initialization(
        student_weights_hash,
        teacher_weights_hash,
        args.allow_non_teacher_init,
    )
    student_provenance = checkpoint_training_provenance(
        student_checkpoint,
        data_build_id,
        allow_legacy=False,
    )

    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    token_ids = verdict_token_ids(tokenizer)
    tokenizer.padding_side = "right"
    replay: list[dict[str, Any]] = []
    truncations: dict[str, int] = {"PRE": 0, "POST": 0}
    for row in verdict_rows:
        input_ids, labels, fitted_user = fit_training_example(
            tokenizer,
            row["system"],
            row["user"],
            row["assistant"],
            args.max_length,
        )
        stage = str(row["stage"])
        if fitted_user != row["user"]:
            truncations[stage] += 1
        negative_id, positive_id = token_ids[stage]
        replay.append(
            {
                "sample_id": str(row["sample_id"]),
                "stage": stage,
                "input_ids": input_ids,
                "labels": labels,
                "verdict_position": verdict_target_position(
                    labels,
                    negative_id,
                    positive_id,
                ),
            }
        )

    base_model = AutoModelForCausalLM.from_pretrained(
        base,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(
        base_model,
        student_checkpoint,
        is_trainable=True,
    )
    base_model.config._name_or_path = str(base)
    for peft_config in model.peft_config.values():
        peft_config.base_model_name_or_path = str(base)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    model.to("cuda")
    model.print_trainable_parameters()
    device = model.device

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        fused=True,
    )
    warmup_steps = math.floor(args.warmup_ratio * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    missing_pair_teacher = {
        str(row["sample_id"]) for row in pairs
    }.difference(teacher_margins)
    if missing_pair_teacher:
        raise ValueError("ECVT pair rows lack vanilla teacher margins")

    def pair_margins(pair: dict[str, Any]) -> dict[str, Any]:
        tokenizer.padding_side = "left"
        prompts: list[str] = []
        for view in PAIR_VIEWS:
            prompt, _ = fit_scoring_prompt(
                tokenizer,
                str(pair["system"]),
                str(pair[f"{view}_user"]),
                STAGE_CONTRACTS["POST"]["prefix"],
                args.max_length,
            )
            prompts.append(prompt)
        batch = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(device)
        logits = model(**batch, logits_to_keep=1).logits[:, -1, :].float()
        negative_id, positive_id = token_ids["POST"]
        return {
            view: logits[index, positive_id] - logits[index, negative_id]
            for index, view in enumerate(PAIR_VIEWS)
        }

    diagnostic_pairs = pairs[: min(args.diagnostic_pairs, len(pairs))]

    def diagnostic_snapshot() -> dict[str, float]:
        model.eval()
        values: dict[str, list[float]] = {
            "comprehensiveness": [],
            "evidence_specificity": [],
            "sufficiency_gap": [],
            "pair_preservation": [],
        }
        with torch.inference_mode():
            for pair in diagnostic_pairs:
                margins = pair_margins(pair)
                teacher = torch.tensor(
                    teacher_margins[str(pair["sample_id"])],
                    dtype=torch.float32,
                    device=device,
                )
                components = coupling_objective(
                    margins,
                    teacher,
                    post_temperature,
                    post_operating_margin,
                    args.coupling_margin,
                    args.sufficiency_tolerance,
                )
                for key in values:
                    values[key].append(float(components[key]))
        model.train()
        return {key: statistics.fmean(items) for key, items in values.items()}

    before_diagnostic = diagnostic_snapshot()
    run_config = {
        "schema_version": TRAINING_SCHEMA,
        "objective": "evidence_coupled_verdict_training_with_preservation",
        "data_build_id": data_build_id,
        "arm": "complete",
        "student_initialization": str(student_checkpoint),
        "student_initialization_weights_sha256": student_weights_hash,
        "student_teacher_weights_match": student_teacher_match,
        "allow_non_teacher_init": args.allow_non_teacher_init,
        **student_provenance,
        "teacher_checkpoint": str(teacher_checkpoint),
        "teacher_checkpoint_weights_sha256": teacher_weights_hash,
        "teacher_reference_run": str(args.teacher_reference_run.resolve()),
        "teacher_reference_metrics_sha256": sha256_file(reference_metrics_path),
        "pair_pack": str(pair_pack),
        "pair_pack_sha256": sha256_file(pair_pack),
        "pair_manifest_sha256": sha256_file(pair_manifest_path),
        "citation_targets_used_for_coupling": False,
        "restricted_inputs_used_for_coupling": [],
        "teacher_margins": str(teacher_path),
        "teacher_margins_sha256": sha256_file(teacher_path),
        "teacher_manifest_sha256": sha256_file(teacher_manifest_path),
        "base_model": str(base),
        "base_config_sha256": base_config_hash,
        "verdict_rows": len(verdict_rows),
        "pair_rows": len(pairs),
        "draws_per_epoch": draws_per_epoch,
        "effective_draws_per_epoch": effective_draws,
        "steps_per_epoch": steps_per_epoch,
        "planned_steps": planned_steps,
        "total_steps": total_steps,
        "post_teacher_temperature": post_temperature,
        "post_teacher_bias": post_bias,
        "post_teacher_threshold": post_threshold,
        "post_teacher_operating_margin": post_operating_margin,
        "tokenizer_truncations": truncations,
        "before_diagnostic": before_diagnostic,
        "code_sha256": {
            "train_ecvt.py": sha256_file(Path(__file__)),
            "pipeline/common.py": sha256_file(ROOT / "pipeline/common.py"),
            "training/train_sft.py": sha256_file(ROOT / "training/train_sft.py"),
        },
        "package_versions": package_versions(
            ("torch", "transformers", "peft")
        ),
        "cuda": {
            "name": torch.cuda.get_device_name(0),
            "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        },
        "hyperparameters": {
            key: value
            for key, value in vars(args).items()
            if isinstance(value, (str, int, float, bool))
        },
    }
    write_json(output / "run_config.json", run_config)
    print(
        json.dumps(
            {
                "total_steps": total_steps,
                "verdict_rows": len(verdict_rows),
                "pair_rows": len(pairs),
                "before_diagnostic": before_diagnostic,
            },
            indent=2,
        ),
        flush=True,
    )

    logs: list[dict[str, Any]] = []
    global_step = 0
    for epoch in range(args.epochs):
        if global_step >= total_steps:
            break
        sampler = ExactHierarchicalSampler(
            verdict_rows,
            verdict_weights,
            effective_draws,
            args.seed,
        )
        sampler.set_epoch(epoch)
        replay_schedule = list(iter(sampler))
        pair_indices = list(range(len(pairs)))
        random.Random(args.seed + epoch).shuffle(pair_indices)
        for epoch_step in range(steps_per_epoch):
            if global_step >= total_steps:
                break
            optimizer.zero_grad(set_to_none=True)
            replay_ce_values: list[float] = []
            replay_preservation_values: list[float] = []
            start = epoch_step * args.grad_accum
            stop = start + args.grad_accum
            for replay_index in replay_schedule[start:stop]:
                item = replay[replay_index]
                input_ids = torch.tensor(
                    [item["input_ids"]], dtype=torch.long, device=device
                )
                labels = torch.tensor(
                    [item["labels"]], dtype=torch.long, device=device
                )
                attention_mask = torch.ones_like(input_ids)
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                ce_loss = outputs.loss
                position = int(item["verdict_position"])
                negative_id, positive_id = token_ids[item["stage"]]
                verdict_logits = outputs.logits[0, position - 1, :].float()
                student_margin = (
                    verdict_logits[positive_id] - verdict_logits[negative_id]
                )
                teacher_margin = torch.tensor(
                    teacher_margins[item["sample_id"]],
                    dtype=torch.float32,
                    device=device,
                )
                stage_temperature = float(
                    calibrators[item["stage"]]["temperature"]
                )
                replay_preservation = preservation_loss(
                    student_margin,
                    teacher_margin,
                    stage_temperature,
                )
                replay_loss = (
                    ce_loss + args.preservation_weight * replay_preservation
                ) / args.grad_accum
                replay_loss.backward()
                replay_ce_values.append(float(ce_loss.detach()))
                replay_preservation_values.append(
                    float(replay_preservation.detach())
                )
                del outputs, input_ids, labels, attention_mask

            pair = pairs[pair_indices[epoch_step % len(pair_indices)]]
            margins = pair_margins(pair)
            pair_teacher = torch.tensor(
                teacher_margins[str(pair["sample_id"])],
                dtype=torch.float32,
                device=device,
            )
            components = coupling_objective(
                margins,
                pair_teacher,
                post_temperature,
                post_operating_margin,
                args.coupling_margin,
                args.sufficiency_tolerance,
            )
            coupling_loss = 0.5 * (
                components["comprehensiveness_hinge"]
                + components["evidence_specificity_hinge"]
            )
            sufficiency_loss = 0.5 * (
                components["sufficiency_hinge"]
                + components["evidence_support"]
            )
            pair_loss = (
                args.coupling_weight * coupling_loss
                + args.sufficiency_weight * sufficiency_loss
                + args.preservation_weight * components["pair_preservation"]
            )
            pair_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                args.max_grad_norm,
            )
            optimizer.step()
            scheduler.step()
            global_step += 1
            log = {
                "step": global_step,
                "epoch": epoch,
                "replay_ce": statistics.fmean(replay_ce_values),
                "replay_preservation": statistics.fmean(
                    replay_preservation_values
                ),
                "coupling_loss": float(coupling_loss.detach()),
                "sufficiency_loss": float(sufficiency_loss.detach()),
                "pair_preservation": float(
                    components["pair_preservation"].detach()
                ),
                "comprehensiveness": float(
                    components["comprehensiveness"].detach()
                ),
                "evidence_specificity": float(
                    components["evidence_specificity"].detach()
                ),
                "sufficiency_gap": float(
                    components["sufficiency_gap"].detach()
                ),
                "pair_loss": float(pair_loss.detach()),
                "grad_norm": float(grad_norm),
                "learning_rate": float(scheduler.get_last_lr()[0]),
                "pair_id": pair["pair_id"],
            }
            logs.append(log)
            if global_step % args.logging_steps == 0 or global_step == total_steps:
                print("[ecvt] " + json.dumps(log, sort_keys=True), flush=True)

    after_diagnostic = diagnostic_snapshot()
    run_config["after_diagnostic"] = after_diagnostic
    run_config["completed_steps"] = global_step
    write_json(output / "run_config.json", run_config)
    write_jsonl(output / "training_log.jsonl", logs)
    final = output / "final"
    model.save_pretrained(final)
    tokenizer.save_pretrained(final)
    print(
        json.dumps(
            {
                "completed_steps": global_step,
                "before_diagnostic": before_diagnostic,
                "after_diagnostic": after_diagnostic,
                "final": str(final),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
