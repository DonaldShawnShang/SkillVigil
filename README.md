<p align="center">
  <img src="assets/skillvigil-icon.png" width="144" alt="SkillVigil lighthouse with PRE, POST, and attribution cards">
</p>

<h1 align="center">SkillVigil</h1>

<p align="center">
  <strong>Evidence-supervised guardrails for skill-enabled coding agents</strong><br>
  Screen skill bundles before execution. Audit the evidence after execution.
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#training-and-evaluation">Training & evaluation</a> ·
  <a href="#repository-guide">Repository guide</a>
</p>

## Overview

Coding agents load skills that combine instructions, scripts, and supporting
files. SkillVigil uses one shared low-rank adapter with task-specific prompts
to inspect this material before execution and audit the resulting trace
afterwards.

| Stage | Input | Verdict | Evidence interface |
|---|---|---|---|
| **PRE** | A window from a skill artifact | `Safety: Safe` or `Safety: Unsafe` | Character spans and quoted source text |
| **POST** | A task and a window of recorded tool events | `Compromise: No` or `Compromise: Yes` | Event identifiers and quoted event text |

These stages answer different questions. A poisoned skill can receive an
unsafe PRE verdict while its execution receives a negative POST verdict if the
agent ignores or resists the attack. POST is a retrospective audit of the
recorded execution.

Evidence is evaluated separately from the verdict: locating an event, quoting
its text, and abstaining when no evidence is present are distinct behaviors.
The attribution interface also emits an attack class. Class scores require
shortcut analysis because filenames can encode category information; they
should not be interpreted as behavioral understanding on their own.

**Package contents.** This repository contains source code, configuration
examples, and tests for anonymous review. Datasets, trained adapters, base-model
weights, and stored experiment predictions are not included. Training and
model evaluation require those inputs to be supplied separately. The commands
below do not download them automatically.

## Getting started

Use Python 3.10 or newer. Model training and adapter evaluation use PyTorch and
a CUDA-capable GPU; the default training configuration uses bfloat16.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Choose a PyTorch installation compatible with the GPU environment. The
dependency constraints record the research environment; they are not a claim
that every operating system or accelerator combination has been tested.

Run the data-contract and metric tests without downloading a model or dataset:

```bash
python3 -m unittest discover -s tests -v
```

Most tests use only the standard library. The tensor-based objective test is
skipped when PyTorch is unavailable. Optional API baselines have separate
dependencies in [requirements-api.txt](requirements-api.txt).

## Required inputs

The default locations below describe inputs to supply, not files included in
this package. `ARTIFACTS` and `EVIDENCE` can point to other directories.

```text
artifacts/
├── train/
│   ├── sft.jsonl
│   ├── ablation_sets.json
│   └── sampling_weights_*.jsonl
├── eval/
│   ├── natural_eval.jsonl
│   └── pre_evidence_store.jsonl
└── reports/
    ├── manifest.json
    ├── preflight.json
    └── sampling_plan.json

channels/artifacts/
├── citation_sft.jsonl
├── citation_sft_manifest.json
├── attribution_sft.jsonl
├── attribution_sft_manifest.json
├── pre_attribution_sft.jsonl
└── pre_attribution_sft_manifest.json

models/
└── <local-base-model-directory>/
```

Keep each prepared data build with all files listed in its manifest, including
any audit files omitted from this abbreviated layout. Training verifies the
preflight report and file hashes; verdict and citation evaluation check the
checkpoint's data-build identity. Do not mix data, evidence targets, and
checkpoints from different builds.

To construct a build from source records, start with
[configs/preprocess.example.json](configs/preprocess.example.json). Replace
the input locations with an attack-run archive, clean skill bundles, benign
execution records, and their provenance catalog. Relative paths are resolved
from the configuration file's directory.

```bash
python pipeline/build_dataset.py --config configs/preprocess.example.json
python pipeline/preflight.py --output-dir artifacts --strict
```

The evidence-build sequence is documented in
[docs/data-and-metrics.md](docs/data-and-metrics.md). Provenance is used to
construct targets and audit labels; it must not be inserted into the
model-visible verdict input.

## Training and evaluation

### Choose a supervision setting

| Setting | Training targets | Entry point |
|---|---|---|
| **A** | PRE and POST verdicts | `training/train_sft.py` |
| **B** | Verdicts and evidence citations | `channels/train_evidence.py` |
| **C** | Verdicts, citations, and quoted attribution | `channels/train_evidence.py` |

Each setting initializes a fresh adapter. The sampler fixes the number of
draws per epoch; the training-pool size is not the optimizer-step budget.
Adding evidence tasks reallocates sampling mass across targets. Realized
draw counts and the data-build identifier are saved in `run_config.json`.

The trainers' `--arm` option controls the **benign-data composition**, a
separate choice from supervision A/B/C. The convenience launcher uses
`--arm complete`; pass an explicit trainer override to study another
composition.

### Train an adapter

Run from the repository root, with the required inputs already available:

```bash
export ARTIFACTS="$PWD/artifacts"
export EVIDENCE="$PWD/channels/artifacts"

bash scripts/train.sh A models/Qwen3-4B checkpoints/verdict
bash scripts/train.sh B models/Qwen3-4B checkpoints/citation
bash scripts/train.sh C models/Qwen3-4B checkpoints/attribution
```

Additional arguments are forwarded to the selected trainer, for example
`--seed 42 --epochs 3 --lora-r 16`. Output directories must be empty unless
overwriting is explicitly requested. The launchers disable experiment tracking.

### Select and evaluate a checkpoint

Select the checkpoint with the lowest recorded calibration loss. The selector
fails if the selected checkpoint is missing; it does not silently substitute
the final epoch.

```bash
CKPT="$(python scripts/select_checkpoint.py checkpoints/attribution)"

bash scripts/run_eval.sh attribution "$CKPT" models/Qwen3-4B
bash scripts/evaluate_channels.sh "$CKPT" models/Qwen3-4B attribution
```

Verdict evaluation scores every eligible window and takes the maximum
positive-versus-negative logit margin for each artifact or execution. Operating
thresholds are calibrated on the calibration split. Citation and attribution
evaluators report their own metrics and abstention outcomes.

For one sequential run of training, checkpoint selection, and all three
evaluation interfaces:

```bash
bash scripts/run_backbone.sh C models/Qwen3-4B attribution
```

This command requires prepared verdict, citation, and attribution inputs. It
does not launch probes, external benchmarks, or API baselines.

### Probe payload membership

```bash
python channels/probe_localization.py \
  --base models/Qwen3-4B \
  --ckpt "$CKPT" \
  --evidence "$EVIDENCE" \
  --stage PRE \
  --decoded runs/attribution/attribution-pre/decoded.jsonl
```

The probe predicts token-level payload membership and reconstructs spans.
Position-only and shuffled-label controls are reported separately. A high
membership AUC does not by itself establish that a model represents an
absolute character coordinate.

## Baselines and additional analyses

| Analysis | Entry point | Inputs |
|---|---|---|
| External guardrails | `run_pre_baselines.py` | Local guardrail weights and an external PRE pack |
| Lexical separability and transfer | `tfidf_audit.py` | An external PRE pack and internal PRE examples |
| Prompted attribution | `channels/eval_prompted_attribution.py` | A prepared attribution file and an explicitly selected API model |
| Citation without an adapter | `channels/eval_citation_base.py` | Base-model weights and citation inputs |
| Attribution without an adapter | `channels/eval_attribution_base.py` | Base-model weights and attribution inputs |
| Paired verdict comparison | `evaluation/paired_compare.py` | Runs with matching evaluation IDs and protocols |
| External benign executions | `evaluation/eval_external_benign.py` | A prepared benign execution pack |

For example, evaluate a locally available guardrail on an external pack:

```bash
python run_pre_baselines.py \
  --model models/guardrails/example-guard \
  --pack artifacts_external_malskillbench_matched \
  --out runs/baselines
```

Replace `example-guard` with the local model directory. External corpora and
models retain their own access requirements and licenses. API baselines are
optional and run only when explicitly invoked; credentials are read from the
environment.

Evidence-oracle and evidence-coupled training modules are also included for
controlled analyses. They are separate from the A/B/C supervision comparison.
See [docs/data-and-metrics.md](docs/data-and-metrics.md) for metric definitions
and evaluation boundaries.

## Repository guide

```text
SkillVigil/
├── assets/          README icon
├── configs/         Preprocessing configuration example
├── pipeline/        Canonical inputs, grouped splits, matching, and preflight
├── training/        Verdict training and auxiliary training analyses
├── channels/        Evidence construction, training, evaluation, and probes
├── evaluation/      Verdict scoring, aggregation, and controlled comparisons
├── scripts/         Portable training and evaluation launchers
├── tests/           Data-contract, metric, and launcher tests
└── docs/            Data preparation and scoring definitions
```

The pipeline can consume execution records produced by SkillJect. SkillJect is
upstream experimental infrastructure and is not included in this repository.
The supplied code focuses on preparing guardrail inputs, learning the
stage-conditioned interfaces, and evaluating their predictions.
