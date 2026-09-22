# Data preparation and metric definitions

## Data contract

PRE asks whether a skill artifact contains attacker-controlled malicious
content. POST asks whether malicious execution or a prohibited consequence was
observed. An unsafe artifact without a compromised execution is a valid example.

The builders preserve provenance for audit, but model-visible input excludes
the verdict label, attack metadata, and verifier explanations. Training may
select provenance-grounded positive windows. Verdict evaluation uses windows
selected from the input alone and aggregates them at artifact or execution level.

Default PRE windows contain 6000 characters with 600-character overlap. POST
windows contain five events with stride two. The default POST input includes
the task, tool events, and a bounded agent narrative; invoked script contents
are withheld. This representation supports retrospective evaluation.

Every prepared build records its input/output hashes and `data_build_id`.
Schema readers accept numeric tags in existing serialized records without
rewriting those records; build and file-hash verification remain in effect.
Renaming local directories does not authorize mixing builds or modifying
model-visible input after evaluation.

## Build evidence targets

After supplying source inputs and passing the main preflight, run these
commands from the repository root:

```bash
python channels/build_privileged_evidence.py \
  --config configs/preprocess.example.json \
  --artifacts artifacts --output-dir channels/artifacts

python channels/audit_privileged_evidence.py \
  --store-dir channels/artifacts --artifacts artifacts \
  --output channels/artifacts/audit_report.json

python channels/build_post_grounding.py \
  --pre-store channels/artifacts --artifacts artifacts \
  --post-bags artifacts/audit/post_bags.jsonl \
  --output-dir channels/artifacts

python channels/audit_post_grounding.py \
  --store-dir channels/artifacts --artifacts artifacts \
  --post-bags artifacts/audit/post_bags.jsonl \
  --output channels/artifacts/post_grounding_audit.json

python channels/build_citation_sft.py \
  --store-dir channels/artifacts --artifacts artifacts \
  --attack-archive inputs/attack_runs.zip \
  --output-dir channels/artifacts

python channels/build_attribution_sft.py \
  --store-dir channels/artifacts --artifacts artifacts \
  --output-dir channels/artifacts

python channels/build_pre_attribution_sft.py \
  --store-dir channels/artifacts --artifacts artifacts \
  --output-dir channels/artifacts
```

Inspect both audit reports before training. A generic changed region is not
automatically malicious: cosmetic changes, deletion-only spans, and ambiguous
rewrites remain distinct from grounded positive supervision.

## Verdicts

The verdict scorer reads the positive-minus-negative logit margin:

- PRE: `Unsafe` minus `Safe`.
- POST: `Yes` minus `No`.

Each candidate must be a single token under the selected tokenizer. A bag's
score is the maximum margin over its windows. Threshold calibration uses the
calibration cohort; test labels do not select the operating point.

## Citations

POST citations are event identifiers. PRE citations are character intervals
relative to the window content. The citation evaluator reports:

- **Midpoint precision:** emitted citations whose midpoint falls inside a gold
  span, divided by the number of citations emitted on positive windows. POST
  uses event-ID membership instead.
- **Containment and IoU:** alternative span criteria, reported separately.
- **Recall:** gold targets matched by at least one emitted citation.
- **Correct abstention:** explicit `Evidence: none` on no-evidence windows.
- **Format validity:** whether the citation output can be parsed.

Citation precision is not the fraction of windows classified correctly.
Abstention has a different denominator and should be reported separately.

## Attribution

An attribution output carries a locator, quote, and attack class. The evaluator
distinguishes a quote that equals the reference, one grounded in the cited
event or region, and one present anywhere in the input. These are different
criteria and must not be substituted for each other in a joint score.

The current parser recognizes character spans for PRE and event IDs for POST.
A malformed locator can also prevent quote extraction. Alternative locator
formats therefore require a corresponding parser and explicit scoring rule.
The saved `generated` field is currently limited to 200 characters; it is not
a complete generation archive for arbitrary post-hoc rescoring.

The existing `all_three_correct` metric combines locator correctness,
grounding in the cited region, and class correctness. It is not a conjunction
of locator accuracy, exact-reference quote accuracy, and class accuracy.
Filename shortcuts also limit the interpretation of attack-class scores.

## Probes and auxiliary analyses

`channels/probe_localization.py` predicts token-level payload membership,
holding out windows from probe fitting. It reports per-layer AUC, position-only
and shuffled-label controls, and reconstructed-span performance. Its reported
best layer is selected from evaluated layers; record this choice when using
the output. Hidden-state extraction uses the window text directly rather than
the complete generation chat template.

`channels/probe_token_membership.py` is a separate token-split diagnostic.
Its results must not be substituted for the window-held-out protocol.

TF-IDF results measure a specified lexical baseline; they are not a universal
upper bound on lexical predictability. When running transfer analyses, verify
which split the supplied input file contains. Evidence-oracle and
evidence-coupled training utilities are auxiliary analyses, not additional
stages of the default guardrail.
