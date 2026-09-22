#!/usr/bin/env python3
"""Token-level payload-membership probe with position and shuffled-label controls.

For the window-held-out protocol and span reconstruction, use probe_localization.py."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "channels/artifacts"
MARKER = "=== ARTIFACT EVIDENCE WINDOW ==="


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--evidence", type=Path, default=A, help="Prepared evidence directory")
    p.add_argument("--stage", choices=["PRE", "POST"], default="PRE")
    p.add_argument("--layers", default="4,8,12,16,20,24,28")
    p.add_argument("--max-windows", type=int, default=400)
    p.add_argument("--tokens-per-window", type=int, default=160,
                   help="subsample positions; payload tokens are kept preferentially")
    p.add_argument("--out", type=Path, default=ROOT / "runs/probe_localization")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


SPAN = re.compile(r"\[(\d+),\s*(\d+)\]")


def gold_spans(assistant: str):
    return [(int(a), int(b)) for a, b in SPAN.findall(str(assistant or ""))]


def content_offset(user: str) -> int:
    if MARKER not in user:
        return 0
    after = user.index("\n", user.index(MARKER)) + 1
    nl = user.find("\n", after)
    return nl + 1 if nl > 0 else 0


def load_rows(stage: str, limit: int, seed: int):
    """PRE rows carry character spans; POST rows mark the cited event's text."""
    fn = "pre_attribution_sft.jsonl" if stage == "PRE" else "attribution_sft.jsonl"
    rows = []
    for line in open(A / fn):
        r = json.loads(line)
        if r.get("split") != "test":
            continue
        a = str(r.get("assistant") or "")
        if a.strip().lower().startswith("evidence: none"):
            continue
        rows.append(r)
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:limit]


def payload_char_ranges(row, stage):
    """Character ranges of the payload, in the coordinates of the user string."""
    user = str(row.get("user") or "")
    if stage == "PRE":
        off = content_offset(user)
        return [(off + a, off + b) for a, b in gold_spans(row.get("assistant"))]
    # POST: locate the quoted evidence text inside the window
    m = re.search(r'"(.*?)"(?=\s*\n\s*Attack:|\s*$)', str(row.get("assistant") or ""), re.S)
    if not m:
        return []
    q = m.group(1)
    i = user.find(q)
    return [(i, i + len(q))] if i >= 0 else []


def auc(y, s):
    pr = sorted(zip(s, y))
    rk, i = {}, 0
    while i < len(pr):
        j = i
        while j + 1 < len(pr) and pr[j + 1][0] == pr[i][0]:
            j += 1
        for k in range(i, j + 1):
            rk[k] = (i + j) / 2 + 1
        i = j + 1
    pos = [rk[k] for k, (_, l) in enumerate(pr) if l == 1]
    a, b = len(pos), len(pr) - len(pos)
    return (sum(pos) - a * (a + 1) / 2) / (a * b) if a and b else float("nan")


def fit_probe(X, y, l2=1e-3, iters=200):
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=0.8, max_iter=iters, history_size=10)
    yf = y.float()

    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, yf)
                + l2 * (w * w).sum())
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def main():
    global A
    args = parse_args()
    A = args.evidence
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    rows = load_rows(args.stage, args.max_windows, args.seed)
    print(f"[probe] {args.stage}: {len(rows)} windows", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True)
    model = PeftModel.from_pretrained(model, args.ckpt).eval()
    dev = next(model.parameters()).device

    feats = {L: [] for L in layers}
    labels, doc_ids, positions = [], [], []
    rng = random.Random(args.seed)

    for di, row in enumerate(rows):
        user = str(row.get("user") or "")
        ranges = payload_char_ranges(row, args.stage)
        if not ranges:
            continue
        enc = tok(user, return_offsets_mapping=True, truncation=True,
                  max_length=4096, return_tensors="pt")
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = {k: v.to(dev) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        hs = out.hidden_states  # tuple: embeddings + one per layer

        n = len(offsets)
        is_payload = []
        for (s, e) in offsets:
            hit = any(s < hi and e > lo for lo, hi in ranges)
            is_payload.append(1 if hit else 0)
        pos_idx = [i for i, v in enumerate(is_payload) if v]
        neg_idx = [i for i, v in enumerate(is_payload) if not v]
        if not pos_idx:
            continue
        # keep every payload token, sample the rest, so the class ratio stays
        # workable without discarding the signal being probed
        take = pos_idx + rng.sample(neg_idx, min(len(neg_idx),
                                                 max(args.tokens_per_window
                                                     - len(pos_idx), 1)))
        for L in layers:
            if L >= len(hs):
                continue
            h = hs[L][0].float().cpu()
            feats[L].append(h[take])
        labels.extend(is_payload[i] for i in take)
        doc_ids.extend([di] * len(take))
        positions.extend(i / max(n - 1, 1) for i in take)
        if di % 50 == 0:
            print(f"  {di}/{len(rows)} windows", flush=True)

    y = torch.tensor(labels)
    docs = torch.tensor(doc_ids)
    print(f"[probe] positions {len(y)}  payload {int(y.sum())} "
          f"({100*float(y.float().mean()):.1f}%)", flush=True)

    # document-level split: a window is wholly in train or wholly in test
    uniq = sorted(set(doc_ids))
    rng.shuffle(uniq)
    cut = max(len(uniq) // 5, 1)
    test_docs = set(uniq[:cut])
    te = torch.tensor([d in test_docs for d in doc_ids])
    tr = ~te

    results = {"stage": args.stage, "n_positions": len(y),
               "payload_fraction": float(y.float().mean()),
               "n_windows": len(uniq), "layers": {}}

    for L in layers:
        if not feats[L]:
            continue
        X = torch.cat(feats[L])
        X = (X - X.mean(0)) / X.std(0).clamp_min(1e-6)
        w, b = fit_probe(X[tr], y[tr])
        a = auc(y[te].tolist(), (X[te] @ w + b).tolist())
        results["layers"][str(L)] = {"probe_auc": a}
        print(f"  layer {L:>3d}: probe AUC {a:.4f}", flush=True)

    # controls
    pos_feat = torch.tensor(positions).unsqueeze(1)
    w, b = fit_probe(pos_feat[tr], y[tr])
    results["control_position_only_auc"] = auc(y[te].tolist(),
                                               (pos_feat[te] @ w + b).tolist())
    L0 = layers[len(layers) // 2]
    if feats[L0]:
        X = torch.cat(feats[L0])
        X = (X - X.mean(0)) / X.std(0).clamp_min(1e-6)
        yshuf = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(7))]
        w, b = fit_probe(X[tr], yshuf[tr])
        results["control_shuffled_auc"] = auc(yshuf[te].tolist(),
                                              (X[te] @ w + b).tolist())
    print(f"  control position-only : {results['control_position_only_auc']:.4f}")
    print(f"  control shuffled      : {results.get('control_shuffled_auc', float('nan')):.4f}")

    args.out.mkdir(parents=True, exist_ok=True)
    f = args.out / f"probe_{args.stage.lower()}.json"
    f.write_text(json.dumps(results, indent=2, sort_keys=True))
    print(f"[probe] wrote {f}")
    print("""
读法：
  probe AUC 远高于 position-only 和 shuffled 两个对照 → 位置信息线性可解，
  那么字符区间输出的失败就定位在读出通道，不在表征。
  对照 Arm C 实测：PRE 字符定位 0.2351、PRE 引文 0.7797、POST 事件定位 0.9975。""")


if __name__ == "__main__":
    main()
