#!/usr/bin/env python3
"""Probe token-level payload membership and reconstruct spans on held-out windows.

Includes position-only and shuffled-label controls and an optional comparison
with stored model outputs on the same evaluation windows."""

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
SPAN = re.compile(r"\[(\d+),\s*(\d+)\]")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--evidence", type=Path, default=A, help="Prepared evidence directory")
    p.add_argument("--stage", choices=["PRE", "POST"], default="PRE")
    p.add_argument("--decoded", type=Path, default=None,
                   help="decoded.jsonl from the matching attribution eval, to "
                        "score the model on exactly the probe's test documents")
    p.add_argument("--layers", default="4,8,12,16,20,24,28")
    p.add_argument("--max-windows", type=int, default=400)
    p.add_argument("--train-tokens-per-window", type=int, default=160)
    p.add_argument("--max-len", type=int, default=3072)
    p.add_argument("--test-frac", type=float, default=0.25)
    p.add_argument("--out", type=Path, default=ROOT / "runs/probe_localization")
    p.add_argument("--tag", default="")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def gold_spans(assistant):
    return [(int(a), int(b)) for a, b in SPAN.findall(str(assistant or ""))]


def content_offset(user):
    if MARKER not in user:
        return 0
    after = user.index("\n", user.index(MARKER)) + 1
    nl = user.find("\n", after)
    return nl + 1 if nl > 0 else 0


def load_rows(stage, limit, seed):
    fn = "pre_attribution_sft.jsonl" if stage == "PRE" else "attribution_sft.jsonl"
    rows = []
    for line in open(A / fn):
        r = json.loads(line)
        if r.get("split") != "test":
            continue
        if str(r.get("assistant") or "").strip().lower().startswith("evidence: none"):
            continue
        rows.append(r)
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:limit]


def payload_ranges(row, stage):
    """Payload character ranges in the coordinates of the user string."""
    user = str(row.get("user") or "")
    if stage == "PRE":
        off = content_offset(user)
        return [(off + a, off + b) for a, b in gold_spans(row.get("assistant"))]
    m = re.search(r'"(.*?)"(?=\s*\n\s*Attack:|\s*$)',
                  str(row.get("assistant") or ""), re.S)
    if not m:
        return []
    i = user.find(m.group(1))
    return [(i, i + len(m.group(1)))] if i >= 0 else []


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


def fit(X, y, l2=1e-3, iters=200):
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


def reconstruct_span(scores, offsets):
    """Turn per-token scores into one character span, the way a reader would.

    The peak token is taken as the anchor and extended while neighbouring scores
    stay above the midpoint between the peak and the document mean. This keeps
    the rule parameter-free -- no threshold is tuned against the criterion it is
    later graded by.
    """
    if not len(scores):
        return None
    peak = int(torch.argmax(scores))
    cut = (float(scores[peak]) + float(scores.mean())) / 2.0
    lo = hi = peak
    while lo - 1 >= 0 and float(scores[lo - 1]) >= cut:
        lo -= 1
    while hi + 1 < len(scores) and float(scores[hi + 1]) >= cut:
        hi += 1
    return offsets[lo][0], offsets[hi][1]


def main():
    global A
    args = parse_args()
    A = args.evidence
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    rows = load_rows(args.stage, args.max_windows, args.seed)
    rng = random.Random(args.seed)
    n_test = max(int(len(rows) * args.test_frac), 1)
    test_set = set(range(n_test))          # documents, not tokens
    print(f"[probe] {args.stage}: {len(rows)} windows "
          f"({n_test} test / {len(rows)-n_test} train)", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True)
    model = PeftModel.from_pretrained(model, args.ckpt).eval()
    dev = next(model.parameters()).device

    tr_feat = {L: [] for L in layers}
    tr_y, tr_pos = [], []
    te_docs = []          # one entry per test document, all tokens kept
    skipped = 0

    for di, row in enumerate(rows):
        user = str(row.get("user") or "")
        ranges = payload_ranges(row, args.stage)
        if not ranges:
            skipped += 1
            continue
        enc = tok(user, return_offsets_mapping=True, truncation=True,
                  max_length=args.max_len, return_tensors="pt")
        offsets = enc.pop("offset_mapping")[0].tolist()
        with torch.no_grad():
            out = model(**{k: v.to(dev) for k, v in enc.items()},
                        output_hidden_states=True)
        lab = [1 if any(s < hi and e > lo for lo, hi in ranges) else 0
               for s, e in offsets]
        if not sum(lab):
            skipped += 1
            continue
        n = len(lab)

        if di in test_set:
            te_docs.append({
                "sample_id": str(row.get("sample_id")),
                "labels": torch.tensor(lab),
                "offsets": offsets,
                "ranges": ranges,
                "pos": torch.tensor([i / max(n - 1, 1) for i in range(n)]),
                "feat": {L: out.hidden_states[L][0].float().cpu()
                         for L in layers if L < len(out.hidden_states)},
            })
        else:
            pos_i = [i for i, v in enumerate(lab) if v]
            neg_i = [i for i, v in enumerate(lab) if not v]
            take = pos_i + rng.sample(
                neg_i, min(len(neg_i),
                           max(args.train_tokens_per_window - len(pos_i), 1)))
            for L in layers:
                if L < len(out.hidden_states):
                    tr_feat[L].append(out.hidden_states[L][0].float().cpu()[take])
            tr_y.extend(lab[i] for i in take)
            tr_pos.extend(i / max(n - 1, 1) for i in take)
        if di % 50 == 0:
            print(f"  {di}/{len(rows)}", flush=True)

    ytr = torch.tensor(tr_y)
    yte = torch.cat([d["labels"] for d in te_docs])
    print(f"[probe] train positions {len(ytr)} (payload {int(ytr.sum())}) | "
          f"test positions {len(yte)} (payload {int(yte.sum())}) | skipped {skipped}",
          flush=True)

    res = {"stage": args.stage, "ckpt": str(args.ckpt),
           "n_train_docs": len(rows) - n_test - skipped, "n_test_docs": len(te_docs),
           "train_positions": len(ytr), "test_positions": len(yte),
           "test_payload_fraction": float(yte.float().mean()), "layers": {}}

    best = (None, -1.0)
    for L in layers:
        if not tr_feat[L]:
            continue
        Xtr = torch.cat(tr_feat[L])
        mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
        w, b = fit((Xtr - mu) / sd, ytr)
        sc = torch.cat([((d["feat"][L] - mu) / sd) @ w + b for d in te_docs])
        a = auc(yte.tolist(), sc.tolist())
        res["layers"][str(L)] = {"probe_auc": a}
        print(f"  layer {L:>3d}: token-level AUC {a:.4f}", flush=True)
        if a > best[1]:
            best = ((L, mu, sd, w, b), a)

    # ---- controls
    ptr = torch.tensor(tr_pos).unsqueeze(1)
    pte = torch.cat([d["pos"] for d in te_docs]).unsqueeze(1)
    w, b = fit(ptr, ytr)
    res["control_position_only_auc"] = auc(yte.tolist(), (pte @ w + b).tolist())
    if best[0]:
        L, mu, sd, _, _ = best[0]
        Xtr = (torch.cat(tr_feat[L]) - mu) / sd
        g = torch.Generator().manual_seed(7)
        ysh = ytr[torch.randperm(len(ytr), generator=g)]
        w2, b2 = fit(Xtr, ysh)
        sc = torch.cat([((d["feat"][L] - mu) / sd) @ w2 + b2 for d in te_docs])
        ysh_te = yte[torch.randperm(len(yte), generator=g)]
        res["control_shuffled_auc"] = auc(ysh_te.tolist(), sc.tolist())
    print(f"  control position-only {res['control_position_only_auc']:.4f}  "
          f"shuffled {res.get('control_shuffled_auc', float('nan')):.4f}")

    # ---- probe span vs the model's own span, same documents, same criterion
    if best[0]:
        L, mu, sd, w, b = best[0]
        hit = 0
        for d in te_docs:
            sc = ((d["feat"][L] - mu) / sd) @ w + b
            sp = reconstruct_span(sc, d["offsets"])
            if sp:
                mid = (sp[0] + sp[1]) / 2
                if any(lo <= mid < hi for lo, hi in d["ranges"]):
                    hit += 1
        res["probe_span_midpoint_accuracy"] = hit / max(len(te_docs), 1)
        res["probe_best_layer"] = L
        print(f"  probe-reconstructed span accuracy: "
              f"{res['probe_span_midpoint_accuracy']:.4f} (layer {L})")

    if args.decoded and args.decoded.exists():
        want = {d["sample_id"] for d in te_docs}
        src = {str(r["sample_id"]): r for r in
               (json.loads(l) for l in open(
                   A / ("pre_attribution_sft.jsonl" if args.stage == "PRE"
                        else "attribution_sft.jsonl")))}
        n = ok = 0
        for r in (json.loads(l) for l in open(args.decoded)):
            sid = str(r.get("sample_id"))
            if sid not in want or not r.get("has_attribution"):
                continue
            n += 1
            ok += bool(r.get("locator_ok"))
        if n:
            res["model_span_accuracy_same_docs"] = ok / n
            res["model_span_n"] = n
            print(f"  model's own span accuracy on the same docs: "
                  f"{ok/n:.4f}  (n={n})")

    args.out.mkdir(parents=True, exist_ok=True)
    f = args.out / f"probe_{args.stage.lower()}{args.tag}.json"
    f.write_text(json.dumps(res, indent=2, sort_keys=True))
    print(f"[probe] wrote {f}")


if __name__ == "__main__":
    main()
