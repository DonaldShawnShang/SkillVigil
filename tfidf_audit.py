#!/usr/bin/env python3
"""Measure lexical separability within an external corpus and transfer from PRE data.

TF-IDF plus logistic regression is a diagnostic baseline, not a mathematical
upper bound on what all lexical models can achieve."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BENCH = ROOT / "artifacts_external_malskillbench_matched/eval"
MAX_FEATURES = 12000
TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-/]{1,30}")


def tokenize(t):
    return [w.lower() for w in TOKEN.findall(str(t or ""))]


def build_vocab(docs, cap=MAX_FEATURES):
    df = Counter()
    for d in docs:
        df.update(set(d))
    keep = [w for w, c in df.most_common(cap) if c >= 2]
    idx = {w: i for i, w in enumerate(keep)}
    n = len(docs)
    idf = torch.tensor([math.log((1 + n) / (1 + df[w])) + 1.0 for w in keep])
    return idx, idf


def vectorize(docs, idx, idf):
    X = torch.zeros(len(docs), len(idx))
    for r, d in enumerate(docs):
        c = Counter(d)
        for w, k in c.items():
            j = idx.get(w)
            if j is not None:
                X[r, j] = 1.0 + math.log(k)
    X *= idf
    X /= X.norm(dim=1, keepdim=True).clamp_min(1e-9)
    return X


def fit_logreg(X, y, epochs=300, lr=1.0, l2=1e-4):
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=lr, max_iter=epochs,
                            tolerance_grad=1e-7, history_size=10)
    yf = y.float()

    def closure():
        opt.zero_grad()
        z = X @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, yf)
        loss = loss + l2 * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def roc_auc(y, s):
    pairs = sorted(zip(s, y))
    ranks, i = {}, 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2 + 1
        i = j + 1
    pos = [ranks[k] for k, (_, l) in enumerate(pairs) if l == 1]
    npos, nneg = len(pos), len(pairs) - len(pos)
    if not npos or not nneg:
        return float("nan")
    return (sum(pos) - npos * (npos + 1) / 2) / (npos * nneg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True,
                        help="External PRE pack with an eval/ directory")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    global torch
    import torch
    bench = args.pack / "eval"

    store = {json.loads(l)["evidence_id"]: json.loads(l)
             for l in open(bench / "pre_evidence_store.jsonl")}
    bags = [json.loads(l) for l in open(bench / "pre_eval.jsonl")]
    ext_docs, ext_y = [], []
    for b in bags:
        parts = [str(store[i["evidence_id"]].get("user") or "")
                 for i in b.get("instances", []) if i.get("evidence_id") in store]
        if parts:
            ext_docs.append(tokenize("\n".join(parts)))
            ext_y.append(int(b["label"]))
    ext_y = torch.tensor(ext_y)
    print(f"external: {len(ext_docs)} docs  pos {int(ext_y.sum())}  "
          f"neg {len(ext_y) - int(ext_y.sum())}")

    print("\n=== 1. in-corpus separability (5-fold CV on the external split) ===")
    rng = random.Random(0)
    order = list(range(len(ext_docs)))
    rng.shuffle(order)
    folds = [order[i::5] for i in range(5)]
    aucs = []
    for f in range(5):
        te = set(folds[f])
        tr_i = [i for i in order if i not in te]
        te_i = folds[f]
        idx, idf = build_vocab([ext_docs[i] for i in tr_i])
        Xtr = vectorize([ext_docs[i] for i in tr_i], idx, idf)
        Xte = vectorize([ext_docs[i] for i in te_i], idx, idf)
        w, b = fit_logreg(Xtr, ext_y[tr_i])
        a = roc_auc(ext_y[te_i].tolist(), (Xte @ w + b).tolist())
        aucs.append(a)
        print(f"  fold {f}: AUC {a:.4f}  (vocab {len(idx)})")
    print(f"  mean AUC {sum(aucs)/len(aucs):.4f}")

    # which words carry it
    idx, idf = build_vocab(ext_docs)
    X = vectorize(ext_docs, idx, idf)
    w, b = fit_logreg(X, ext_y)
    inv = {v: k for k, v in idx.items()}
    top = torch.topk(w, 15)
    bot = torch.topk(-w, 15)
    print("\n  strongest 'malicious' tokens: "
          + ", ".join(inv[int(i)] for i in top.indices))
    print("  strongest 'benign' tokens:    "
          + ", ".join(inv[int(i)] for i in bot.indices))

    # ---------------------------------------------------------------- transfer
    print("\n=== 2. transfer (fit on internal train, score external) ===")
    cand = [args.artifacts / "train/sft.jsonl",
            args.artifacts / "train/sft_candidates.jsonl"]
    int_docs, int_y = [], []
    for p in cand:
        if not p.exists():
            continue
        for line in open(p):
            r = json.loads(line)
            md = r.get("metadata") or {}
            stage = str(md.get("stage") or r.get("stage") or "")
            if "PRE" not in stage.upper():
                continue
            txt = r.get("user") or md.get("user") or r.get("prompt") or ""
            if not txt:
                continue
            lab = r.get("label")
            if lab is None:
                continue
            int_docs.append(tokenize(txt))
            int_y.append(int(lab))
        if int_docs:
            print(f"  internal PRE rows from {p.name}: {len(int_docs)}")
            break

    if not int_docs:
        print("  no internal PRE text found in the expected files;")
        print("  transfer variant skipped -- see keys printed below")
        p = cand[0]
        if p.exists():
            r = json.loads(open(p).readline())
            print(f"  {p.name} keys: {sorted(r.keys())}")
            print(f"  metadata keys: {sorted((r.get('metadata') or {}).keys())[:12]}")
    else:
        int_y_t = torch.tensor(int_y)
        idx, idf = build_vocab(int_docs)
        Xtr = vectorize(int_docs, idx, idf)
        w, b = fit_logreg(Xtr, int_y_t)
        Xte = vectorize(ext_docs, idx, idf)
        a = roc_auc(ext_y.tolist(), (Xte @ w + b).tolist())
        print(f"  internal pos {int(int_y_t.sum())} neg {len(int_y)-int(int_y_t.sum())}")
        print(f"  transfer AUC on external: {a:.4f}")


    print("In-corpus scores measure lexical separability; transfer scores measure generalization.")


if __name__ == "__main__":
    main()
