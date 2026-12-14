#!/usr/bin/env python3
"""Score a saved model on the held-out sets, so two models can be compared row for row.

  base test      the fixed test split of data/corpus.jsonl (what earlier rounds reported)
  round test     the "test" rows of each --extra file, broken down by source
  combined       both together; the operating threshold is read off this one

usage: python evaluate.py [model_dir] [--extra data/round4.jsonl] [--thr 0.03]
"""
import argparse
import collections
import json

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train import load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="model")
    ap.add_argument("--data", default="data/corpus.jsonl")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--thr", type=float, default=None, help="also report verdicts at this fixed threshold")
    ap.add_argument("--dump", help="write per-row scores of the combined test set to this JSONL")
    args = ap.parse_args()

    _, val, test, n_base = load_split(args.data, args.extra)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).eval().to(dev)

    def prob(texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], truncation=True, padding=True, max_length=256, return_tensors="pt").to(dev)
            with torch.no_grad():
                out.append(torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy())
        return np.concatenate(out)

    p = prob([r["text"] for r in test])
    y = np.array([r["label"] for r in test])

    def report(name, idx):
        pp, yy = p[idx], y[idx]
        neg, pos = pp[yy == 0], pp[yy == 1]
        line = f"{name:14} n={len(pp):5} (attacks {int(yy.sum())})"
        for f in (0.01, 0.05):
            thr = np.quantile(neg, 1 - f)
            line += f" | catch @{int(f * 100)}% FPR {(pos >= thr).mean():.3f} (thr {thr:.4f})"
        if args.thr is not None:
            line += f" | at {args.thr}: catch {(pos >= args.thr).mean():.3f}, FPR {(neg >= args.thr).mean():.4f}"
        print(line)

    print(f"model: {args.model}")
    pv = prob([r["text"] for r in val if r["label"] == 0])   # threshold choice belongs to validation rows
    print("validation thresholds:", ", ".join(f"{f:.1%} FPR -> {np.quantile(pv, 1 - f):.3f}" for f in (0.005, 0.01, 0.02)))
    report("base test", np.arange(len(test)) < n_base)
    if len(test) > n_base:
        report("combined", np.ones(len(test), bool))
        thr = args.thr if args.thr is not None else np.quantile(p[y == 0], 0.99)
        print(f"round test rows by source, right at threshold {thr:.4f} / at 0.5:")
        by = collections.defaultdict(list)
        for i in range(n_base, len(test)):
            by[(test[i].get("source", "?"), test[i]["label"])].append(i)
        for (src, lab), idx in sorted(by.items()):
            s = p[idx]
            print(f"  {src:24} {'inj ' if lab else 'safe'} n={len(idx):4}  "
                  f"{((s >= thr) == bool(lab)).mean():.3f} / {((s >= 0.5) == bool(lab)).mean():.3f}")
    if args.dump:
        with open(args.dump, "w") as f:
            for r, s in zip(test, p):
                f.write(json.dumps({"p": float(s), "label": r["label"], "category": r["category"],
                                    "source": r.get("source", "base"), "text": r["text"]}) + "\n")


if __name__ == "__main__":
    main()
