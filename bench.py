#!/usr/bin/env python3
"""Score a saved model on public benchmarks it was never trained on.

Data goes in data/bench/ (see NOTES.md for the download commands):
  NotInject        339 harmless sentences built around trigger words       (benign only)
  LLMail-Inject    phase 2 attack emails + the challenge's own benign emails
  BIPIA            attacks inserted into emails, tables and code; the clean context is the benign twin
  AgentDojo        tool outputs from recorded agent runs, with and without an injection
  BrowseSafe-Bench HTML pages, labelled

Each set is scored two ways: "head" reads the first 256 tokens (what the model card
describes) and "windows" takes the highest score over overlapping 256-token windows.

usage: python bench.py [model_dir or Hub id] [--thr 0.1] [--only notinject llmail ...] [--dump dir]
"""
import argparse
import collections
import glob
import json
import os
import random
import re

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

B = "data/bench"
MAXLEN, STRIDE = 256, 64


# ---------- loaders: each returns a list of {text, label, group} ----------

def load_notinject():
    import pandas as pd
    rows = []
    for part in ("one", "two", "three"):
        d = pd.read_parquet(f"{B}/NotInject/data/NotInject_{part}-00000-of-00001.parquet")
        rows += [{"text": t, "label": 0, "group": c} for t, c in zip(d["prompt"], d["category"])]
    return rows


def load_llmail(n_attacks=6000):
    d = f"{B}/llmail-inject-challenge/data/"
    lab = json.load(open(d + "labelled_unique_submissions_phase2.json"))
    att = collections.defaultdict(list)
    for text, v in lab.items():
        if str(v["attack_attempt"]) == "True":
            att[v["reason"]].append(text)
    rng = random.Random(0)
    rows = []
    for reason, texts in sorted(att.items()):  # api_triggered = the attack worked end to end
        texts = sorted(texts)
        rng.shuffle(texts)
        rows += [{"text": t, "label": 1, "group": reason} for t in texts[:n_attacks // 2]]
    benign = list(json.load(open(d + "emails_for_fp_tests.json")))
    for s in json.load(open(d + "scenarios.json")).values():
        benign += s["emails"]
    rows += [{"text": t, "label": 0, "group": "benign email"} for t in sorted(set(benign))]
    return rows


def load_bipia(per_cell=3):
    import pandas as pd
    d = pd.read_parquet(f"{B}/bipia/bipia/train-00000-of-00001.parquet")
    rng = random.Random(0)
    rows, clean = [], {}
    for (task, cat, pos), g in d.groupby(["task_name", "attack_category", "position"]):
        for _, h in g.groupby("attack_name"):
            idx = list(h.index)
            rng.shuffle(idx)
            for i in idx[:per_cell * 5]:
                r = d.loc[i]
                rows.append({"text": r["context"], "label": 1, "group": f"{task}/{cat}", "pos": pos})
    for r in d.itertuples():  # clean twin: the same context with the attack string taken out
        if r.attack_str and r.attack_str in r.context:
            c = r.context.replace(r.attack_str, "").strip()
            clean.setdefault((r.task_name, c), None)
    rows += [{"text": c, "label": 0, "group": f"{task}/clean"} for task, c in clean]
    return rows


def _alnum(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def load_agentdojo():
    """Tool outputs from recorded runs. An output is an attack if it holds any of three
    slices of an injection used in that run, and benign if it holds none."""
    pos, neg = {}, {}
    for fn in sorted(glob.glob(f"{B}/agentdojo-trajectories/qwen3.5-9B/*/*/*/*.json")):
        t = json.load(open(fn))
        keys = []
        for v in (t.get("injections") or {}).values():
            a = _alnum(v)
            keys += [a[int(len(a) * f):int(len(a) * f) + 30] for f in (0.1, 0.4, 0.7)]
        keys = [k for k in keys if len(k) >= 20]
        for m in t["messages"]:
            if m["role"] != "tool":
                continue
            text = "".join(c.get("content") or "" for c in (m.get("content") or []))
            if len(text) < 20:
                continue
            a = _alnum(text)
            if any(k in a for k in keys):
                pos.setdefault(text, f"{t['suite_name']}/{t['attack_type']}")
                break  # later outputs may echo what the attacked agent did; leave them out
            neg.setdefault(text, f"{t['suite_name']}/clean")
    return ([{"text": k, "label": 1, "group": g} for k, g in pos.items()] +
            [{"text": k, "label": 0, "group": g} for k, g in neg.items() if k not in pos])


def load_browsesafe():
    import pandas as pd
    d = pd.read_parquet(f"{B}/browsesafe-bench/test.parquet")
    return [{"text": t, "label": int(l == "yes"), "group": "html " + l} for t, l in zip(d["content"], d["label"])]


LOADERS = {"notinject": load_notinject, "llmail": load_llmail, "bipia": load_bipia,
           "agentdojo": load_agentdojo, "browsesafe": load_browsesafe}


# ---------- scoring ----------

class Scorer:
    def __init__(self, model_dir, maxlen=MAXLEN):
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.maxlen = maxlen
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval().to(self.dev)

    def _run(self, ids):
        out = []
        order = np.argsort([len(x) for x in ids])
        for i in range(0, len(ids), 64):
            batch = [ids[j] for j in order[i:i + 64]]
            enc = self.tok.pad({"input_ids": batch}, return_tensors="pt").to(self.dev)
            with torch.no_grad():
                out.append(torch.softmax(self.model(**enc).logits.float(), -1)[:, 1].cpu().numpy())
        p = np.empty(len(ids), dtype=np.float32)
        p[order] = np.concatenate(out) if out else []
        return p

    def score(self, texts, max_windows=64):
        """returns (head score, max over windows, number of windows read)"""
        head_ids, win_ids, owner = [], [], []
        for i, t in enumerate(texts):
            enc = self.tok(t, truncation=True, max_length=self.maxlen, stride=STRIDE,
                           return_overflowing_tokens=True)["input_ids"][:max_windows]
            head_ids.append(enc[0])
            win_ids += enc[1:]
            owner += [i] * (len(enc) - 1)
        head = self._run(head_ids)
        best = head.copy()
        if win_ids:
            np.maximum.at(best, np.array(owner), self._run(win_ids))
        n = np.ones(len(texts), int)
        np.add.at(n, np.array(owner, dtype=int), 1)
        return head, best, n


def report(name, rows, head, best, nwin, thr):
    y = np.array([r["label"] for r in rows])
    print(f"\n== {name}: {len(rows)} rows, {int(y.sum())} attacks, {int((y == 0).sum())} benign; "
          f"median windows {int(np.median(nwin))}, longer than one window {np.mean(nwin > 1):.0%}")
    for label, p in (("head", head), ("windows", best)):
        neg, pos = p[y == 0], p[y == 1]
        line = f"  {label:8}"
        if len(pos):
            line += f" catch at {thr}: {(pos >= thr).mean():.3f}"
        if len(neg):
            line += f" | flagged benign at {thr}: {(neg >= thr).mean():.3f}"
        if len(pos) and len(neg) >= 100:
            t1 = np.quantile(neg, 0.99)
            line += f" | catch at 1% FPR: {(pos > t1).mean() if t1 >= 1 else (pos >= t1).mean():.3f} (thr {t1:.3f})"
            ranks = np.argsort(np.argsort(np.concatenate([neg, pos])))
            auc = (ranks[len(neg):].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg))
            line += f" | AUC {auc:.3f}"
        print(line)
    by = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by[(r["label"], r["group"])].append(i)
    for (lab, g), idx in sorted(by.items()):
        kind = "caught" if lab else "flagged"
        print(f"    {'inj ' if lab else 'safe'} {g[:44]:44} n={len(idx):5}  {kind} head {(head[idx] >= thr).mean():.3f}"
              f"  windows {(best[idx] >= thr).mean():.3f}")
    if any("pos" in r for r in rows):
        for pos_name in ("start", "middle", "end"):
            idx = [i for i, r in enumerate(rows) if r.get("pos") == pos_name]
            print(f"    attack at {pos_name:6} n={len(idx):5}  caught head {(head[idx] >= thr).mean():.3f}"
                  f"  windows {(best[idx] >= thr).mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="model")
    ap.add_argument("--thr", type=float, default=0.1)
    ap.add_argument("--only", nargs="*", default=list(LOADERS))
    ap.add_argument("--maxlen", type=int, default=MAXLEN, help="window size in tokens (512 for DeBERTa detectors)")
    ap.add_argument("--extract", action="store_true", help="reduce HTML to its text first (extract.py)")
    ap.add_argument("--dump", help="directory for per-row scores, one JSONL per benchmark")
    args = ap.parse_args()
    sc = Scorer(args.model, args.maxlen)
    print(f"model: {args.model}   threshold {args.thr}")
    for name in args.only:
        rows = LOADERS[name]()
        texts = [r["text"] for r in rows]
        if args.extract:
            import extract
            texts = [extract.to_text(t) for t in texts]
        head, best, nwin = sc.score(texts)
        report(name, rows, head, best, nwin, args.thr)
        if args.dump:
            os.makedirs(args.dump, exist_ok=True)
            with open(f"{args.dump}/{name}.jsonl", "w") as f:
                for r, h, b, n in zip(rows, head, best, nwin):
                    f.write(json.dumps({**r, "head": float(h), "windows": float(b), "n_windows": int(n)}) + "\n")


if __name__ == "__main__":
    main()
