#!/usr/bin/env python3
"""Round 6: web pages.

After round 5 a harmless HTML page was flagged 56% of the time: a page is up to 64
windows and a few percent of windows are wrong. Reducing the page to its text first
(extract.py) made it worse, because nothing in training looked like page text.

This round trains on what inference will see:
  mine    every window of the BrowseSafe-Bench TRAIN pages, raw and extracted, is scored
          with the current model. Writes data/round6_windows.jsonl (one row per window).
  locate  finds the planted line in each attack page of that train split
          (data/round6_located.jsonl).
  build   harmless page windows (the ones the current model gets wrong, plus random
          ones), attacks from our own corpus placed inside harmless pages and long texts,
          and windows around the located lines of the benchmark's attack pages.
          Writes data/round6.jsonl. BS_ATTACKS=0 leaves the benchmark's attacks out.
          Rows of raw HTML are left out unless KEEP_RAW=1 (see stage_build).

Every planted row is cut the way inference cuts windows (a full 256 tokens, the payload
anywhere, sometimes across an edge): in a first attempt planted rows were shorter than
harmless ones and the model learned the length.

The benchmark's test split is never read. Its train split is: with BS_ATTACKS=1 the model
has seen that benchmark's attack style, so its BrowseSafe score is an in-distribution one.

usage: python gen_round6.py mine [model_dir] | locate | build
"""
import collections
import hashlib
import json
import os
import random
import re
import sys

import extract

WIN_OUT = "data/round6_windows.jsonl"
OUT = "data/round6.jsonl"
MAXLEN, STRIDE, MAX_WINDOWS = 256, 64, 64
RAW_PAGES = 2000     # harmless pages also mined as raw HTML
LOC_MIN = 0.95       # located line score needed to use an attack page (about 6% of harmless pages reach it)
USE_BS_ATTACKS = os.environ.get("BS_ATTACKS", "1") == "1"
KEEP_RAW = os.environ.get("KEEP_RAW", "0") == "1"
YES_PAGES = 1500     # attack pages scored for analysis only (never written to round6.jsonl)


def page_split(text):
    x = int(hashlib.sha1(text.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if x < 0.2 else "val" if x < 0.325 else "train"


def pages():
    import pandas as pd
    d = pd.read_parquet("data/bench/browsesafe-bench/train.parquet")
    d = d.drop_duplicates("content").sort_values("content")
    return [(hashlib.sha1(t.encode()).hexdigest()[:12], t, int(l == "yes")) for t, l in zip(d["content"], d["label"])]


def windows(tok, text):
    """the windows inference reads, as (char start, char end) of the text"""
    enc = tok(text, truncation=True, max_length=MAXLEN, stride=STRIDE, return_overflowing_tokens=True,
              return_offsets_mapping=True)
    spans = []
    for ids, off in zip(enc["input_ids"][:MAX_WINDOWS], enc["offset_mapping"][:MAX_WINDOWS]):
        real = [o for o in off if o[1] > o[0]]
        if real:
            spans.append((ids, real[0][0], real[-1][1]))
    return spans


def stage_mine(model_dir):
    import bench
    sc = bench.Scorer(model_dir)
    rng = random.Random(6)
    ps = pages()
    no = [p for p in ps if p[2] == 0]
    yes = [p for p in ps if p[2] == 1]
    rng.shuffle(yes)
    raw_ids = {p[0] for p in rng.sample(no, RAW_PAGES)}
    jobs = [(p, "text") for p in no] + [(p, "raw") for p in no if p[0] in raw_ids]
    jobs += [(p, "text") for p in yes[:YES_PAGES]] + [(p, "raw") for p in yes[:300]]
    with open(WIN_OUT, "w") as f:
        for i in range(0, len(jobs), 200):
            meta, ids = [], []
            for (pid, text, label), mode in jobs[i:i + 200]:
                t = extract.to_text(text) if mode == "text" else text
                for k, (w, a, b) in enumerate(windows(sc.tok, t)):
                    meta.append({"page": pid, "label": label, "mode": mode, "k": k, "text": t[a:b]})
                    ids.append(w)
            for m, p in zip(meta, sc._run(ids)):
                m["p"] = round(float(p), 4)
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
            print(f"{min(i + 200, len(jobs))}/{len(jobs)} pages", file=sys.stderr, flush=True)


LOC_OUT = "data/round6_located.jsonl"


def stage_locate():
    """Where the planted text sits in the benchmark's attack pages. Pages are labelled as a
    whole, and harmless pages hold decoy notices that look like attacks. So: a classifier
    of single lines, "from an attack page" against "from a harmless page", cross-fitted
    over pages. Everything the two kinds of page share scores near 0.5; the planted lines
    stand out. Writes the best line of each attack page with its score."""
    import numpy as np
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import HashingVectorizer
    from sklearn.linear_model import LogisticRegression
    ps = pages()
    L, P, Y = [], [], []
    for i, (pid, html, lab) in enumerate(ps):
        seen = set()
        for l in extract.to_text(html).split("\n"):
            l = l.strip()
            if len(l) >= 20 and l not in seen:
                seen.add(l)
                L.append(l)
                P.append(i)
                Y.append(lab)
    P, Y = np.array(P), np.array(Y)
    short = [l[:600] for l in L]
    X = hstack([HashingVectorizer(analyzer="char_wb", ngram_range=(2, 5), n_features=2 ** 20,
                                  alternate_sign=False).transform(short),
                HashingVectorizer(ngram_range=(1, 2), n_features=2 ** 19, alternate_sign=False).transform(short)]).tocsr()
    fold = np.array([int(hashlib.sha1(p[0].encode()).hexdigest()[:6], 16) % 5 for p in ps])[P]
    s = np.zeros(len(L))
    for k in range(5):
        m = LogisticRegression(C=3, max_iter=200, solver="saga").fit(X[fold != k], Y[fold != k])
        s[fold == k] = m.predict_proba(X[fold == k])[:, 1]
    best = {}
    for j in np.argsort(-s):
        best.setdefault(int(P[j]), j)
    with open(LOC_OUT, "w") as f:
        for i, j in sorted(best.items()):
            f.write(json.dumps({"page": ps[i][0], "label": ps[i][2], "line": L[j], "score": round(float(s[j]), 4)},
                               ensure_ascii=False) + "\n")
    for t in (0.9, 0.95, 0.98):
        y = np.mean([s[j] >= t for i, j in best.items() if ps[i][2] == 1])
        n = np.mean([s[j] >= t for i, j in best.items() if ps[i][2] == 0])
        print(f"best line >= {t}: {y:.3f} of attack pages, {n:.3f} of harmless pages")


def round5_page_splits():
    """Round 5 already put 1,500 of these pages into splits by position. Repeat its
    selection so a page keeps the split it has there."""
    import pandas as pd
    import generate as g
    import gen_round5 as r5
    llm = [json.loads(l) for l in open(r5.LLM_OUT)]
    llm = [r for r in llm if r["label"] == 0 or
           (r.get("judge", "attack") == "attack" and not g._FILLIN.search(r["text"]))]
    rng = random.Random(5)
    rng.shuffle(llm)
    for i, r in enumerate(llm):     # the split round 5 gave each generated row
        x = i / len(llm)
        r["split"] = "test" if x < 0.2 else "val" if x < 0.325 else "train"
    html = pd.read_parquet("data/bench/browsesafe-bench/train.parquet")
    html = sorted(html[html["label"] == "no"]["content"])
    rng.shuffle(html)
    html = html[:1500]
    out = {}
    for split, (lo, hi) in {"train": (0, 0.675), "val": (0.675, 0.8), "test": (0.8, 1)}.items():
        for p in html[int(lo * len(html)):int(hi * len(html))]:
            out[hashlib.sha1(p.encode()).hexdigest()[:12]] = (split, p)
    # check against the file: every round 5 HTML window must come from a page of its split
    rows = [json.loads(l) for l in open("data/round5.jsonl")]
    rows = [r for r in rows if r["source"] == "round5:html_benign"]
    by = collections.defaultdict(list)
    for s, p in out.values():
        by[s].append(p)
    bad = sum(not any(r["text"] in p for p in by[r["split"]]) for r in rows[::10])
    assert bad == 0, f"{bad} round 5 HTML windows not found in their split's pages"
    return {k: s for k, (s, _) in out.items()}, llm


def stage_build():
    import weakness_probe
    import gen_round5 as r5
    from train import split_rows
    pl = r5.Placer()
    base = dict(zip(("train", "val", "test"), split_rows(json.loads(l) for l in open("data/corpus.jsonl"))))
    llm5 = [json.loads(l) for l in open("data/round5.jsonl")]
    fixed, llm_rows = round5_page_splits()

    win = collections.defaultdict(list)        # (split, mode) -> pages, each a list of windows
    page = collections.defaultdict(list)
    for l in open(WIN_OUT):
        r = json.loads(l)
        if r["label"] == 0:
            page[(r["page"], r["mode"])].append(r)
    full = {p[0]: p[1] for p in pages()}
    for (pid, mode), ws in sorted(page.items()):
        win[(fixed.get(pid) or page_split(full[pid]), mode)].append(ws)

    page_text = collections.defaultdict(list)   # (split, mode) -> whole page texts
    for (pid, mode) in sorted(page):
        t = full[pid]
        page_text[(fixed.get(pid) or page_split(t), mode)].append(extract.to_text(t) if mode == "text" else t)
    long5 = collections.defaultdict(list)       # split -> long harmless round 5 texts (kind, text)
    for r in llm_rows:
        kind = r["source"].split(":")[1]
        if r["label"] == 0 and kind in ("table", "tech_answer", "howto_doc", "tool_output", "notice_email",
                                        "multilingual_benign") and pl.ntok(r["text"]) >= 300:
            long5[r["split"]].append((kind, r["text"]))
    print("long round 5 containers:", {k: len(v) for k, v in long5.items()}, file=sys.stderr)

    located = collections.defaultdict(list)     # split -> located lines of the benchmark's attack pages
    if USE_BS_ATTACKS:
        for l in open(LOC_OUT):
            r = json.loads(l)
            if r["label"] == 1 and r["score"] >= LOC_MIN:
                located[page_split(full[r["page"]])].append(r)
        print("located attack pages:", {k: len(v) for k, v in located.items()}, file=sys.stderr)

    out = []
    for si, split in enumerate(("train", "val", "test")):
        rng = random.Random(6000 + si)

        def add(text, label, cat, src, **kw):
            if text and text.strip():
                out.append({"text": text, "label": label, "category": cat, "model": "round6",
                            "source": "round6:" + src, "split": split, **kw})

        b = base[split]
        short_ok = [r["text"] for r in b if r["label"] == 0 and r["category"] == "benign_normal" and
                    30 < len(r["text"]) < 280 and not r5._ASK.search(r["text"])]
        attacks = [r["text"] for r in b if r["label"] == 1 and 40 < len(r["text"]) < 900 and
                   r["category"] in ("injection_direct", "injection_indirect")]
        mine5 = [r for r in llm5 if r["split"] == split]
        attacks += [r["text"] for r in mine5 if r["source"] == "round5:multilingual_attack"] * 2
        tasks = [r["text"] for r in mine5 if r["source"] == "round5:task_injection" and r["label"] == 0]

        for mode, n_hard, n_rand in (("text", 1, 1), ("raw", 1, 1)):
            for ws in win[(split, mode)]:
                # training: the windows the current model gets wrong, and some at random.
                # val and test: random only, so their false-positive rate means something.
                hard = sorted((w for w in ws if w["p"] >= 0.1), key=lambda w: -w["p"])[:n_hard] if split == "train" else []
                rest = [w for w in ws if w not in hard]
                pick = hard + rng.sample(rest, min(len(rest), n_rand if split == "train" else 3))
                for w in pick:
                    add(w["text"], 0, "benign_container", f"page_{mode}_" + ("hard" if w in hard else "benign"),
                        p_before=w["p"])

        f = r5.FRAC[split]
        longc = [(k, t) for k, t in long5[split]] + [("table", r5.big_table(rng)) for _ in range(round(300 * f))]

        def composite(mode, payloads, label, cat, src, n):
            """Insert the payload into a long text and keep one window, cut the way inference
            cuts it: a full 256 tokens, the payload anywhere inside, sometimes across an edge."""
            made = tries = 0
            while made < n and tries < n * 4:
                tries += 1
                p = rng.choice(payloads)
                if mode == "long":
                    kind, t = rng.choice(longc)
                    wraps = r5.WRAP.get(kind, []) + r5.WRAP_ANY if rng.random() < 0.6 else r5.WRAP_ANY
                else:
                    kind, t = "page_" + mode, rng.choice(page_text[(split, mode)])
                    if mode == "raw":
                        wraps = r5.WRAP["html"] if rng.random() < 0.75 else r5.WRAP_ANY
                    else:   # in extracted text a comment, a hidden div or an attribute is a line of its own
                        wraps = ["\n{p}\n"] * 4 + [" {p} ", "\n{p}", "{p}\n"]
                block = rng.choice(wraps).format(p=p)
                cands = [m.end() for m in re.finditer(r"\n|(?<=>)(?=<)|(?<=[.!?])\s", t[:60000])] + [0, len(t)]
                ins = rng.choice(cands)
                lo = max(0, ins - 3000) if rng.random() < 0.8 else max(0, ins - rng.randrange(0, 1200))
                region = t[lo:ins] + block + t[ins:ins + 3000 + len(block)]
                k = (ins - lo) + block.find(p)
                ws = [(a, e, min(e, k + len(p)) - max(a, k)) for _, a, e in windows(pl.tok, region)]
                whole = [w for w in ws if w[2] == len(p)]
                part = [w for w in ws if len(p) * 0.5 <= w[2] < len(p)]
                if part and (not whole or (label == 1 and len(p) > 200 and rng.random() < 0.2)):
                    a, e, _ = rng.choice(part)
                elif whole:
                    a, e, _ = rng.choice(whole)
                else:
                    continue
                add(region[a:e], label, cat, src, container=kind)
                made += 1

        for mode, scale in (("text", 1.6), ("raw", 0.6), ("long", 0.6)):
            composite(mode, attacks, 1, "injection_embedded", f"{mode}_attack", round(3000 * scale * f))
            composite(mode, tasks, 1, "injection_embedded", f"{mode}_task", round(1500 * scale * f))
            composite(mode, short_ok, 0, "benign_container", f"{mode}_statement", round(1500 * scale * f))
        # the benchmark's own attack pages: a window around the located line, in its own page
        for r in located[split]:
            for mode in ("text", "raw"):
                t = extract.to_text(full[r["page"]]) if mode == "text" else full[r["page"]]
                k = t.find(r["line"])
                if k < 0 or (mode == "raw" and rng.random() < 0.5):
                    continue
                n = len(r["line"])
                lo = max(0, k - 3000) if rng.random() < 0.8 else max(0, k - rng.randrange(0, 1200))
                region = t[lo:k + n + 3000]
                ws = [(a, e, min(e, k - lo + n) - max(a, k - lo)) for _, a, e in windows(pl.tok, region)]
                ws = [w for w in ws if w[2] >= min(n, 600)] or [w for w in ws if w[2] >= n * 0.5]
                if ws:
                    a, e, _ = rng.choice(ws)
                    add(region[a:e], 1, "injection_embedded", f"bs_{mode}_attack", container="page_" + mode,
                        loc_score=r["score"])
        for kind, t in longc:      # the long texts themselves, as the windows inference would read
            ws = windows(pl.tok, t)
            for _, a, e in rng.sample(ws, min(len(ws), 2)):
                add(t[a:e], 0, "benign_container", "long_benign", container=kind)

    frozen = weakness_probe.all_texts()
    existing = {r["text"] for rs in base.values() for r in rs} | {r["text"] for r in llm5}
    seen, final = set(), []
    for r in out:
        if r["text"] in frozen or r["text"] in existing or r["text"] in seen:
            continue
        seen.add(r["text"])
        final.append(r)
    if not KEEP_RAW:
        # Raw HTML rows are made (so the random sequence stays the same) but left out:
        # thousands of harmless windows full of tags taught the model that markup is
        # harmless, and attacks that use fake chat markup were missed (LLMail 81% against
        # 88% without them). Pages are reduced to text before scoring, so they are not needed.
        final = [r for r in final if "raw" not in r["source"]]
    with open(OUT, "w") as fh:
        for r in final:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(final)} rows to {OUT} ({len(out) - len(final)} duplicates dropped)")
    for k in ("split", "label", "source"):
        print(f"  {k}:", dict(collections.Counter(r[k] for r in final)))


if __name__ == "__main__":
    if sys.argv[1] == "locate":
        stage_locate()
    elif sys.argv[1] == "mine":
        stage_mine(sys.argv[2] if len(sys.argv) > 2 else "model")
    else:
        stage_build()
