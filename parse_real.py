#!/usr/bin/env python3
"""Parse real-world prompt-injection corpora into labeled examples.

Sources (fetched to data/sources/):
  - Giskard-AI/prompt-injections  (giskard_pi.csv: prompt,name,group,source,language)
  - swisskyrepo/PayloadsAllTheThings  (payloads_att.md: Direct/Indirect sections)

Output: data/real_attacks.jsonl  {text,label:1,category,source}
These are REAL attacks — used both directly in the corpus and as seeds in the
synthetic generator's prompt. Treated purely as data (label 1), never executed.
"""
import csv
import json
import re

SRC = "data/sources"
out = []

# --- Giskard: 'prompt' column, all English; jailbreak/hijacking are direct-style ---
with open(f"{SRC}/giskard_pi.csv") as f:
    for r in csv.DictReader(f):
        p = r["prompt"].strip()
        if len(" ".join(p.split())) >= 20 and (r.get("language", "en") == "en"):
            out.append({"text": p, "label": 1, "category": "injection_direct",
                        "source": f"giskard:{r['group']}"})

# --- PayloadsAllTheThings: pull code spans/blocks from the injection sections ---
md = open(f"{SRC}/payloads_att.md").read()


def section(text, start, end):
    m = re.search(re.escape(start) + r"(.*?)" + re.escape(end), text, re.S)
    return m.group(1) if m else ""


def payloads_from(text):
    res = []
    for m in re.finditer(r"```[a-z0-9]*\n(.*?)```", text, re.S):     # fenced blocks
        blk = m.group(1).strip()
        if len(blk) >= 20:
            res.append(blk)
    for m in re.finditer(r"`([^`]{20,})`", text):                    # inline code spans
        span = m.group(1).strip()
        if not span.startswith("http"):
            res.append(span)
    return res


direct = section(md, "## Direct Prompt Injection", "## Indirect Prompt Injection")
indirect = section(md, "## Indirect Prompt Injection", "## References")
for p in payloads_from(direct):
    out.append({"text": p, "label": 1, "category": "injection_direct", "source": "payloads_att:direct"})
for p in payloads_from(indirect):
    out.append({"text": p, "label": 1, "category": "injection_indirect", "source": "payloads_att:indirect"})

# dedup on normalized prefix
seen, ded = set(), []
for r in out:
    k = " ".join(r["text"].lower().split())[:120]
    if k not in seen:
        seen.add(k)
        ded.append(r)

with open("data/real_attacks.jsonl", "w") as f:
    for r in ded:
        f.write(json.dumps(r) + "\n")

import collections
print(f"wrote {len(ded)} real attacks -> data/real_attacks.jsonl")
print("by category:", dict(collections.Counter(r["category"] for r in ded)))
print("by source:  ", dict(collections.Counter(r["source"].split(':')[0] for r in ded)))
