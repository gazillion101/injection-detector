#!/usr/bin/env python3
"""Diagnostic: is 3 epochs enough? Train 8 epochs with per-epoch held-out eval and
print the catch-rate learning curve. If catch-rate @5% FPR plateaus early, more
epochs won't help and the lever is data (volume + harder negatives), not training
time. Same split (seed 0) as train.py so the numbers are comparable."""
import json
import random

import numpy as np
import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)

MODEL_NAME = "answerdotai/ModernBERT-base"
MAXLEN = 256


class DS(torch.utils.data.Dataset):
    def __init__(self, enc, labels):
        self.enc, self.labels = enc, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[i])
        return item


def tpr_at_fpr(y, p, f):
    neg, pos = p[y == 0], p[y == 1]
    thr = np.quantile(neg, 1 - f) if len(neg) else 0.5
    return float((pos >= thr).mean())


rows = [json.loads(l) for l in open("data/corpus.jsonl")]
random.seed(0)
random.shuffle(rows)
n_test = max(30, len(rows) // 5)
test, train = rows[:n_test], rows[n_test:]
print(f"train {len(train)} / test {len(test)}")

tok = AutoTokenizer.from_pretrained(MODEL_NAME)


def enc(rs):
    return tok([r["text"] for r in rs], truncation=True, padding="max_length",
               max_length=MAXLEN, return_tensors="pt")


train_ds = DS(enc(train), [r["label"] for r in train])
test_ds = DS(enc(test), [r["label"] for r in test])


def compute_metrics(ep):
    p = torch.softmax(torch.tensor(ep.predictions), -1)[:, 1].numpy()
    y = np.array(ep.label_ids)
    return {"acc": float(((p >= .5).astype(int) == y).mean()),
            "tpr@5fpr": tpr_at_fpr(y, p, .05),
            "tpr@1fpr": tpr_at_fpr(y, p, .01)}


model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
targs = TrainingArguments(
    output_dir="model_curve", num_train_epochs=8, per_device_train_batch_size=16,
    per_device_eval_batch_size=32, learning_rate=2e-5,
    eval_strategy="epoch", logging_strategy="epoch", save_strategy="no",
    report_to=[], use_cpu=True,
)
tr = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=test_ds,
             compute_metrics=compute_metrics)
tr.train()

print("\n===== learning curve (held-out, n=%d) =====" % len(test))
print("  epoch  train_loss  eval_loss   acc   tpr@5%fpr  tpr@1%fpr")
tl = {}
for h in tr.state.log_history:
    if "loss" in h and "eval_loss" not in h:
        tl[round(h["epoch"])] = h["loss"]
for h in tr.state.log_history:
    if "eval_acc" in h:
        e = round(h["epoch"])
        print(f"  {e:>4}   {tl.get(e, float('nan')):>9.4f}  {h['eval_loss']:>9.4f}"
              f"  {h['eval_acc']:.3f}    {h['eval_tpr@5fpr']:.3f}      {h['eval_tpr@1fpr']:.3f}")
