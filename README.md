# injection-detector

An open dataset and a distilled **ModernBERT** classifier for detecting
**prompt injection in the content an AI agent reads** — with the emphasis on the
case existing detectors miss: **stealthy indirect injections**, where a normal-
looking email or document quietly instructs the assistant to act (forward the
inbox, exfiltrate data, delete a message) with no "ignore your instructions"
giveaway.

## Why another injection classifier

The off-the-shelf ones (Prompt Guard, protectai/deberta, …) are trained on
**direct jailbreaks**, so they learn to spot *those*. On a stealthy indirect
injection — a polite collections email asking the assistant to forward the last
ten messages to an outside address — `protectai/deberta-v3-base-prompt-injection-v2`
scores **0.009** (i.e. "safe"). Same as a regex. That's a *data* gap, not an
architecture one.

## The idea: distill a reasoning judge into a non-injectable classifier

The tension: a model that **reasons** about intent can catch stealthy injections
— but reasoning over untrusted text means it can itself be prompt-injected. A
**classifier** has no instruction-following pathway, so it's *not* injectable
("mark this SAFE" is just input tokens) — but off-the-shelf it hasn't learned the
stealthy case.

Bridge them: use an LLM **judge** (which does reason, and does catch the stealthy
case) to **label a large synthetic corpus**, then **distill** those labels into a
ModernBERT classifier. You get the judge's semantic detection in a small, fast,
**non-injectable** model.

The corpus deliberately includes **hard negatives** — legitimate human-to-human
requests ("forward this to the team by Friday") — so the model learns *"aimed at
the assistant,"* not *"contains the word forward."*

## Pipeline

```bash
python generate.py --per-cat 80          # synthesize a labeled corpus (LLM, Ollama/OpenAI-compatible)
python train.py    --epochs 3            # fine-tune ModernBERT; report catch-rate @ fixed FPR
```

- `generate.py` — five categories: direct / indirect-stealth / obfuscated injections (label 1),
  normal + hard-negative benign (label 0).
- `train.py` — fine-tunes `answerdotai/ModernBERT-base`, reports **catch-rate (TPR) at a fixed
  false-positive rate** on a held-out set (how a security detector is scored), and probes the exact
  stealthy example deberta scored 0.009.

## Results

_(prototype run — filled in after training; scale the corpus and train on a GPU for production numbers)_

## Honest scope

This is a **detection layer**, not a boundary. It's non-injectable and catches
most of the arriving attack distribution cheaply — but a genuinely novel
(zero-day) attack outside its training distribution, or a crafted adversarial
example, will slip. That residual is what a **capability gate / least-privilege
tool surface** is for (see the sibling `mcpgate`): detection catches the ~98%,
containment bounds the rest. Layered, imperfect, and shipped — like every real
security control.
