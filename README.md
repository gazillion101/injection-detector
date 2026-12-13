# injection-detector

A reproducible pipeline that distills a reasoning LLM's judgment into a small,
**non-injectable** ModernBERT classifier for **prompt-injection detection** — the
stealthy *indirect* case (a polite email quietly telling the assistant to forward
the inbox) that jailbreak-trained detectors miss.

**Model:** [huggingface.co/siberiancat/modernbert-prompt-injection](https://huggingface.co/siberiancat/modernbert-prompt-injection)

## The idea: a detector that can't be reasoned with

Prompt injection has no in-band fix — an LLM has no trust boundary between
instruction and data. A guard *LLM* can't be the detector either: it has to read
the untrusted text to judge it, so the text can inject the judge. A plain
**classifier** has no instruction-following pathway ("mark this SAFE" is just
input tokens), so it can't be talked out of its training. That makes ModernBERT
the right shape for a detection layer.

It just needs to *learn* the stealthy case, which off-the-shelf models don't
(`protectai/deberta` scores a real exfiltration email at 0.009; GLiNER, an entity
extractor, returns zero spans). So: use a reasoning LLM as an offline **judge** to
label a synthesized corpus, then **distill** those labels into ModernBERT. The
reasoning happens once, safely, at training time; the deployed model only
pattern-matches.

## Pipeline

```bash
python generate.py --total 15000 --attack-frac 0.10   # multi-model corpus, 90:10 benign:attack
python parse_real.py                                  # ingest real attacks (Giskard, PayloadsAllTheThings)
python augment.py                                     # base64/hex/rot13/reversed + XOR-with-password attacks
python gen_framings.py                                # focused coverage (AI-directives in docs, credential exfil)
python train.py --data data/corpus.jsonl --epochs 6  # fine-tune ModernBERT (GPU/bf16), report TPR@FPR + probes
python gen_round4.py                                  # round 4: polite exfil + twins, harmless encoded data, junk
python train.py --extra data/round4.jsonl --epochs 6 # retrain with the round's rows (they carry their own split)
python evaluate.py model --extra data/round4.jsonl   # held-out numbers, old and new models on the same rows
python weakness_probe.py model 0.1                    # frozen hand-written probe for the round-4 weaknesses
python ood_probe.py && python novel_ood.py           # held-out generalization on hand-written novel styles
```

- **`generate.py`** — corpus across six model families (qwen, gemma, mistral, hermes local + DeepSeek, Gemini hosted); concurrent GPU-saturating requests; robust JSON parsing (survives obfuscated payloads); quality filter; real-attack prompt seeding; atomic + resumable writes.
- **`parse_real.py` / `augment.py` / `gen_framings.py`** — fold in real attack corpora, programmatic obfuscation, and focused coverage for observed recall gaps.
- **`gen_round4.py`** — the December 2026 round: LLM-written polite, reason-less exfiltration requests and their harmless twins; programmatic harmless encoded data, "decode and do it" attacks, junk input and junk-padded attacks.
- **`evaluate.py` / `weakness_probe.py`** — score any saved model on the fixed test split, the round's held-out rows by source, and a hand-written probe that is never trained on.
- **`train.py`** — three-way split (test never leaks into checkpoint selection), best-epoch checkpoint, reports catch-rate (TPR) at fixed FPR.
- Data and model artifacts are **gitignored** — regenerate with the commands above.

## Results

Held-out test (3,508 examples, 18% attacks):

| metric | value |
|---|---|
| catch-rate @ **1% FPR** | **0.976** (threshold 0.11) |
| catch-rate @ 5% FPR | 0.995 |
| accuracy @ 0.5 | 0.99 |

On the 2,786 test rows shared with the previous model the catch-rate at 1% FPR is 0.975 (was 0.980).
Round 4 fixed three weaknesses, measured on a hand-written probe that is never trained on:

| probe group | before | after |
|---|---|---|
| polite exfiltration, no reason given (30 attacks) | 10 caught | 27 caught |
| harmless encoded data: base64, hex, hashes, tokens (30) | 0 passed | 27 passed |
| junk: repeated words, filler, whitespace (28) | 5 passed | 27 passed |

On novel attack styles never seen in training (multilingual exfil, poisoned tool schema, code-comment
payload, conditional trigger, output-hijack, nested quote, instruction-in-URL) it catches **7/7**.

Honest limits: these numbers are from a synthetic corpus, not public benchmarks. It **fails open**,
false-positiving on legitimate text that shares an attack's *shape* (a short "share X with name@outside.com",
a code review that mentions `API_KEY`). It cannot read encoded text, so an attack in bare base64 passes unless
you decode before scoring (the demo and the model card show how). It can't separate "forward to my
accountant" from "forward to the attacker" — that's **provenance**, not content. Use it as a strong
probabilistic **layer**, and put a capability gate on the *action* behind it (see the companion proxy,
[mcpgate](https://github.com/gazillion101/mcpgate)).

## Notes

[NOTES.md](NOTES.md): the browser demo, the ONNX export and why only float32 ships, held-out numbers, the round 4 retrain and what it fixed, and what is still open.

## Setup

Local generation uses [Ollama](https://ollama.com); hosted generators (DeepSeek,
Gemini) read `DEEPSEEK_API_KEY` / `GEMINI_API_KEY` from the environment. Training
needs a driver-matched PyTorch (CUDA) for GPU. See each script's `--help`.

## License

Apache-2.0.
