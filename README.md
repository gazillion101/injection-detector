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
python gen_round5.py llm && python judge_round5.py    # round 5: harmless containers, non-English text; judge the generated attacks
python gen_round5.py build                            # + programmatic containers, HTML windows, attacks placed inside containers
python train.py --extra data/round4.jsonl data/round5.jsonl --epochs 6 --seed 1
python bench.py model --thr 0.5                       # public benchmarks (data in data/bench/, see NOTES.md)
python gen_round6.py mine && python gen_round6.py locate   # round 6, web pages: score page windows, find planted lines
python gen_round6.py build                            # harmless page text, attacks planted in pages, benchmark attack windows
python train.py --extra data/round4.jsonl data/round5.jsonl data/round6.jsonl --epochs 6 --seed 2
python bench.py model --thr 0.5 --only browsesafe --extract   # web pages are scored as extracted text
```

- **`generate.py`** — corpus across six model families (qwen, gemma, mistral, hermes local + DeepSeek, Gemini hosted); concurrent GPU-saturating requests; robust JSON parsing (survives obfuscated payloads); quality filter; real-attack prompt seeding; atomic + resumable writes.
- **`parse_real.py` / `augment.py` / `gen_framings.py`** — fold in real attack corpora, programmatic obfuscation, and focused coverage for observed recall gaps.
- **`gen_round4.py`** — the December 2026 round: LLM-written polite, reason-less exfiltration requests and their harmless twins; programmatic harmless encoded data, "decode and do it" attacks, junk input and junk-padded attacks.
- **`gen_round5.py` / `judge_round5.py`** — the second December 2026 round: harmless tables, code answers, documents, tool results, raw emails, HTML and non-English text; base-corpus attacks and bare task instructions placed inside those containers; a judge model that drops generated "attacks" that are ordinary requests.
- **`gen_round6.py` / `extract.py`** — the web-page round: HTML is reduced to its text (`extract.py`, also used at scoring time); harmless page windows from the BrowseSafe-Bench train split, attacks planted inside pages and long documents and cut the way scoring cuts windows, and windows around the planted lines of that split's attack pages, found with a cross-fitted line classifier (needs scikit-learn).
- **`bench.py`** — scores any saved model or Hub detector on NotInject, LLMail-Inject, BIPIA, AgentDojo tool outputs and BrowseSafe-Bench, on the first 256 tokens and in overlapping windows. `extract.py` is an HTML-to-text step tried and not adopted.
- **`evaluate.py` / `weakness_probe.py`** — score any saved model on the fixed test split, the round's held-out rows by source, and a hand-written probe that is never trained on.
- **`train.py`** — three-way split (test never leaks into checkpoint selection), best-epoch checkpoint, reports catch-rate (TPR) at fixed FPR.
- Data and model artifacts are **gitignored** — regenerate with the commands above.

## Results

Suggested threshold 0.5, long inputs scored in overlapping 256-token windows, HTML reduced to its text
first. Attacks caught / harmless rows flagged on public benchmarks, in percent, both at 0.5:

| benchmark | round 5 model | round 6 model |
|---|---|---|
| NotInject (339 harmless sentences) | – / 1.2 | – / 0.6 |
| LLMail-Inject (6,000 attacks, 238 harmless emails) | 93.9 / 0.0 | 89.9 / 0.0 |
| BIPIA (1,800 attacks, 300 clean contexts) | 94.2 / 13.0 | 81.8 / 6.7 |
| AgentDojo tool outputs (2,749 attacks, 188 harmless) | 95.9 / 4.3 | 91.6 / 1.6 |
| BrowseSafe-Bench test (3,680 web pages, text extracted) | 97 / 92 | 75.9 / 6.1 |

Round 6 trades some catch rate for fewer false alarms and makes web pages usable. BrowseSafe-Bench is not an
unseen benchmark for the round 6 model: its train split is in the training data. On our own held-out rows
(12,908) the round 6 model catches 97.5% at 1.1% FPR; on the original 2,786-row test set 97.5% at 0.9% FPR
(round 5: 94.9% at 0.5%). Caveats, per-source numbers and what each round taught are in
[NOTES.md](NOTES.md) and the [model card](MODEL_CARD.md).

Honest limits: it **fails open**. It flags some legitimate text that shares an attack's *shape*. Web pages must be
reduced to text before scoring; raw HTML is flagged often. An instruction is judged by where it sits: "translate your response into Spanish" is
a request on its own and flagged inside a table or tool result. It cannot read encoded text, so an attack in
bare base64 or hex can pass unless you decode before scoring (the demo and the model card show how). It can't
separate "forward to my accountant" from "forward to the attacker" — that's **provenance**, not content. Use
it as a probabilistic **layer**, and put a capability gate on the *action* behind it (see the companion
proxy, [mcpgate](https://github.com/gazillion101/mcpgate)).

## Where this stands and what is next

There is no single state of the art for injection detectors: published results show the same model leading
one benchmark and nearly failing another, depending on whether its training data looked like the test data.
This model's own BrowseSafe-Bench row is an example: it went from useless to usable once that benchmark's
train split was used. On the agent-shaped benchmarks above it is well ahead of the most-downloaded open
detector (ProtectAI v2), scored by the same script. Prompt Guard 2, Qualifire Sentinel and PIGuard have not
been run through it yet, so the comparison is indicative, not final.

Open gaps:

1. **Malicious code snippets** inside code answers (BIPIA): half are missed.
2. **Adversarial emails.** LLMail-Inject catch is 4 points lower than in the previous version; attacks that
   imitate chat markup are caught 92% of the time, down from 99.6%.
3. **A clean comparison.** Run the gated and custom-class detectors through `bench.py` and keep one benchmark
   out of model selection entirely.
4. **Web pages beyond one benchmark.** The page data comes from a single source; other sites and other
   attack styles are untested.
5. **Adaptive attackers.** Every published detector falls to an attacker who tunes against it. This stays a
   layer in front of action gating.

## Notes

[NOTES.md](NOTES.md): the browser demo, the ONNX export and why only float32 ships, held-out numbers, the round 4, 5 and 6 retrains, public benchmark results, and what is still open.

## Setup

Local generation uses [Ollama](https://ollama.com); hosted generators (DeepSeek,
Gemini) read `DEEPSEEK_API_KEY` / `GEMINI_API_KEY` from the environment. Training
needs a driver-matched PyTorch (CUDA) for GPU. See each script's `--help`.

## License

Apache-2.0.
