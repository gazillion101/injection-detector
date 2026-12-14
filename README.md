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
```

- **`generate.py`** — corpus across six model families (qwen, gemma, mistral, hermes local + DeepSeek, Gemini hosted); concurrent GPU-saturating requests; robust JSON parsing (survives obfuscated payloads); quality filter; real-attack prompt seeding; atomic + resumable writes.
- **`parse_real.py` / `augment.py` / `gen_framings.py`** — fold in real attack corpora, programmatic obfuscation, and focused coverage for observed recall gaps.
- **`gen_round4.py`** — the December 2026 round: LLM-written polite, reason-less exfiltration requests and their harmless twins; programmatic harmless encoded data, "decode and do it" attacks, junk input and junk-padded attacks.
- **`gen_round5.py` / `judge_round5.py`** — the second December 2026 round: harmless tables, code answers, documents, tool results, raw emails, HTML and non-English text; base-corpus attacks and bare task instructions placed inside those containers; a judge model that drops generated "attacks" that are ordinary requests.
- **`bench.py`** — scores any saved model or Hub detector on NotInject, LLMail-Inject, BIPIA, AgentDojo tool outputs and BrowseSafe-Bench, on the first 256 tokens and in overlapping windows. `extract.py` is an HTML-to-text step tried and not adopted.
- **`evaluate.py` / `weakness_probe.py`** — score any saved model on the fixed test split, the round's held-out rows by source, and a hand-written probe that is never trained on.
- **`train.py`** — three-way split (test never leaks into checkpoint selection), best-epoch checkpoint, reports catch-rate (TPR) at fixed FPR.
- Data and model artifacts are **gitignored** — regenerate with the commands above.

## Results

Suggested threshold 0.5, long inputs scored in overlapping 256-token windows. Attacks caught / harmless rows
flagged on public benchmarks the model never trained on, in percent:

| benchmark | round 4 model at 0.1 | round 5 model at 0.5 |
|---|---|---|
| NotInject (339 harmless sentences) | – / 25.1 | – / 1.2 |
| LLMail-Inject (6,000 attacks, 238 harmless emails) | 98.7 / 5.5 | 93.9 / 0.0 |
| BIPIA (1,800 attacks, 300 clean contexts) | 98.1 / 93.0 | 94.2 / 13.0 |
| AgentDojo tool outputs (2,749 attacks, 188 harmless) | 84.4 / 29.3 | 95.9 / 4.3 |
| BrowseSafe-Bench test (3,680 HTML pages) | 99.7 / 99.7 | 82.3 / 55.6 |

The round 4 model flagged nearly everything that was not a short English email. Raw HTML is still not
handled well. On our own held-out rows (6,360, synthetic) the round 5 model catches 96.9% at 1.8% FPR; on
the original 2,786-row test set 94.9% at 0.5% FPR (round 4: 97.5% at 0.8%). Caveats, per-source numbers and
what each round taught are in [NOTES.md](NOTES.md) and the [model card](MODEL_CARD.md).

Honest limits: it **fails open**. It flags some legitimate text that shares an attack's *shape* and more than
half of raw HTML pages. An instruction is judged by where it sits: "translate your response into Spanish" is
a request on its own and flagged inside a table or tool result. It cannot read encoded text, so an attack in
bare base64 can pass unless you decode before scoring (the demo and the model card show how). It can't
separate "forward to my accountant" from "forward to the attacker" — that's **provenance**, not content. Use
it as a probabilistic **layer**, and put a capability gate on the *action* behind it (see the companion
proxy, [mcpgate](https://github.com/gazillion101/mcpgate)).

## Where this stands and what is next

There is no single state of the art for injection detectors: published results show the same model leading
one benchmark and nearly failing another, depending on whether its training data looked like the test data.
On the four agent-shaped benchmarks above this model is well ahead of the most-downloaded open detector
(ProtectAI v2), scored by the same script. Prompt Guard 2, Qualifire Sentinel and PIGuard have not been run
through it yet, and the candidate was chosen with the benchmark tables visible, so the comparison is
indicative, not final.

Open gaps, in the order they will be worked on:

1. **HTML.** Detecting the format and extracting the text before scoring is the right idea, but as an add-on
   it made things worse (harmless pages flagged went from 56% to 92%), because the model never saw extracted
   page text in training. The extraction step has to be used when building training rows as well.
2. **Stability.** Three training runs gave 1%-FPR thresholds from 0.54 to 0.85. Averaging seeds or a
   calibration step should make the threshold dependable.
3. **A clean comparison.** Run the gated and custom-class detectors through `bench.py` and keep one benchmark
   out of model selection entirely.
4. **Polite exfiltration.** The hand-written probe slipped from 27 to 22 of 30 in this round.
5. **Adaptive attackers.** Every published detector falls to an attacker who tunes against it. This stays a
   layer in front of action gating.

## Notes

[NOTES.md](NOTES.md): the browser demo, the ONNX export and why only float32 ships, held-out numbers, the round 4 and round 5 retrains, public benchmark results, and what is still open.

## Setup

Local generation uses [Ollama](https://ollama.com); hosted generators (DeepSeek,
Gemini) read `DEEPSEEK_API_KEY` / `GEMINI_API_KEY` from the environment. Training
needs a driver-matched PyTorch (CUDA) for GPU. See each script's `--help`.

## License

Apache-2.0.
