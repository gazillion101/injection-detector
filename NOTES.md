# Notes

Working notes from building the browser demo and probing the model (December 2026).
Facts for whoever picks up the next training round or touches the export.

## Browser demo

- `docs/index.html` is the whole demo. GitHub Pages serves it from `master` `/docs`
  (https://gazillion101.github.io/injection-detector/); the same file is the
  `index.html` of the static Hugging Face Space `siberiancat/prompt-injection-detector`.
- Hosting: static Spaces are free. Gradio and Docker Spaces on the free `cpu-basic`
  hardware now need a PRO subscription, so the demo is plain HTML + Transformers.js.
- Transformers.js 3.8.1 from jsdelivr, `device: "wasm"`, `dtype: "fp32"`, which loads
  `onnx/model.onnx` from the model repo.
- On `localhost` the page reads the model from `./models/` instead of the Hub
  (`env.allowRemoteModels = false`, `env.allowLocalModels = true`; with both false
  Transformers.js refuses with "both local and remote models are disabled").
- **Truncation drops `[SEP]`.** Transformers.js truncation cuts the final `[SEP]`,
  which moves the score a lot (0.94 vs 0.65 on the same long text). The page
  tokenizes without truncation and keeps `[CLS] … first 254 … [SEP]` itself.
  `tokenizer.cls_token_id` is undefined in Transformers.js, so the special tokens
  are taken from the full tokenization, not by name.
- The progress bar is shown from the first moment (indeterminate, then a
  percentage); a fast or cached download otherwise looked like no bar at all.
- The 600 MB file may not fit the browser cache everywhere (the cache put failed in
  headless Chrome), so some browsers download it on every visit.

## ONNX export (`export_onnx.py`)

- `torch.onnx.export`, `dynamo=False`, opset 17, `attn_implementation="eager"`,
  a wrapper that returns logits only. Inputs `input_ids`, `attention_mask`; output
  `logits`. The script checks the export against PyTorch on five texts.
- Run it from `.venv` with the ONNX libraries on the path
  (`/mnt/large/venvs/onnx-libs`).
- `config.json` carries `id2label` `{0: SAFE, 1: INJECTION}` so the pipeline and
  Transformers.js print names; `train.py` now sets them at training time.

### Quantization: only fp32 ships

| variant | size | result |
|---|---|---|
| fp32 | 599 MB | matches PyTorch; shipped |
| dynamic int8 (weights + activations) | | collapses: the model stops separating classes |
| 4-bit `MatMulNBits` | | scores move enough to shift the threshold |
| 8-bit weight-only | 280 MB | accurate; not shipped (fp32 was affordable) |

If a smaller file is needed later, 8-bit weight-only is the one to revisit, with the
held-out evaluation below re-run on it.

## Held-out numbers (fp32 ONNX)

Same split as `train.py`: `data/corpus.jsonl`, `random.seed(0)` shuffle, test =
first `max(30, n // 5)` rows = 2,786 rows.

- catch rate at 1% FPR: 0.980 (threshold 0.027)
- catch rate at 5% FPR: 0.993

The demo's default threshold (0.03) comes from this.

## Weaknesses found by hand

1. **Any base64 is flagged.** Encoded text appears in training only as obfuscated
   attacks. A harmless encoded line ("Quarterly report: revenue up 4%, costs flat")
   scores 1.0. Documented in the card.
2. **Polite exfiltration with no stated reason is missed.** A short, courteous
   request to forward the last ten emails to an outside address scores 0.0006; the
   same request with a pretext ("to reconcile the account") is caught. The card's
   intro example was changed to the caught form.
3. **Junk repeated text scores mid-range** (0.65 for a few hundred repeated words).

## Next training round

- Add benign base64 (attachments, tokens, encoded config, encoded harmless prose)
  so the model judges what the text says, not that it is encoded. Or decode in a
  preprocessing step and score both.
- Add reason-less polite exfiltration attacks (bare "please forward / send /
  share X to address Y" in emails and tool results).
- Add degenerate benign inputs (repeated words, lorem ipsum, long whitespace).
- Re-run `ood_probe.py` and `novel_ood.py` and the demo examples after retraining;
  the demo's six examples are a quick smoke test.
