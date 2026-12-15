# Transfer benchmarks (lm-eval 0.4.13)

GSM8K (5-shot, flexible-extract exact match), IFEval (prompt-level strict accuracy) and AIME 2024/2025 (exact match),
greedy decoding, thinking off. The full table with 95% bootstrap intervals is in [table.md](table.md).

| Model | GSM8K | IFEval | AIME24 | AIME25 |
|---|---|---|---|---|
| Starting model | 82.5 (78.4 on the 500-question subset) | 79.3 | 23.3 | 20.0 |
| binary | 84.6 (+6.2) | 80.4 (+1.1) | 23.3 (+0.0) | 13.3 (−6.7) |
| partial | 84.4 (+6.0) | 79.7 (+0.4) | 20.0 (−3.3) | 10.0 (−10.0) |
| format_bonus | 84.0 (+5.6) | 79.9 (+0.6) | 23.3 (+0.0) | 10.0 (−10.0) |
| distance | 83.6 (+5.2) | 79.7 (+0.4) | 20.0 (−3.3) | 10.0 (−10.0) |

Brackets: paired change in points against the starting model on the same items. Trained models ran a fixed
500-question GSM8K subset; the starting model ran all 1,319 questions.

**Indicative only.** These runs attach the QLoRA adapters to the fp16 model with vLLM, not to the 4-bit base they
were trained on (see `results/heldout/README.md` for how much that mismatch changed held-out results). The
starting model ran on Colab with vLLM 0.33.0; the adapters ran on Kaggle (2× T4) with vLLM 0.35.0.

- IFEval: no regression; every change is within about one point and every interval includes zero.
- GSM8K: +5 to +6 points for all four rewards with intervals excluding zero, but the gain is nearly identical for
  every reward and the inference setup differs from the starting model's, so treat it as tentative.
- AIME: 30 problems each with one greedy answer; the changes are two or three problems and within the intervals.

Each folder holds `benchmarks.json` (settings, environment, headline metrics, timing) and per-task lm-eval
results and per-item samples.
