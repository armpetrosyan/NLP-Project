# Transfer benchmarks (lm-eval 0.4.13)

GSM8K (5-shot, flexible-extract exact match), IFEval (prompt-level strict accuracy) and AIME 2024/2025 (exact match),
greedy decoding, thinking off. The full table with 95% bootstrap intervals is in [table.md](table.md).

| Model | GSM8K | IFEval | AIME24 | AIME25 |
|---|---|---|---|---|
| Starting model | 78.4 (matched subset) | 79.3 | 23.3 | 20.0 |
| binary | 84.6 (+6.2) | 80.4 (+1.1) | 23.3 (+0.0) | 13.3 (−6.7) |
| partial | 84.4 (+6.0) | 79.7 (+0.4) | 20.0 (−3.3) | 10.0 (−10.0) |
| format_bonus | 84.0 (+5.6) | 79.9 (+0.6) | 23.3 (+0.0) | 10.0 (−10.0) |
| distance | 83.6 (+5.2) | 79.7 (+0.4) | 20.0 (−3.3) | 10.0 (−10.0) |

Brackets: paired change in points against the starting model on the same items. Trained models ran a fixed
500-question GSM8K subset. The starting model solved 392 of those 500 (78.4%) and 1,088 of all 1,319 (82.5%). The generated table shows its full score, while the differences use the matched subset.

**Interpret these comparisons with care.** We ran external tests on the FP16 base with vLLM. Our [main Countdown evaluation](../heldout/README.md) used NF4 and Transformers. For external tests the starting model used Colab and vLLM 0.33.0, while the adapters used Kaggle and vLLM 0.35.0.

- **GSM8K.** The questions and expected answers matched. The worked examples in the prompts differed between the starting model and the adapters on 499 of 500 questions. All four adapters saw identical prompts to one another. The 5.2–6.2 point gains cannot be attributed to training alone.
- **IFEval.** Gains ranged from 0.4 to 1.1 points. Every paired interval included zero.
- **AIME.** Each year had just 30 questions. The 2025 decline amounted to two or three questions per adapter.

Each folder holds `benchmarks.json` (settings, environment, headline metrics, timing) and per-task lm-eval
results and per-item samples.
