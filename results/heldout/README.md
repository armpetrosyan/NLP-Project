# Held-out results: four GRPO rewards on Countdown (Qwen3-4B, seed 42)

200 held-out puzzles (67 easy, 66 medium, 67 hard) outside the training split. We inspected baseline scores during development, including the token-limit comparison. One greedy reply per puzzle,
thinking off, max 512 new tokens, the same prompt as training. Scored with `python -m evaluation score`;
Δ is the paired difference against the starting model on the same puzzles, with a 95% bootstrap interval.

The adapters were trained with QLoRA on a 4-bit nf4 base. **The 4-bit table is the main result**: every model,
the starting model included, runs on the same 4-bit base the adapters were trained on. The fp16 table tests the
same adapters on the FP16 model with a different inference backend.

## Main result: 4-bit nf4 base, as in training (2026-12-15)

Generated with `python -m evaluation.generate --backend hf --load-in-4bit` (transformers 4.57, bitsandbytes 0.49.2,
nf4 with double quantization, fp16 compute), Colab T4.

| Run | Condition | Seed | n | Exact % [95% CI] | Δ vs base, pp [95% CI] | Easy % (n=67) | Medium % (n=66) | Hard % (n=67) | Legal % | Format % | Mean absolute error (legal n) | Wrong but credited % | Mean chars | Cut off at 512 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base-4b-nf4 | base | – | 200 | 45.5 [38.5, 52.5] | – | 68.7 | 51.5 | 16.4 | 47.5 | 52.0 | 0.24 (95) | – | 776 | 96 |
| distance-random-s42-nf4 | distance/random | 42 | 200 | 54.5 [47.5, 61.5] | +9.0 [+2.5, +16.0] | 83.6 | 63.6 | 16.4 | 57.0 | 61.5 | 0.21 (114) | 2.5 | 660 | 77 |
| binary-random-s42-nf4 | binary/random | 42 | 200 | 52.0 [45.5, 59.5] | +6.5 [+0.0, +13.0] | 74.6 | 62.1 | 19.4 | 57.5 | 62.5 | 0.57 (115) | 0.0 | 600 | 75 |
| partial-random-s42-nf4 | partial/random | 42 | 200 | 52.0 [45.0, 59.0] | +6.5 [-0.5, +13.0] | 82.1 | 60.6 | 13.4 | 61.0 | 64.5 | 3.65 (122) | 9.0 | 604 | 71 |
| format_bonus-random-s42-nf4 | format_bonus/random | 42 | 200 | 44.5 [37.5, 51.5] | -1.0 [-8.5, +6.0] | 64.2 | 53.0 | 16.4 | 64.5 | 69.5 | 4.32 (129) | 25.0 | 559 | 61 |

- distance is the only reward whose interval excludes zero; binary sits on the edge, partial just includes zero.
- Gains come from easy and medium puzzles; hard puzzles stay at 13–19% for every model.
- The format bonus gave the most correctly formatted replies. Accuracy did not improve, and 25% of all replies earned credit despite being wrong.
- One seed per reward: the order of distance, binary and partial is not reliable.

## Secondary: same adapters on the FP16 model (2026-12-15)

Generated with vLLM 0.35 in fp16 (`python -m evaluation.generate`, default backend), Colab T4. The starting model
was regenerated the same day under the same vLLM version (41.5%; 42.0% on 2026-12-14).

| Run | Condition | Seed | n | Exact % [95% CI] | Δ vs base, pp [95% CI] | Easy % (n=67) | Medium % (n=66) | Hard % (n=67) | Legal % | Format % | Mean absolute error (legal n) | Wrong but credited % | Mean chars | Cut off at 512 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base-4b | base | – | 200 | 41.5 [35.0, 48.5] | – | 62.7 | 40.9 | 20.9 | 53.0 | 58.0 | 1.78 (106) | – | 666 | 84 |
| distance-random-s42 | distance/random | 42 | 200 | 42.0 [35.5, 49.0] | +0.5 [-6.0, +6.5] | 61.2 | 48.5 | 16.4 | 53.5 | 59.0 | 4.46 (107) | 11.5 | 663 | 82 |
| partial-random-s42 | partial/random | 42 | 200 | 39.5 [32.5, 46.5] | -2.0 [-9.5, +5.5] | 52.2 | 50.0 | 16.4 | 59.5 | 67.5 | 7.76 (119) | 20.0 | 559 | 65 |
| binary-random-s42 | binary/random | 42 | 200 | 26.5 [20.5, 33.0] | -15.0 [-22.5, -7.5] | 46.3 | 19.7 | 13.4 | 64.5 | 72.5 | 12.34 (129) | 0.0 | 377 | 55 |
| format_bonus-random-s42 | format_bonus/random | 42 | 200 | 25.5 [19.5, 31.5] | -16.0 [-23.5, -8.5] | 44.8 | 18.2 | 13.4 | 69.5 | 81.0 | 11.23 (139) | 55.5 | 321 | 38 |

## Why the two tables disagree

The same adapter gives very different results across the two evaluation setups.

| Reward | Δ vs base, 4-bit | Δ vs base, fp16 | Mean chars: 4-bit / fp16 / end of training |
|---|---|---|---|
| distance | +9.0 | +0.5 | 660 / 663 / 701 |
| binary | +6.5 | -15.0 | 600 / 377 / 625 |
| partial | +6.5 | -2.0 | 604 / 559 / 648 |
| format_bonus | -1.0 | -16.0 | 559 / 321 / 604 |

Binary and format bonus produced much shorter replies in the FP16 run. The two evaluations used the same prompts and token limit, but both the precision and the backend changed. We cannot isolate either effect. We use the NF4 result as primary because it matches training more closely.

"End of training" = mean reply length over training steps 81–100, from the rollout logs
(see `results/training-curves/`).

## Settings and sources

- Model `Qwen/Qwen3-4B`, revision `1cfa9a7208912126459214e8b04321603b3df60c`, `--no-thinking`, greedy, 512 new tokens.
- Puzzles: `python -m puzzles.generate` (seed 42), split `heldout`.
- Adapters: `checkpoint-100` of the training runs `hf-fallback-random-<reward>-100` (QLoRA r=8, alpha 16, q/k/v/o,
  lr 1e-5, beta 0, 8 generations, 100 steps x 2 puzzles, random order, seed 42).
- Full outputs of `python -m evaluation score`, in this folder: `nf4/` (main) and `fp16/` (secondary), each with
  `tables.md`, `runs.csv`, `summary.json` and `scored.jsonl` (every reply with its checks and scores, 1,000 rows).
  The original generation files are external. See the [evaluation guide](../../evaluation/README.md) to rescore the saved replies.
