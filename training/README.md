# Training Qwen3-4B on Countdown

[train_grpo.ipynb](train_grpo.ipynb) contains the Colab setup, puzzle code, training script and checkpoint checks. It runs independently of the checkout. The notebook filename can change without affecting saved runs.

## Reproduce a run

1. Upload the notebook to a fresh Google Colab T4 GPU session. Choose a Drive account with enough space for checkpoints.
2. Keep `BACKEND = "hf-fallback"`, `SEED = 42` and `RUN_FULL = False`. Run all cells and allow the Drive mount. This creates a two-step format bonus test.
3. Check for `Adapter changed and all reloaded adapter tensors match.` An existing verified test may instead print `Already verified`. The full run checks the saved verification flags.
4. In the last cell set `RUN_FULL = True` and choose one `REWARD` value below. Keep `ORDER = "random"` and `PILOT = {}`. Run that cell alone.
5. After 100 steps, check the full run's `verified.json` and `checkpoint-100/`. Repeat step 4 for each remaining reward. Each condition starts from the same original model.

| Run | REWARD | Run directory |
|---|---|---|
| E1 | `binary` | `hf-fallback-random-binary-100` |
| E2 | `partial` | `hf-fallback-random-partial-100` |
| E3 | `format_bonus` | `hf-fallback-random-format_bonus-100` |
| E4 | `distance` | `hf-fallback-random-distance-100` |

The notebook mounts Drive and writes under `MyDrive/DS233-Hamlet/matched-v3/seed-42/`. The name is retained for compatibility with existing runs. `cohort.json` records the shared backend and puzzle order. After an interruption, reconnect the same Drive, repeat the setup with `RUN_FULL = False`, then select the same condition. The notebook checks for saved trainer state and skips verified runs. Preserve the entire run folder for resuming. If no checkpoint was saved, keep a backup of the incomplete folder under another name before starting again.

## Settings and files

- Base model `Qwen/Qwen3-4B` at revision `1cfa9a7208912126459214e8b04321603b3df60c`, 4-bit NF4, FP16 computation, thinking off.
- GRPO with LoRA rank 8, alpha 16, learning rate 0.00001 and beta 0. Each step uses two puzzles and eight samples per puzzle, temperature 1.0 and a 512-token completion limit.
- The notebook installs TRL 0.24.0, Transformers 4.57.6, PEFT 0.18.1 and bitsandbytes 0.49.2. The reported training runs used Hugging Face generation. The optional vLLM path and E5 curriculum mode were not used for these runs.

For the [evaluation commands](../evaluation/README.md), copy the four run directories directly under `runs/` in the checkout. Keep `checkpoint-100/adapter_config.json` and `checkpoint-100/adapter_model.safetensors` together for inference. Plotting from training logs requires `run.json` and `rollouts/step-*.json`. Keep `verified.json` and the session logs for verification. The published [per-step CSV](../results/training-curves/training_curves.csv) and [held-out replies](../results/heldout/nf4/scored.jsonl) are available without the checkpoints.

## Earlier timing trial

The [training benchmark](benchmark/training_benchmark.ipynb) was a separate T4 feasibility test using the binary reward. Its [saved output](benchmark/training_benchmark_results.json) records 10 attempted steps on 20 puzzles, nine weight updates, no overflows and 5.59 GiB peak allocated GPU memory. After warm-up it averaged 178 seconds per attempted step. The resulting 4.94-hour estimate for 200 puzzles was a projection. An uninterrupted full run took about four hours.

The trial notebook generates a configuration-specific filename. We gave the saved copy a shorter name in this folder. This trial is separate from the [external task benchmarks](../results/benchmarks/README.md).
