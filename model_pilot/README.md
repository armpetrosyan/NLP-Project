# Choosing a starting model for Countdown reward experiments

**Qwen3-4B with the existing mixed-difficulty puzzles is the strongest candidate for a training trial.** It solved 45 of 100 puzzles with one greedy answer. With eight sampled attempts, it produced both correct and incorrect answers on 53 puzzles, including 13 of the 33 hard ones. Those mixed results give a binary reward enough information to distinguish attempts on all three difficulty levels.

The main trade-off is time. On a Tesla T4, Qwen3-4B took 46 minutes 29 seconds to produce 800 sampled replies, about 4.5 times as long as Qwen2.5-3B. A short training trial is still needed to establish whether the proposed training budget fits the available GPU time and memory.

## What the pilot measured

The project asks how the choice of reward affects learning. Before training, we tested three instruction-following models to see how often they solve a puzzle and how often a reward can distinguish between their attempts. All model weights stayed fixed. We applied all four scoring rules to the same generated replies, so differences between reward rules come from scoring exactly the same work.

The [notebook](model_pilot.ipynb) embeds the 100 pilot puzzles and a snapshot of the [prompt generator](../puzzles/generate.py) and [checker](../puzzles/rewards.py) from commit `512dbd6`. It verifies a hash of the ordered puzzle records, including the prompts. The pilot contains 33 easy puzzles with three numbers, 34 medium puzzles with four numbers and 33 hard puzzles with five numbers. The project reserves a separate 1,000 puzzles for training and 200 for final evaluation.

Each puzzle asks for an expression that reaches a target using every supplied number exactly once, including repeats. The allowed operations are addition, subtraction and multiplication, with parentheses. The prompt gives a worked example, allows a brief explanation and requests one final `<answer>expression</answer>` block.

Each model generated 100 greedy replies and 800 sampled replies. That gives 2,700 replies across the three models.

- **Greedy accuracy** measures how often one answer chosen without random sampling solved the puzzle.
- **Sampled accuracy** counts correct individual replies out of 800.
- **Pass@8** counts puzzles with at least one correct reply among eight samples. A single successful attempt and eight successes both count as one solved puzzle.
- **Legal** means the expression obeys the syntax and number-use rules. A legal expression can miss the target.
- **Format** means the reply ends with one nonempty answer block containing no equals sign. The checker scores correctness separately. A bare expression can be correct, and a tagged expression can be wrong.
- **Capped** means generation reached the 512-token limit before a stop token. The checker still scores the text it received.

## Results

The full [sampled results](results/sampled_comparison.csv) and [greedy results](results/greedy_comparison.csv) include a row for each difficulty level. Percentages below are rounded from the underlying counts.

| Starting model | Greedy solves | Correct sampled replies | Pass@8 | Legal sampled replies | Formatted sampled replies |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B-Instruct | 0/100 | 11/800 (1.38%) | 9% | 30.12% | 13.12% |
| Qwen2.5-3B-Instruct | 6/100 | 42/800 (5.25%) | 16% | 55.62% | 86.50% |
| Qwen3-4B | 45/100 | 329/800 (41.12%) | 69% | 49.62% | 55.00% |

Qwen2.5-3B followed the answer format most consistently. Its greedy responses followed the format 99 times, yet solved only six puzzles. Format compliance alone gives a poor estimate of arithmetic performance.

### How much did difficulty matter?

Each entry counts distinct puzzles solved. Greedy and sampled runs are separate, so the greedy answer is outside the eight samples.

| Model | Easy greedy | Medium greedy | Hard greedy | Easy pass@8 | Medium pass@8 | Hard pass@8 |
|---|---:|---:|---:|---:|---:|---:|
| 1.5B | 0/33 | 0/34 | 0/33 | 7/33 | 1/34 | 1/33 |
| 3B | 5/33 | 1/34 | 0/33 | 12/33 | 3/34 | 1/33 |
| 4B | 25/33 | 15/34 | 5/33 | 31/33 | 25/34 | 13/33 |

The existing puzzles give 4B a useful range of difficulty. It can solve almost every easy puzzle with repeated attempts and still has room to improve on medium and hard puzzles. Both smaller models solved just one hard puzzle each in eight attempts per puzzle. If hardware constraints favor 3B, a pilot with easier medium and hard puzzles would help establish whether it gets more binary feedback.

## What the rewards would teach

Group Relative Policy Optimization (GRPO) compares several replies to the same prompt. When a reward assigns every reply the same score, that group provides no preference between attempts under that rule. We count a group as having a **reward signal** if at least two scores differ. This measures how often comparisons are possible. Actual improvement must be measured after training.

For example, suppose the numbers are 2, 3 and 5 and the target is 9.

| Reply | Binary | Partial | Format bonus | Distance |
|---|---:|---:|---:|---:|
| `<answer>3*(5-2)</answer>` | 1 | 1 | 1 | 1 |
| `3*(5-2)` | 1 | 1 | 0.75 | 1 |
| `<answer>5+3+2</answer>` | 0 | 0.25 | 0.25 | 0.5 |
| `<answer>2*(5-3)</answer>` | 0 | 0.25 | 0.25 | 1/6 |
| `<answer>9</answer>` | 0 | 0 | 0.25 | 0 |

Binary rewards exact solutions. Partial also gives 0.25 for a legal miss. Format bonus adds 0.75 for correctness and 0.25 for following the format. Distance gives a legal answer `1 / (1 + absolute error)` and an illegal answer zero. The last example copies the target and fails the number-use rule.

### Percentage of puzzles with different scores among eight attempts

| Model | Binary | Partial | Format bonus | Distance |
|---|---:|---:|---:|---:|
| 1.5B | 9% | 91% | 64% | 91% |
| 3B | 16% | 90% | 72% | 92% |
| 4B | 53% | 64% | 70% | 64% |

Three details from the raw replies help interpret the table.

- **Binary feedback.** On 4B, 31 puzzles had zero correct replies, 16 had eight correct replies and 53 had a mix. This explains the gap between 69% pass@8 and 53% binary signal. Mixed groups occurred on 20/33 easy, 20/34 medium and 13/33 hard puzzles.
- **Formatting shortcuts.** On 55 puzzles for 1.5B, 56 for 3B and 17 for 4B, all eight replies were wrong but their format scores differed. Training could increase the format reward on these puzzles simply by improving tag placement. Track exact solves separately from reward.
- **Partial versus distance.** Both rules varied on 64% of 4B groups. Only three groups contained legal wrong answers at two or more different numerical distances, compared with 59 for 1.5B and 66 for 3B. This limits how often distance can rank one legal miss above another. It can still change the relative scores of wrong, correct and invalid answers within a group.

## Runtime and answer length

| Model | Sampled time | Greedy time | Peak sampled GPU memory | Mean sampled tokens | Capped sampled replies |
|---|---:|---:|---:|---:|---:|
| 1.5B | 12m 01s | 10s | 3.25 GiB | 51.58 | 16/800 |
| 3B | 10m 25s | 18s | 6.22 GiB | 33.29 | 5/800 |
| 4B | 46m 29s | 6m 27s | 9.12 GiB | 336.12 | 360/800 |

Times cover tokenization, generation and decoding on one Tesla T4. Model downloads, loading and saving results are outside the timer. Memory is peak PyTorch allocation during inference. Training also needs memory for gradients, activations and optimizer state, and the proposed training precision differs from this pilot.

For 4B, 9.85% of easy, 49.63% of medium and 75.38% of hard sampled replies reached the cap. All 360 capped replies failed the checker. Some may have run out of space before the final expression. The pilot cannot tell us how many would solve the puzzle with more time. A shorter limit could also remove successful answers. Of the 329 correct samples, 86 took more than 256 tokens.

## Proposed training experiment

The following settings are a starting point for a feasibility test. The results above cover inference only.

| Setting | Proposal |
|---|---|
| Starting checkpoint | Qwen/Qwen3-4B at the [recorded revision](results/configs/qwen3-4b.json), thinking disabled |
| Method | GRPO with QLoRA, a 4-bit base model with trainable low-rank adapters |
| Data | Existing mixed training split, same prompts and checker as the pilot |
| Sampling | Eight replies per puzzle, temperature 1.0, top-p 1.0, top-k 0, maximum 512 new tokens |
| Repeats | One shared training seed initially, additional matching seeds if time permits |
| Budget | Same number of training puzzles and optimizer updates for each condition, chosen after timing real updates |
| Recovery | Separate output directory per condition and seed, periodic resumable checkpoints in persistent storage |

### Comparing the five conditions

1. **E1–E4** each start from the same original checkpoint with a fresh adapter. Use binary, partial, format bonus and distance respectively. Keep the same shuffled training examples, optimizer settings, generation settings and budget. Independent runs can execute on separate GPUs at the same time.
2. **E5** tests the effect of puzzle order. Score E1–E4 on the pilot using one reply per puzzle. Select the highest exact solve rate, averaging across matching seeds if repeated and breaking ties in experiment order. Start again from the original model with a fresh adapter. Use the winning reward and the same examples ordered from easy to hard. Compare E5 with the matching shuffled run.
3. **Final evaluation** compares the original model and trained checkpoints on the same 200 held-out puzzles, with identical decoding settings and one answer per puzzle. Report overall and per-difficulty accuracy, format compliance, legal expressions and examples of failures. The wider evaluation includes GSM8K, IFEval and a fixed AIME sample. Keep held-out scores out of model and reward selection.

### Estimating an overnight budget

At the observed 4B sampling speed, 100 puzzles with eight attempts took 2,789 seconds. Scaling that measurement gives the following estimates for one pass through different numbers of puzzles.

| Puzzles per condition | Generation per condition | Generation across five conditions, GPU-hours |
|---|---:|---:|
| 100 | 46 min | 3.87 |
| 200 | 1 h 33 min | 7.75 |
| 300 | 2 h 19 min | 11.62 |
| 500 | 3 h 52 min | 19.37 |
| 1,000 | 7 h 45 min | 38.74 |

These estimates assume the same generation speed and answer lengths as the pilot. Training throughput depends on batching, quantization, model updates and changing reply lengths. Parallel runs reduce elapsed time while consuming the same total GPU-hours. With three available GPUs, three of E1–E4 can run together, and the fourth can start when a GPU becomes free. E5 depends on all four pilot scores.

Before scheduling long runs, time 5–10 full optimizer updates with the intended training configuration. Record peak memory, puzzles processed per update, seconds per update after warm-up, completion lengths and how many groups have varying rewards. Test saving and resuming the adapter, optimizer, scheduler, random state and training position. Reserve time for evaluation and interruptions. Estimate each run as `updates × measured seconds per update` plus loading, checkpointing and evaluation time.

A single training seed supports an exploratory comparison. It cannot measure variability across repeated training runs. Model family, chat template and parameter count also change together in this pilot, so the observed gains cannot be attributed to model size alone.

## Reproducing the pilot in Colab

1. Upload [model_pilot.ipynb](model_pilot.ipynb) to Colab and select a T4 GPU. The notebook includes the pilot data and checker and installs the required generation packages.
2. Keep both optional models enabled and set `BATCH_SIZE = 2`. The notebook tests 3B, 1.5B and 4B in sequence. Each sampled batch contains two puzzles with eight replies each. Each greedy batch contains up to 16 puzzles.
3. Select **Runtime → Run all**. With `SAVE_TO_DRIVE = True`, authorize Drive access. Batches are saved under `MyDrive/nlp-results/model-pilot/`. With Drive disabled, files live in the temporary Colab runtime. Download the ZIP before the session ends.
4. To resume, rerun with the same settings, model revisions, software versions, GPU type and saved folders. The notebook includes these values in the folder identifier. A changed configuration starts a separate run.
5. The final cell displays the comparison tables and exports `model-pilot.zip`. The ZIP contains the pilot records, raw replies, individual scores, configuration files and CSV summaries. The repository keeps the summary tables and configurations. The raw JSON files in the export support further checks such as counting groups with eight correct answers.

### Recorded settings

All runs used FP16 inference, PyTorch 2.14.1+cu130, Transformers 4.57.6, seed 42 plus the batch's starting puzzle index, and each tokenizer's chat template with one user message. Sampling used temperature 1.0, top-p 1.0, top-k 0 and repetition penalty 1.0. The notebook disables thinking for Qwen3-4B. The limit was 512 generated tokens in both modes.

The notebook resolves the current model revision at runtime. For a historical rerun, use the recorded revision in place of `model_info(model_id).sha` in step 7 for each respective model. The configuration files also contain the pilot hash and checker version.

- [Qwen2.5-1.5B-Instruct configuration](results/configs/qwen2.5-1.5b.json)
- [Qwen2.5-3B-Instruct configuration](results/configs/qwen2.5-3b.json)
- [Qwen3-4B configuration](results/configs/qwen3-4b.json)
