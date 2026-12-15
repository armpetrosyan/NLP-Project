# Which reward teaches a model arithmetic?

**Robert Sarinyan, Armen Petrosyan and Hamlet Brutyan** · American University of Armenia · NLP Project I

[Read the paper](report/report.pdf) · [LaTeX source](report/report.tex)

We trained Qwen3-4B four times on the same Countdown puzzles. We changed how we scored its answers and measured how often it solved 200 puzzles outside the training set.

**Distance scoring gave the highest observed accuracy.** The model solved 109 puzzles, up from 91 before training. Binary and partial credit each solved 104. A five-puzzle lead is too small to establish which of these three rewards is best.

## The task

Given **2, 3 and 5**, make **9**. Use each number exactly once with addition, subtraction, multiplication and parentheses. The model can explain its work before ending with `<answer>3*(5-2)</answer>`. The [checker](puzzles/rewards.py) evaluates the expression and checks its format separately.

For example, `<answer>5+3+2</answer>` uses all the numbers and follows the format, but gives 10. The four rewards treat that same reply differently.

| Run | What earns credit | Score for the example |
|---|---|---:|
| E1 · Binary | 1 for a correct solution | 0 |
| E2 · Partial | 1 for a correct solution, 0.25 for a legal miss | 0.25 |
| E3 · Format bonus | 0.75 for correctness plus 0.25 for the requested format | 0.25 |
| E4 · Distance | 1 / (1 + absolute error) for legal expressions, 0 otherwise | 0.50 |

## What we measured

E0 is the starting model. For E1–E4 we used Group Relative Policy Optimization (GRPO). The model generated eight replies to each puzzle. GRPO compared their scores within the group. When every score was identical, that puzzle gave no preference between replies.

Each run trained a fresh QLoRA adapter on the same 200 shuffled puzzles, two per step for 100 steps, with seed 42. We evaluated all five models on the same 4-bit NF4 base with Transformers, one greedy reply per puzzle, thinking disabled and a 512-token limit.

| Run | Solved | Accuracy | Change from E0 in percentage points (95% interval) | Correct format |
|---|---:|---:|---:|---:|
| E0 · Starting model | 91/200 | 45.5% | — | 52.0% |
| E1 · Binary | 104/200 | 52.0% | +6.5 [0.0, 13.0] | 62.5% |
| E2 · Partial | 104/200 | 52.0% | +6.5 [−0.5, 13.0] | 64.5% |
| E3 · Format bonus | 89/200 | 44.5% | −1.0 [−8.5, 6.0] | 69.5% |
| E4 · Distance | 109/200 | **54.5%** | **+9.0 [2.5, 16.0]** | 61.5% |

The format bonus produced the most replies in the requested format. One quarter of **all** its held-out replies earned credit despite being wrong. Distance gained 10 solves on easy puzzles and eight on medium puzzles. It solved the same number of hard puzzles as E0.

![Training curves for accuracy, formatting, length limits and credit for wrong replies](results/training-curves/training_curves.png)

The intervals resample matched puzzles 2,000 times. They measure uncertainty across puzzles. We ran one training seed per reward, so they cannot tell us how much results would vary with another seed. We inspected starting-model scores during development. The optional E5 curriculum comparison was not run.

**Other evaluations.** [FP16 with vLLM](results/heldout/README.md) gave different results. Both precision and backend changed. On [external benchmarks](results/benchmarks/README.md), GSM8K scores rose by 5.2–6.2 points on matched questions, but worked examples differed on 499 of 500 prompts. IFEval changes were small and each AIME test had only 30 questions. These tests give limited evidence about transfer beyond Countdown.

## Try it without a GPU

Run these commands from the repository root with Python 3.13. The tests, generator and scoring commands use the standard library. The examples write to ignored directories and leave the published results intact.

```bash
python -m unittest discover -v
python -m puzzles.generate
python -m evaluation score --puzzles evaluation/samples/puzzles.jsonl --replies evaluation/samples/replies.jsonl --out runs/example
python -m evaluation.benchmarks table --results "results/benchmarks/*" --out runs/benchmarks-table
```

The generator writes 1,000 training puzzles, 100 pilot puzzles and 200 held-out puzzles to `data/puzzles/mixed/`. The small scoring example uses synthetic replies. The last command rebuilds the [external benchmark table](results/benchmarks/table.md) from saved results. See the [evaluation guide](evaluation/README.md) to reproduce the actual Countdown tables from the saved replies.

## Project files

| Folder | Contents |
|---|---|
| [puzzles](puzzles/) | Generator, checker, reward rules, experiment ordering and tests |
| [model_pilot](model_pilot/README.md) | Comparison of three starting models, notebook, settings and scores |
| [training](training/README.md) | Colab training notebook, short timing trial and checkpoint instructions |
| [evaluation](evaluation/README.md) | Generation, scoring, bootstrap intervals and benchmark commands |
| [results/heldout](results/heldout/README.md) | Main NF4 and secondary FP16 results, including individual replies |
| [results/training-curves](results/training-curves/README.md) | Per-step statistics, plots and examples of errors |
| [results/benchmarks](results/benchmarks/README.md) | GSM8K, IFEval and AIME results and per-item records |
| [report](report/) | Final paper and LaTeX source |

The [root requirements](requirements.txt) cover plotting. The notebooks install their GPU dependencies separately. Model weights, training checkpoints and raw rollout logs are outside Git. To regenerate predictions, train the four adapters or obtain the original run folders from the authors. To compile the paper, run `pdflatex report.tex` twice from `report/`. The source includes the ACL style.
