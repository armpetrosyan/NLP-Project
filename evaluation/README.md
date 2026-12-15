# Evaluating Countdown

Run commands from the repository root. Write new outputs under `runs/` so the [published results](../results/heldout/README.md) remain available for comparison.

## Recheck the saved answers without a GPU

Generate the puzzles with `python -m puzzles.generate`. The files under `results/heldout/` store reply text in `scored.jsonl` and the corresponding run settings in `summary.json`. The scorer expects both on each row.

Run this Python snippet from the repository root. It joins the records by run ID and deliberately discards the previous scores so the checker can evaluate each reply again.

```python
import json
from pathlib import Path
from evaluation.data import RUN_FIELDS, read_jsonl

for setup in ("nf4", "fp16"):
    folder = Path("results/heldout") / setup
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    settings = {r["run_id"]: {k: r[k] for k in RUN_FIELDS} for r in summary["runs"]}
    fields = ("run_id", "puzzle_id", "reply", "prompt_tokens", "completion_tokens")
    Path("runs").mkdir(exist_ok=True)
    with Path(f"runs/{setup}_replies.jsonl").open("w", encoding="utf-8") as out:
        for row in read_jsonl(folder / "scored.jsonl"):
            reply = {k: row[k] for k in fields}
            print(json.dumps(reply | settings[row["run_id"]]), file=out)
```

```bash
python -m evaluation score --replies runs/nf4_replies.jsonl --out runs/check-nf4
python -m evaluation score --replies runs/fp16_replies.jsonl --out runs/check-fp16
python -m evaluation.benchmarks table --results "results/benchmarks/*" --out runs/benchmarks-table
```

Compare the generated `tables.md` files with the [NF4](../results/heldout/nf4/tables.md) and [FP16](../results/heldout/fp16/tables.md) tables. Each setup has five runs of 200 replies. Generation timestamps, paths and input hashes in the provenance records will differ. The last command reconstructs [benchmarks.md](../results/benchmarks/table.md) from existing benchmark records without calling any model.

## Generate new Countdown replies on a GPU

Use a CUDA environment with PyTorch. For the primary NF4 setup use the Transformers, PEFT and bitsandbytes versions from [training](../training/README.md). Run `python -m puzzles.generate` first. The commands below use Bash, a batch size of eight as a starting point and the saved model revision. Adjust batch size for available memory.

```bash
python -m pip install transformers==4.57.6 peft==0.18.1 bitsandbytes==0.49.2 accelerate
revision=1cfa9a7208912126459214e8b04321603b3df60c
python -m evaluation.generate --split heldout --run-id base-4b-nf4 --model Qwen/Qwen3-4B --revision "$revision" --no-thinking --backend hf --load-in-4bit --batch-size 8 --out runs/nf4/base-4b-nf4/heldout.jsonl
for reward in binary partial format_bonus distance; do
    id="${reward}-random-s42-nf4"
    python -m evaluation.generate --split heldout --run-id "$id" --model Qwen/Qwen3-4B --revision "$revision" --no-thinking --backend hf --load-in-4bit --batch-size 8 --adapter "runs/hf-fallback-random-${reward}-100/checkpoint-100" --reward "$reward" --order random --seed 42 --out "runs/nf4/$id/heldout.jsonl"
done
python -m evaluation score --replies "runs/nf4/*/heldout.jsonl" --out runs/scored-nf4
```

The base run needs only the downloaded model. The loop needs the four final adapters. For the secondary FP16 experiment use a separate vLLM environment, switch to `--backend vllm`, remove `--load-in-4bit` and give the runs distinct IDs and output paths. Keep the two setups separate when scoring.

## Draw training curves from original runs

Place the four training folders under `runs/`, including `run.json` and the `rollouts/` subfolder for each. The released [per-step data](../results/training-curves/training_curves.csv) summarize each step. They do not contain the original sampled text.

```bash
python -m pip install -r requirements.txt
python -m evaluation.training_curves --runs "runs/hf-fallback-random-*-100" --out runs/curves
```

## External benchmarks on a GPU

Use a separate environment for lm-eval. See the [base environment](../results/benchmarks/base-4b/benchmarks.json) and [adapter environment](../results/benchmarks/binary-random-s42/benchmarks.json) for version records. The original runs used different versions of vLLM and different GSM8K worked examples. For a new comparison, keep one environment and a common 500-item GSM8K subset for all runs, then check that the saved prompts match. This differs from the original full 1,319-item base run.

```bash
python -m pip install "lm_eval[vllm,ifeval]==0.4.13"
revision=1cfa9a7208912126459214e8b04321603b3df60c
python -m evaluation.benchmarks run --run-id base-4b --model Qwen/Qwen3-4B --revision "$revision" --no-thinking --gsm8k-items 500 --out runs/benchmarks/base-4b
for reward in binary partial format_bonus distance; do
    id="${reward}-random-s42"
    python -m evaluation.benchmarks run --run-id "$id" --model Qwen/Qwen3-4B --revision "$revision" --no-thinking --gsm8k-items 500 --adapter "runs/hf-fallback-random-${reward}-100/checkpoint-100" --reward "$reward" --order random --seed 42 --out "runs/benchmarks/$id"
done
python -m evaluation.benchmarks table --results "runs/benchmarks/*" --out runs/new-benchmarks-table
```

Read the [comparison limits](../results/benchmarks/README.md) before interpreting the original scores.
