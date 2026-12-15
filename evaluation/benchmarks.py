"""External benchmarks with lm-eval: GSM8K, IFEval and a fixed AIME sample (AIME 2024 + 2025).

These check whether GRPO training on Countdown helps other math problems or hurts instruction
following. Every model (starting model and E1-E4 checkpoints) uses exactly the settings in BENCHMARKS.

Run one model (Colab or Kaggle GPU; needs `pip install "lm_eval[vllm,ifeval]==0.4.13"`; the ifeval extra adds langdetect and nltk):

    python -m evaluation.benchmarks run --run-id base-4b --model Qwen/Qwen3-4B --no-thinking \
        --out runs/benchmarks/base-4b

    python -m evaluation.benchmarks run --run-id binary-random-s42 --model Qwen/Qwen3-4B --no-thinking \
        --adapter runs/hf-fallback-random-binary-100/checkpoint-100 --reward binary --order random --seed 42 \
        --gsm8k-items 500 --out runs/benchmarks/binary-random-s42

Build the comparison table from saved results (no GPU, no model calls):

    python -m evaluation.benchmarks table --results "results/benchmarks/*" --out runs/benchmarks-table

Model calls are cached in an SQLite file per model and adapter (lm-eval's request cache), so a rerun
or a resumed session does not query the model again for finished requests.
"""

import argparse
import datetime
import glob
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from statistics import mean

from .generate import _environment, adapter_digest, resolve_revision
from .metrics import bootstrap_ci

LM_EVAL_VERSION = "0.4.13"

# Frozen benchmark settings. Changing any of these means rerunning every model.
#   headline: (metric, filter) used in the comparison table and for confidence intervals.
#   AIME 2024 may be in the starting model's training data; AIME 2025 is after its release.
BENCHMARKS = {
    "gsm8k": {
        "task": "gsm8k", "num_fewshot": 5, "gen_kwargs": {"max_gen_toks": 512},
        "headline": ("exact_match", "flexible-extract"), "also": [("exact_match", "strict-match")],
    },
    "ifeval": {
        "task": "ifeval", "num_fewshot": 0, "gen_kwargs": {"max_gen_toks": 1280},
        "headline": ("prompt_level_strict_acc", "none"), "also": [("inst_level_strict_acc", "none")],
    },
    "aime24": {
        "task": "aime24", "num_fewshot": 0, "gen_kwargs": {"max_gen_toks": 3072},
        "headline": ("exact_match", "none"), "also": [],
    },
    "aime25": {
        "task": "aime25", "num_fewshot": 0, "gen_kwargs": {"max_gen_toks": 3072},
        "headline": ("exact_match", "none"), "also": [],
    },
}
MODEL_SETTINGS = {"dtype": "float16", "max_model_len": 4096, "seed": 0}
# --load-in-4bit runs on transformers instead of vLLM, in the nf4 setup of QLoRA training. Batch sizes fit a 16 GB T4
# (AIME's long replies need a small batch); --batch-size overrides them after an out-of-memory error. Decoding is
# greedy, but padding in a different batch can still flip a rare reply through fp16 rounding.
HF_4BIT_BATCH_SIZES = {"gsm8k": 32, "ifeval": 32, "aime24": 8, "aime25": 8}
EVAL_SETTINGS = {"apply_chat_template": True, "fewshot_as_multiturn": True, "random_seed": 0,
                 "numpy_random_seed": 0, "torch_random_seed": 0, "fewshot_random_seed": 0}


def select_items(size, count, seed=0):
    """A fixed, sorted random subset of item indices, or None for the whole task."""
    if count is None or count >= size:
        return None
    return sorted(random.Random(seed).sample(range(size), count))


def _json_default(value):
    try:
        return value.item()
    except AttributeError:
        return str(value)


def _cache_name(identity):
    blob = json.dumps(identity, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _load_model(args, revision, model_settings):
    """The lm-eval model: vLLM in fp16, or transformers with the 4-bit nf4 base the QLoRA adapters were trained on."""
    if not args.load_in_4bit:
        from lm_eval.models.vllm_causallms import VLLM

        return VLLM(
            pretrained=args.model, revision=revision, lora_local_path=args.adapter, max_lora_rank=args.max_lora_rank,
            gpu_memory_utilization=args.gpu_memory_utilization, batch_size="auto", **model_settings,
        )
    from lm_eval.models.huggingface import HFLM

    from .generate import load_hf_model

    tokenizer, network, _ = load_hf_model(args.model, revision, args.adapter, quantization="nf4")
    return HFLM(pretrained=network, tokenizer=tokenizer, max_length=model_settings["max_model_len"],
                batch_size=1, enable_thinking=model_settings.get("enable_thinking"))


def run_benchmarks(args):
    import lm_eval

    if lm_eval.__version__ != LM_EVAL_VERSION:
        print(f"warning: lm-eval {lm_eval.__version__} is installed; the frozen settings use {LM_EVAL_VERSION}")

    revision = resolve_revision(args.model, args.revision)
    adapter_sha = adapter_digest(args.adapter)
    names = args.tasks or list(BENCHMARKS)
    # Qwen3 thinks by default; --no-thinking turns it off. Absent otherwise, so earlier caches stay valid.
    model_settings = {**MODEL_SETTINGS, **({"enable_thinking": False} if args.no_thinking else {})}
    if args.load_in_4bit:
        # Also only present when used: 4-bit results get their own cache and cannot mix with fp16 ones.
        model_settings |= {"backend": "hf", "quantization": "nf4"}
    identity = {"model": args.model, "revision": revision, "adapter_sha256": adapter_sha,
                "lm_eval": lm_eval.__version__, **model_settings}
    cache = str(Path(args.cache_dir) / f"lm-eval-{_cache_name(identity)}")

    lm = _load_model(args, revision, {k: v for k, v in model_settings.items() if k not in ("backend", "quantization")})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    record = {
        "run_id": args.run_id, "reward": args.reward, "order": args.order, "seed": args.seed,
        "model": args.model, "model_revision": revision, "checkpoint": args.adapter, "adapter_sha256": adapter_sha,
        "model_settings": model_settings, "eval_settings": EVAL_SETTINGS, "tasks": {},
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "environment": {**_environment(), "lm_eval": lm_eval.__version__},
    }
    # Keep tasks finished by earlier invocations for the same model, so benchmarks can run one at a time.
    saved = out / "benchmarks.json"
    if saved.exists():
        previous = json.loads(saved.read_text(encoding="utf-8"))
        same = ("run_id", "model", "model_revision", "adapter_sha256", "model_settings", "eval_settings")
        if any(previous.get(key) != record[key] for key in same):
            raise SystemExit(f"{saved} belongs to a different run or settings; choose another --out")
        record["tasks"] = previous["tasks"]

    for name in names:
        spec = BENCHMARKS[name]
        task_began = time.perf_counter()
        items = None
        if name == "gsm8k" and args.gsm8k_items:
            items = select_items(1319, args.gsm8k_items)
        if args.load_in_4bit:
            lm.batch_size_per_gpu = args.batch_size or HF_4BIT_BATCH_SIZES[name]
        result = lm_eval.simple_evaluate(
            model=lm, tasks=[spec["task"]], num_fewshot=spec["num_fewshot"], gen_kwargs=spec["gen_kwargs"],
            samples={spec["task"]: items} if items else None, use_cache=cache, log_samples=True,
            **EVAL_SETTINGS,
        )
        samples = result.pop("samples", {}).get(spec["task"], [])
        with (out / f"{name}_samples.jsonl").open("w", encoding="utf-8") as handle:
            for sample in samples:
                handle.write(json.dumps(sample, ensure_ascii=False, default=_json_default) + "\n")
        (out / f"{name}_lm_eval.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
        metrics = result["results"][spec["task"]]
        record["tasks"][name] = {
            "task": spec["task"], "num_fewshot": spec["num_fewshot"], "gen_kwargs": spec["gen_kwargs"],
            "items": items, "n": len({s["doc_id"] for s in samples}),
            "metrics": {key: value for key, value in metrics.items() if key != "alias"},
            "seconds": round(time.perf_counter() - task_began, 1),
        }
        print(f"{name}: {_headline_text(name, record['tasks'][name])}")
        # Save after every task so a disconnected session keeps the finished ones.
        record["wall_clock_seconds"] = round(sum(task["seconds"] for task in record["tasks"].values()), 1)
        saved.write_text(json.dumps(record, indent=2, default=_json_default), encoding="utf-8")

    print(f"Wrote {out / 'benchmarks.json'} and per-task samples to {out}")


def _headline_text(name, task):
    metric, filter_key = BENCHMARKS[name]["headline"]
    value = task["metrics"].get(f"{metric},{filter_key}")
    return "missing" if value is None else f"{100 * value:.1f}% {metric} ({filter_key}), n={task['n']}"


# --- Comparison table from saved results (no GPU needed) ---

def per_item_scores(path, metric, filter_key):
    """{doc_id: 0/1 score} from a samples file, for one metric and filter."""
    scores = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            sample = json.loads(line)
            if sample.get("filter") == filter_key and metric in sample:
                scores[sample["doc_id"]] = float(sample[metric])
    return scores


def load_results(directories):
    runs = []
    for directory in directories:
        directory = Path(directory)
        record = json.loads((directory / "benchmarks.json").read_text(encoding="utf-8"))
        record["scores"] = {}
        for name, task in record["tasks"].items():
            metric, filter_key = BENCHMARKS[name]["headline"]
            scores = per_item_scores(directory / f"{name}_samples.jsonl", metric, filter_key)
            if task.get("items"):
                # Some lm-eval versions number a subset 0..k-1 in dataset order, others keep the dataset's
                # own indices. Map back only in the first case.
                original = sorted(task["items"])
                if set(scores) == set(range(len(original))) and original != list(range(len(original))):
                    scores = {original[doc_id]: value for doc_id, value in scores.items()}
                elif not set(scores) <= set(original):
                    raise ValueError(f"{directory}/{name}: sample ids do not match the subset items")
            record["scores"][name] = scores
        runs.append(record)
    return runs


def _paired(scores, base):
    """Paired difference on the run's items. A subset run is compared with the same items of a full baseline."""
    if not scores or not set(scores) <= set(base):
        return None
    differences = [scores[i] - base[i] for i in sorted(scores)]
    return mean(differences), bootstrap_ci(differences)


def benchmark_table(runs, baseline_id=None):
    if baseline_id is None:
        bases = [r["run_id"] for r in runs if r["reward"] is None]
        baseline_id = bases[0] if len(bases) == 1 else None
    base = next((r for r in runs if r["run_id"] == baseline_id), None)
    names = [name for name in BENCHMARKS if any(name in r["scores"] for r in runs)]
    header = ["Run", "Reward", "Order", "Seed"]
    for name in names:
        metric, filter_key = BENCHMARKS[name]["headline"]
        header += [f"{name} % [95% CI]", f"{name} Δ vs base, pp [95% CI]"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for run in runs:
        cells = [run["run_id"], run["reward"] or "–", run["order"] or "–", "–" if run["seed"] is None else str(run["seed"])]
        for name in names:
            scores = run["scores"].get(name)
            if not scores:
                cells += ["–", "–"]
                continue
            values = list(scores.values())
            low, high = bootstrap_ci(values)
            cells.append(f"{100 * mean(values):.1f} [{100 * low:.1f}, {100 * high:.1f}] (n={len(values)})")
            paired = None if base is None or run is base or name not in base["scores"] else \
                _paired(scores, base["scores"][name])
            if paired is None:
                cells.append("–")
            else:
                diff, (low, high) = paired
                cells.append(f"{100 * diff:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]")
        lines.append("| " + " | ".join(cells) + " |")
    notes = ["Headline metrics: " + "; ".join(
        f"{name} = {BENCHMARKS[name]['headline'][0]} ({BENCHMARKS[name]['headline'][1]})" for name in names)]
    if base is not None:
        notes.append(f"Δ = paired difference against `{baseline_id}` on the same items.")
    return "\n".join(lines) + "\n\n" + "\n".join(notes)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m evaluation.benchmarks", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Run the benchmarks for one model or checkpoint (GPU)")
    run.add_argument("--run-id", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--revision", help="Model commit hash (default: resolve the current one and record it)")
    run.add_argument("--adapter", help="LoRA adapter directory; omit for the starting model")
    run.add_argument("--reward", choices=("binary", "partial", "format_bonus", "distance"))
    run.add_argument("--order", choices=("random", "curriculum"))
    run.add_argument("--seed", type=int)
    run.add_argument("--tasks", nargs="+", choices=tuple(BENCHMARKS), help="Default: all of " + ", ".join(BENCHMARKS))
    run.add_argument("--gsm8k-items", type=int, help="Fixed random subset of GSM8K test items (default: all 1,319)")
    run.add_argument("--no-thinking", action="store_true", help="Turn off thinking in the chat template (Qwen3)")
    run.add_argument("--load-in-4bit", action="store_true",
                     help="Run on transformers with the 4-bit nf4 base used in QLoRA training (needs bitsandbytes, peft)")
    run.add_argument("--batch-size", type=int, help="With --load-in-4bit: override the per-task batch size")
    run.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    run.add_argument("--max-lora-rank", type=int, default=64)
    run.add_argument("--cache-dir", default="cache/lm-eval")
    run.add_argument("--out", required=True)

    table = commands.add_parser("table", help="Compare saved benchmark results (no GPU)")
    table.add_argument("--results", nargs="+", required=True, help="Result directories or glob patterns")
    table.add_argument("--baseline", help="Run ID of the starting model (default: the only reward-free run)")
    table.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    if args.command == "run":
        if (args.reward is None) != (args.order is None) or (args.reward is None) != (args.seed is None):
            parser.error("give --reward, --order and --seed together for a trained run, or none for the starting model")
        if (args.adapter is None) != (args.reward is None):
            parser.error("a trained run needs --adapter, and the starting model must not have one")
        return run_benchmarks(args)

    directories = sorted({d for pattern in args.results for d in glob.glob(pattern)
                          if (Path(d) / "benchmarks.json").exists()})
    if not directories:
        raise SystemExit("No result directories with benchmarks.json found")
    text = "# External benchmarks\n\n" + benchmark_table(load_results(directories), args.baseline) + "\n"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmarks.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {out / 'benchmarks.md'}")


if __name__ == "__main__":
    sys.exit(main())
