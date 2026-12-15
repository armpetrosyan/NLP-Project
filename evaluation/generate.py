"""Generate one reply per puzzle and save it in the replies format that `python -m evaluation` scores.

Starting model on the held-out split (Colab or Kaggle GPU):

    python -m evaluation.generate --split heldout --run-id base-4b-nf4 --backend hf --load-in-4bit --batch-size 8 \
        --model Qwen/Qwen3-4B --no-thinking --out runs/base-4b-nf4/heldout_replies.jsonl

A trained LoRA checkpoint (record the run's reward, order and seed):

    python -m evaluation.generate --split heldout --run-id binary-random-s42-nf4 --backend hf --load-in-4bit --batch-size 8 \
        --model Qwen/Qwen3-4B --no-thinking --adapter runs/hf-fallback-random-binary-100/checkpoint-100 \
        --reward binary --order random --seed 42 --out runs/binary-random-s42-nf4/heldout_replies.jsonl

Pilot signal check: 8 sampled replies per puzzle at the training temperature, like one GRPO group,
scored with `python -m evaluation groups` (the default --samples 1 is greedy, one reply per puzzle):

    python -m evaluation.generate --split pilot --run-id base-k8 \
        --model Qwen/Qwen3-4B --no-thinking --samples 8 --temperature 1.0 \
        --out runs/base/pilot_samples.jsonl

Every model call is cached on disk under --cache-dir, keyed by a hash of the model, its revision, the
adapter's files, the backend, the generation settings and the chat messages. A rerun, or a resumed
run after a disconnected session, only generates replies that are not cached yet. Decoding is greedy
so one reply per puzzle is reproducible, and all runs must use the same settings and backend.

Needs a GPU and `vllm` (default backend) or `transformers` with `peft` (--backend hf).
`huggingface_hub` resolves the model revision to a commit hash when --revision is not given.
"""

import argparse
import datetime
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

from .data import load_puzzles

DEFAULT_DATA = Path("data/puzzles/mixed")
DEFAULT_CACHE = Path("cache/generations")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")


def messages_for(puzzle):
    """The chat sent to the model. Training must build prompts the same way."""
    return [{"role": "user", "content": puzzle["prompt"]}]


def adapter_digest(path):
    """Hash the adapter's weights and config so a retrained adapter at the same path is not confused."""
    if path is None:
        return None
    digest = hashlib.sha256()
    found = False
    for name in ADAPTER_FILES:
        file = Path(path) / name
        if file.exists():
            found = True
            digest.update(name.encode())
            digest.update(file.read_bytes())
    if not found:
        raise ValueError(f"No adapter files ({', '.join(ADAPTER_FILES)}) in {path}")
    return digest.hexdigest()


def cache_key(identity, messages):
    blob = json.dumps({"identity": identity, "messages": messages}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class DiskCache:
    """One JSON file per request, written atomically so an interrupted session leaves no broken entries."""

    def __init__(self, root):
        self.root = Path(root)

    def _path(self, key):
        return self.root / key[:2] / f"{key}.json"

    def get(self, key):
        path = self._path(key)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def put(self, key, value):
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)


def generate_replies(puzzles, backend, identity, cache, *, batch_size=64, log=print):
    """Return {puzzle_id: cached result}, generating only missing replies, in batches, saving after each."""
    ordered = [puzzles[puzzle_id] for puzzle_id in sorted(puzzles)]
    keys = {p["puzzle_id"]: cache_key(identity, messages_for(p)) for p in ordered}
    results = {p["puzzle_id"]: cache.get(keys[p["puzzle_id"]]) for p in ordered}
    missing = [p for p in ordered if results[p["puzzle_id"]] is None]
    stats = {"cache_hits": len(ordered) - len(missing), "model_calls": 0, "generation_seconds": 0.0}
    log(f"{stats['cache_hits']} cached, {len(missing)} to generate")

    for start in range(0, len(missing), batch_size):
        batch = missing[start:start + batch_size]
        began = time.perf_counter()
        outputs = backend([messages_for(p) for p in batch])
        stats["generation_seconds"] += time.perf_counter() - began
        if len(outputs) != len(batch):
            raise RuntimeError("Backend returned a different number of replies than prompts")
        for puzzle, output in zip(batch, outputs):
            result = {**output, "created_utc": _now()}
            cache.put(keys[puzzle["puzzle_id"]], result)
            results[puzzle["puzzle_id"]] = result
        stats["model_calls"] += len(batch)
        log(f"generated {min(start + batch_size, len(missing))}/{len(missing)}")
    return results, stats


def replies_rows(puzzles, results, run):
    """Rows in the format documented in evaluation/data.py."""
    rows = []
    for puzzle_id in sorted(puzzles):
        result = results[puzzle_id]
        rows.append({
            **run,
            "puzzle_id": puzzle_id,
            "reply": result["text"],
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
        })
    return rows


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


# --- GPU backends. Imported lazily so the rest of the module works without ML packages. ---
#
# A backend takes a list of chats and returns, for each chat, {"prompt_tokens": int, "samples": [...]},
# where each sample is {"text", "completion_tokens", "finish_reason"}. Greedy decoding returns one sample.

def resolve_revision(model, revision):
    if revision:
        return revision
    from huggingface_hub import HfApi

    return HfApi().model_info(model).sha


def vllm_backend(model, revision, adapter, settings):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    # A T4 has no bf16, so use fp16.
    llm = LLM(
        model=model, revision=revision, dtype="float16", seed=settings["seed"],
        max_model_len=settings["max_model_len"], gpu_memory_utilization=settings["gpu_memory_utilization"],
        enable_lora=adapter is not None, max_lora_rank=settings["max_lora_rank"],
    )
    if settings["decoding"] == "greedy":
        params = SamplingParams(temperature=0.0, max_tokens=settings["max_new_tokens"], seed=settings["seed"])
    else:
        params = SamplingParams(
            n=settings["samples"], temperature=settings["temperature"], top_p=settings["top_p"],
            max_tokens=settings["max_new_tokens"], seed=settings["seed"],
        )
    lora = LoRARequest("adapter", 1, str(adapter)) if adapter else None

    def run(conversations):
        outputs = llm.chat(conversations, params, lora_request=lora, use_tqdm=False,
                           chat_template_kwargs=settings.get("chat_template_kwargs"))
        return [{
            "prompt_tokens": len(out.prompt_token_ids),
            "samples": [{
                "text": sample.text,
                "completion_tokens": len(sample.token_ids),
                "finish_reason": sample.finish_reason,
            } for sample in out.outputs],
        } for out in outputs]

    return run


def load_hf_model(model, revision, adapter, quantization=None):
    """Load tokenizer and model (+ LoRA adapter) with transformers, in fp16 or the 4-bit nf4 setup of QLoRA."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, padding_side="left")
    if quantization == "nf4":
        # The same 4-bit base that QLoRA training uses, so an adapter is tested on the model it was trained on.
        from transformers import BitsAndBytesConfig

        if device != "cuda":
            raise RuntimeError("4-bit loading needs a CUDA GPU")
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        network = AutoModelForCausalLM.from_pretrained(
            model, revision=revision, quantization_config=quant, torch_dtype=torch.float16, device_map={"": 0},
        )
    else:
        network = AutoModelForCausalLM.from_pretrained(
            model, revision=revision, torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        ).to(device)
    if adapter:
        from peft import PeftModel

        network = PeftModel.from_pretrained(network, str(adapter))
    network.eval()
    return tokenizer, network, device


def hf_backend(model, revision, adapter, settings):
    import torch

    torch.manual_seed(settings["seed"])
    tokenizer, network, device = load_hf_model(model, revision, adapter, settings.get("quantization"))
    greedy = settings["decoding"] == "greedy"
    per_prompt = 1 if greedy else settings["samples"]
    sampling = {"do_sample": False} if greedy else {
        "do_sample": True, "temperature": settings["temperature"], "top_p": settings["top_p"],
        "num_return_sequences": per_prompt,
    }

    def run(conversations):
        chat_options = settings.get("chat_template_kwargs", {})
        texts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True, **chat_options)
                 for c in conversations]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            output = network.generate(
                **inputs, **sampling, max_new_tokens=settings["max_new_tokens"],
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        results = []
        for index, mask in enumerate(inputs["attention_mask"]):
            samples = []
            for row in new_tokens[index * per_prompt:(index + 1) * per_prompt]:
                ended = (row == tokenizer.eos_token_id) | (row == tokenizer.pad_token_id)
                length = int(ended.nonzero()[0]) if ended.any() else len(row)
                samples.append({
                    "text": tokenizer.decode(row[:length], skip_special_tokens=True),
                    "completion_tokens": length,
                    "finish_reason": "stop" if length < len(row) else "length",
                })
            results.append({"prompt_tokens": int(mask.sum()), "samples": samples})
        return results

    return run


BACKENDS = {"vllm": vllm_backend, "hf": hf_backend}


def flatten_greedy(output):
    """Greedy cache entries keep the original one-reply layout, so earlier caches stay valid."""
    (sample,) = output["samples"]
    return {"prompt_tokens": output["prompt_tokens"], **sample}


def sample_rows(puzzles, results, run):
    """One row per sampled reply, with sample_index 0..k-1. Scored by `python -m evaluation groups`."""
    rows = []
    for puzzle_id in sorted(puzzles):
        result = results[puzzle_id]
        for index, sample in enumerate(result["samples"]):
            rows.append({
                **run,
                "puzzle_id": puzzle_id,
                "sample_index": index,
                "reply": sample["text"],
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": sample["completion_tokens"],
                "finish_reason": sample["finish_reason"],
            })
    return rows


def _environment():
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    for package in ("torch", "transformers", "peft", "vllm", "bitsandbytes"):
        try:
            info[package] = __import__(package).__version__
        except ImportError:
            pass
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m evaluation.generate", description=__doc__.split("\n")[0])
    parser.add_argument("--split", choices=("pilot", "heldout"), required=True)
    parser.add_argument("--puzzles", help="Override the split file (default data/puzzles/mixed/<split>.jsonl)")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", help="Model commit hash (default: resolve the current one and record it)")
    parser.add_argument("--adapter", help="LoRA adapter directory; omit for the starting model")
    parser.add_argument("--reward", choices=("binary", "partial", "format_bonus", "distance"))
    parser.add_argument("--order", choices=("random", "curriculum"))
    parser.add_argument("--seed", type=int, help="Training seed of the run; omit for the starting model")
    parser.add_argument("--backend", choices=tuple(BACKENDS), default="vllm")
    parser.add_argument("--samples", type=int, default=1,
                        help="Replies per puzzle. 1 (default) is greedy; more samples at --temperature, "
                             "like a GRPO group, for the pilot signal check")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature when --samples > 1")
    parser.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling when --samples > 1")
    parser.add_argument("--no-thinking", action="store_true", help="Turn off thinking in the chat template (Qwen3)")
    parser.add_argument("--load-in-4bit", action="store_true",
                        help="Load the model in 4-bit nf4 like QLoRA training (needs --backend hf and bitsandbytes)")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-lora-rank", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, help="Only the first N puzzles by ID, for debugging")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    parser.add_argument("--out", required=True, help="Replies JSONL to write; run metadata goes next to it")
    args = parser.parse_args(argv)

    if (args.reward is None) != (args.order is None) or (args.reward is None) != (args.seed is None):
        parser.error("give --reward, --order and --seed together for a trained run, or none for the starting model")
    if (args.adapter is None) != (args.reward is None):
        parser.error("a trained run needs --adapter, and the starting model must not have one")
    if args.samples < 1:
        parser.error("--samples must be at least 1")
    if args.load_in_4bit and args.backend != "hf":
        parser.error("--load-in-4bit needs --backend hf")
    sampled = args.samples > 1

    puzzles_path = Path(args.puzzles or DEFAULT_DATA / f"{args.split}.jsonl")
    puzzles = load_puzzles(puzzles_path)
    if args.limit:
        puzzles = {pid: puzzles[pid] for pid in sorted(puzzles)[:args.limit]}

    revision = resolve_revision(args.model, args.revision)
    settings = {
        "backend": args.backend, "decoding": "sample" if sampled else "greedy", "max_new_tokens": args.max_new_tokens,
        "max_model_len": args.max_model_len, "seed": 0, "dtype": "float16",
    }
    if args.no_thinking:
        # Only present when used, so cache keys of earlier runs do not change.
        settings["chat_template_kwargs"] = {"enable_thinking": False}
    if args.load_in_4bit:
        # Also only present when used: 4-bit replies get their own cache entries.
        settings["quantization"] = "nf4"
    if sampled:
        settings |= {"samples": args.samples, "temperature": args.temperature, "top_p": args.top_p}
    identity = {"model": args.model, "revision": revision, "adapter_sha256": adapter_digest(args.adapter), **settings}
    run = {
        "run_id": args.run_id, "reward": args.reward, "order": args.order, "seed": args.seed,
        "split": args.split, "model": args.model, "model_revision": revision,
        "checkpoint": args.adapter, "generation": settings,
    }

    began = time.perf_counter()
    backend = None

    def lazy_backend(conversations):
        nonlocal backend
        if backend is None:
            print(f"Loading {args.model}@{revision[:12]} with {args.backend}")
            backend = BACKENDS[args.backend](args.model, revision, args.adapter, {
                **settings, "gpu_memory_utilization": args.gpu_memory_utilization, "max_lora_rank": args.max_lora_rank,
            })
        outputs = backend(conversations)
        return outputs if sampled else [flatten_greedy(output) for output in outputs]

    results, stats = generate_replies(puzzles, lazy_backend, identity, DiskCache(args.cache_dir),
                                      batch_size=args.batch_size)
    rows = (sample_rows if sampled else replies_rows)(puzzles, results, run)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    truncated = sum(row.get("finish_reason") == "length" for row in rows) if sampled else \
        sum(results[pid].get("finish_reason") == "length" for pid in puzzles)
    meta = {
        **run, "adapter_sha256": identity["adapter_sha256"], "puzzles_file": str(puzzles_path),
        "puzzles": len(puzzles), "replies": len(rows), "created_utc": _now(),
        "wall_clock_seconds": round(time.perf_counter() - began, 1), **stats,
        "prompt_tokens": sum(results[pid]["prompt_tokens"] for pid in puzzles),
        "completion_tokens": sum(r["completion_tokens"] for r in rows),
        "truncated_replies": truncated, "environment": _environment(),
    }
    out.with_name(out.stem + ".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} replies to {out} ({stats['model_calls']} prompts generated, "
          f"{stats['cache_hits']} cached, {truncated} replies hit the token limit)")


if __name__ == "__main__":
    main()
