"""Load puzzle splits and saved replies, and check that every run is complete.

A replies file is JSONL with one line per (run, puzzle). Required fields:

    run_id     unique name of the run, e.g. "binary-random-s42"
    puzzle_id  joins the reply to its puzzle record
    reply      raw model output text, exactly as generated

Run-level fields, which must be identical on every line of a run:

    reward     "binary" | "partial" | "format_bonus" | "distance", or null for the base model
    order      "random" | "curriculum", or null for the base model
    seed       training seed (int), or null for the base model
    split      "pilot" | "heldout"
    model, model_revision, checkpoint, generation   (recorded, not interpreted)

Optional per-reply cost fields: prompt_tokens, completion_tokens.
"""

import hashlib
import json
from pathlib import Path

RUN_FIELDS = ("reward", "order", "seed", "split", "model", "model_revision", "checkpoint", "generation")
ORDERS = ("random", "curriculum")


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{number}: invalid JSON ({error.msg})") from None
    return rows


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_puzzles(path):
    """Return {puzzle_id: record} for one split file."""
    puzzles = {}
    for row in read_jsonl(path):
        if row["puzzle_id"] in puzzles:
            raise ValueError(f"{path}: repeated puzzle_id {row['puzzle_id']}")
        puzzles[row["puzzle_id"]] = row
    if not puzzles:
        raise ValueError(f"{path}: no puzzles")
    return puzzles


def load_runs(paths, puzzles):
    """Group replies by run and require exactly one reply per puzzle in the split."""
    runs = {}
    for path in paths:
        for number, row in enumerate(read_jsonl(path), 1):
            where = f"{path}:{number}"
            for field in ("run_id", "puzzle_id", "reply"):
                if field not in row:
                    raise ValueError(f"{where}: missing {field}")
            if "sample_index" in row:
                raise ValueError(f"{where}: this file has several sampled replies per puzzle; "
                                 "score it with `python -m evaluation groups`")
            if not isinstance(row["reply"], str):
                raise ValueError(f"{where}: reply must be text")
            meta = {field: row.get(field) for field in RUN_FIELDS}
            run = runs.setdefault(row["run_id"], {"run_id": row["run_id"], "meta": meta, "replies": {}})
            if run["meta"] != meta:
                raise ValueError(f"{where}: run {row['run_id']} has inconsistent run-level fields")
            if row["puzzle_id"] not in puzzles:
                raise ValueError(f"{where}: puzzle {row['puzzle_id']} is not in this split")
            if row["puzzle_id"] in run["replies"]:
                raise ValueError(f"{where}: second reply to {row['puzzle_id']} in run {row['run_id']}")
            run["replies"][row["puzzle_id"]] = row

    for run in runs.values():
        meta = run["meta"]
        missing = len(puzzles) - len(run["replies"])
        if missing:
            raise ValueError(f"run {run['run_id']} is missing replies to {missing} puzzles")
        splits = {puzzle["split"] for puzzle in puzzles.values()}
        if meta["split"] is not None and {meta["split"]} != splits:
            raise ValueError(f"run {run['run_id']} was generated on {meta['split']}, not {splits}")
        is_base = meta["reward"] is None
        if is_base != (meta["order"] is None) or (meta["order"] not in (None, *ORDERS)):
            raise ValueError(f"run {run['run_id']}: set reward and order together, or neither for the base model")
    return runs


def condition_of(meta):
    """Short label used to group seeds: "base" or "<reward>/<order>"."""
    return "base" if meta["reward"] is None else f"{meta['reward']}/{meta['order']}"
