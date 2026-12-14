"""Score groups of sampled replies (k per puzzle), the way GRPO sees them during training.

GRPO compares the replies within a group. When every reply to a puzzle gets the same reward, the
group gives no learning signal. For each reward rule this reports how often that happens, and how
often at least one of the k replies is exactly correct.
"""

from statistics import mean

from puzzles.generate import LEVELS
from puzzles.rewards import REWARD_RULES, check_answer, reward_scores

from .data import RUN_FIELDS, read_jsonl


def load_sample_runs(paths, puzzles):
    """Group sampled replies by run and puzzle; every puzzle needs the same k, indexed 0..k-1."""
    runs = {}
    for path in paths:
        for number, row in enumerate(read_jsonl(path), 1):
            where = f"{path}:{number}"
            for field in ("run_id", "puzzle_id", "sample_index", "reply"):
                if field not in row:
                    raise ValueError(f"{where}: missing {field}")
            if row["puzzle_id"] not in puzzles:
                raise ValueError(f"{where}: puzzle {row['puzzle_id']} is not in this split")
            meta = {field: row.get(field) for field in RUN_FIELDS}
            run = runs.setdefault(row["run_id"], {"run_id": row["run_id"], "meta": meta, "samples": {}})
            if run["meta"] != meta:
                raise ValueError(f"{where}: run {row['run_id']} has inconsistent run-level fields")
            group = run["samples"].setdefault(row["puzzle_id"], {})
            if row["sample_index"] in group:
                raise ValueError(f"{where}: repeated sample {row['sample_index']} for {row['puzzle_id']}")
            group[row["sample_index"]] = row

    for run in runs.values():
        if set(run["samples"]) != set(puzzles):
            raise ValueError(f"run {run['run_id']} is missing {len(set(puzzles) - set(run['samples']))} puzzles")
        sizes = {len(group) for group in run["samples"].values()}
        if len(sizes) != 1:
            raise ValueError(f"run {run['run_id']} has different numbers of samples per puzzle: {sorted(sizes)}")
        k = sizes.pop()
        if any(set(group) != set(range(k)) for group in run["samples"].values()):
            raise ValueError(f"run {run['run_id']}: sample_index must run from 0 to {k - 1} for every puzzle")
        run["k"] = k
    return runs


def score_groups(run, puzzles):
    """One record per puzzle with the checks and all four rewards for each of its k replies."""
    records = []
    for puzzle_id in sorted(puzzles):
        puzzle = puzzles[puzzle_id]
        group = run["samples"][puzzle_id]
        checks = [check_answer(puzzle, group[i]["reply"]) for i in range(run["k"])]
        records.append({
            "run_id": run["run_id"],
            "puzzle_id": puzzle_id,
            "difficulty": puzzle["difficulty"],
            "checks": checks,
            "scores": [reward_scores(c) for c in checks],
            "completion_tokens": [group[i].get("completion_tokens") for i in range(run["k"])],
        })
    return records


def _group_metrics(records):
    flat = [c for r in records for c in r["checks"]]
    return {
        "puzzles": len(records),
        "sample_exact": mean(float(c["correct"]) for c in flat),
        "any_correct": mean(float(any(c["correct"] for c in r["checks"])) for r in records),
        "legal": mean(float(c["legal"]) for c in flat),
        "format": mean(float(c["format"]) for c in flat),
        # Share of puzzles whose k replies all earn the same reward: no GRPO signal from that group.
        "no_signal": {
            rule: mean(float(len({s[rule] for s in r["scores"]}) == 1) for r in records) for rule in REWARD_RULES
        },
    }


def summarize_groups(run, records):
    tokens = [t for r in records for t in r["completion_tokens"]]
    summary = {
        "run_id": run["run_id"], **run["meta"], "k": run["k"], **_group_metrics(records),
        "mean_completion_tokens": mean(tokens) if all(isinstance(t, int) for t in tokens) else None,
        "by_difficulty": {},
    }
    for level in LEVELS:
        subset = [r for r in records if r["difficulty"] == level]
        if subset:
            summary["by_difficulty"][level] = _group_metrics(subset)
    return summary


def groups_table(summaries):
    """One block of rows per run: overall, then each difficulty."""
    header = ["Run", "Puzzles", "k", "Replies correct %", "≥1 of k correct %", "Legal %", "Format %"]
    header += [f"No signal: {rule} %" for rule in REWARD_RULES]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for s in summaries:
        parts = [("all", s)] + list(s["by_difficulty"].items())
        for label, m in parts:
            name = s["run_id"] if label == "all" else f"  {label}"
            cells = [name, str(m["puzzles"]), str(s["k"]), f"{100 * m['sample_exact']:.1f}",
                     f"{100 * m['any_correct']:.1f}", f"{100 * m['legal']:.1f}", f"{100 * m['format']:.1f}"]
            cells += [f"{100 * m['no_signal'][rule]:.1f}" for rule in REWARD_RULES]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
