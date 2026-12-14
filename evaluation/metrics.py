"""Per-reply scoring, per-run summaries, bootstrap intervals and seed aggregation."""

import random
from statistics import mean, stdev

from puzzles.experiments import select_pilot_reward
from puzzles.generate import LEVELS
from puzzles.rewards import REWARD_RULES, check_answer, reward_scores

from .data import condition_of

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0


def score_run(run, puzzles):
    """Check every reply with the shared checker. Rows are sorted by puzzle_id."""
    rows = []
    for puzzle_id in sorted(puzzles):
        puzzle = puzzles[puzzle_id]
        record = run["replies"][puzzle_id]
        checks = check_answer(puzzle, record["reply"])
        rows.append({
            "run_id": run["run_id"],
            "puzzle_id": puzzle_id,
            "difficulty": puzzle["difficulty"],
            **checks,
            "scores": reward_scores(checks),
            "reply_chars": len(record["reply"]),
            "prompt_tokens": record.get("prompt_tokens"),
            "completion_tokens": record.get("completion_tokens"),
            "reply": record["reply"],
        })
    return rows


def bootstrap_ci(values, *, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """95% percentile interval for the mean, resampling items with replacement."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def paired_difference(rows, baseline_rows, **kwargs):
    """Accuracy difference and its 95% interval, resampling the same puzzle IDs for both runs."""
    base = {row["puzzle_id"]: row["correct"] for row in baseline_rows}
    if set(base) != {row["puzzle_id"] for row in rows}:
        raise ValueError("Paired comparison needs both runs on the same puzzles")
    differences = [float(row["correct"]) - float(base[row["puzzle_id"]]) for row in rows]
    return mean(differences), bootstrap_ci(differences, **kwargs)


def summarize(run, rows):
    """Headline metrics for one run. Rates are fractions from 0 to 1."""
    meta = run["meta"]
    correct = [float(row["correct"]) for row in rows]
    legal_errors = [row["absolute_error"] for row in rows if row["legal"]]
    wrong = [row for row in rows if not row["correct"]]
    summary = {
        "run_id": run["run_id"],
        "condition": condition_of(meta),
        **meta,
        "n": len(rows),
        "exact": mean(correct),
        "exact_ci": bootstrap_ci(correct),
        "by_difficulty": {},
        "legal": mean(float(row["legal"]) for row in rows),
        "format": mean(float(row["format"]) for row in rows),
        "legal_n": len(legal_errors),
        "mean_abs_error_legal": mean(legal_errors) if legal_errors else None,
        # Share of all replies that are wrong yet earn reward under each rule.
        "credited_wrong": {
            rule: sum(row["scores"][rule] > 0 for row in wrong) / len(rows) for rule in REWARD_RULES
        },
        "mean_reply_chars": mean(row["reply_chars"] for row in rows),
    }
    for level in LEVELS:
        subset = [float(row["correct"]) for row in rows if row["difficulty"] == level]
        if subset:
            summary["by_difficulty"][level] = {"n": len(subset), "exact": mean(subset)}
    for field in ("prompt_tokens", "completion_tokens"):
        values = [row[field] for row in rows]
        summary[field] = sum(values) if all(isinstance(v, int) for v in values) else None
    return summary


def aggregate_conditions(summaries):
    """Mean and standard deviation of exact accuracy over seeds, per condition."""
    groups = {}
    for summary in summaries:
        groups.setdefault(summary["condition"], []).append(summary)
    table = []
    for condition, group in groups.items():
        rates = [s["exact"] for s in group]
        row = {
            "condition": condition,
            "seeds": sorted(s["seed"] for s in group if s["seed"] is not None),
            "runs": len(group),
            "exact_mean": mean(rates),
            "exact_std": stdev(rates) if len(rates) > 1 else None,
            "by_difficulty": {},
        }
        for level in LEVELS:
            values = [s["by_difficulty"][level]["exact"] for s in group if level in s["by_difficulty"]]
            if values:
                row["by_difficulty"][level] = mean(values)
        table.append(row)
    return table


def curriculum_deltas(summaries):
    """E5 minus the random run with the same reward and seed, in percentage points."""
    random_runs = {
        (s["reward"], s["seed"]): s for s in summaries if s["order"] == "random"
    }
    deltas = []
    for s in summaries:
        if s["order"] != "curriculum":
            continue
        match = random_runs.get((s["reward"], s["seed"]))
        if match is None:
            raise ValueError(f"No random {s['reward']} run with seed {s['seed']} to compare {s['run_id']} against")
        deltas.append({
            "reward": s["reward"],
            "seed": s["seed"],
            "curriculum_run": s["run_id"],
            "random_run": match["run_id"],
            "delta_pp": 100 * (s["exact"] - match["exact"]),
        })
    return deltas


def pilot_rates(summaries):
    """Build select_pilot_reward's input from random-order runs on the pilot split."""
    rates = {}
    for s in summaries:
        if s["order"] != "random":
            continue
        if s["split"] not in (None, "pilot"):
            raise ValueError(f"E5 must be chosen on pilot replies, but {s['run_id']} is {s['split']}")
        seeds = rates.setdefault(s["reward"], {})
        if s["seed"] in seeds:
            raise ValueError(f"Two pilot runs for {s['reward']} with seed {s['seed']}")
        seeds[s["seed"]] = s["exact"]
    return rates


def choose_e5_reward(summaries):
    rates = pilot_rates(summaries)
    return select_pilot_reward(rates), rates
