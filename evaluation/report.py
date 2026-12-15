"""Render run summaries as Markdown tables and CSV."""

import csv

from puzzles.generate import LEVELS


def _pct(value):
    return "–" if value is None else f"{100 * value:.1f}"


def _ci(interval):
    low, high = interval
    return f"[{100 * low:.1f}, {100 * high:.1f}]"


def _signed_ci(interval):
    low, high = interval
    return f"[{100 * low:+.1f}, {100 * high:+.1f}]"


def _level_counts(summaries):
    counts = {}
    for s in summaries:
        for level, cell in s["by_difficulty"].items():
            counts.setdefault(level, cell["n"])
    return counts


def runs_table(summaries):
    """One row per run, all values in percent except error and length."""
    counts = _level_counts(summaries)
    levels = [level for level in LEVELS if level in counts]
    header = ["Run", "Condition", "Seed", "n", "Exact % [95% CI]", "Δ vs base, pp [95% CI]"]
    header += [f"{level.capitalize()} % (n={counts[level]})" for level in levels]
    header += ["Legal %", "Format %", "Mean absolute error (legal n)", "Wrong but credited %", "Mean chars"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for s in summaries:
        delta = s.get("delta_vs_base")
        own = s["reward"]
        error = "–" if s["mean_abs_error_legal"] is None else f"{s['mean_abs_error_legal']:.2f}"
        cells = [
            s["run_id"],
            s["condition"],
            "–" if s["seed"] is None else str(s["seed"]),
            str(s["n"]),
            f"{_pct(s['exact'])} {_ci(s['exact_ci'])}",
            "–" if delta is None else f"{100 * delta['mean']:+.1f} {_signed_ci(delta['ci'])}",
        ]
        cells += [_pct(s["by_difficulty"][level]["exact"]) for level in levels]
        cells += [
            _pct(s["legal"]),
            _pct(s["format"]),
            f"{error} ({s['legal_n']})",
            "–" if own is None else _pct(s["credited_wrong"][own]),
            f"{s['mean_reply_chars']:.0f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def conditions_table(rows):
    """Exact accuracy averaged over seeds."""
    levels = [level for level in LEVELS if any(level in row["by_difficulty"] for row in rows)]
    header = ["Condition", "Runs", "Exact % mean ± std"] + [f"{level.capitalize()} %" for level in levels]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        spread = "" if row["exact_std"] is None else f" ± {100 * row['exact_std']:.1f}"
        cells = [row["condition"], str(row["runs"]), f"{100 * row['exact_mean']:.1f}{spread}"]
        cells += [_pct(row["by_difficulty"].get(level)) for level in levels]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def deltas_table(deltas):
    lines = ["| Reward | Seed | Curriculum run | Random run | Δ exact, pp |", "|---|---|---|---|---|"]
    for d in deltas:
        lines.append(
            f"| {d['reward']} | {d['seed']} | {d['curriculum_run']} | {d['random_run']} | {d['delta_pp']:+.1f} |"
        )
    return "\n".join(lines)


def write_csv(path, summaries):
    levels = list(LEVELS)
    fields = [
        "run_id", "condition", "reward", "order", "seed", "split", "model", "model_revision", "checkpoint",
        "n", "exact", "exact_ci_low", "exact_ci_high", "delta_vs_base", "delta_ci_low", "delta_ci_high",
        *[f"exact_{level}" for level in levels], *[f"n_{level}" for level in levels],
        "legal", "format", "legal_n", "mean_abs_error_legal", "credited_wrong_own",
        "mean_reply_chars", "prompt_tokens", "completion_tokens",
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for s in summaries:
            delta = s.get("delta_vs_base")
            row = {field: s.get(field) for field in fields}
            row["exact_ci_low"], row["exact_ci_high"] = s["exact_ci"]
            if delta is not None:
                row["delta_vs_base"] = delta["mean"]
                row["delta_ci_low"], row["delta_ci_high"] = delta["ci"]
            for level in levels:
                cell = s["by_difficulty"].get(level)
                row[f"exact_{level}"] = cell and cell["exact"]
                row[f"n_{level}"] = cell and cell["n"]
            row["credited_wrong_own"] = s["reward"] and s["credited_wrong"][s["reward"]]
            writer.writerow(row)
