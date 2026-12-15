"""Training curves from GRPO rollout logs: correct, format, cut-off and wrong-but-rewarded replies per step.

Each training run saves every sampled reply under rollouts/step-N.json. This reads them for several runs,
writes the per-step rates to a CSV and draws them as a 2x2 figure, smoothed over a rolling window of steps.

    python -m evaluation.training_curves --runs "path/to/seed-42/hf-fallback-random-*-100" \
        --out results/training-curves

Needs matplotlib for the figure; the CSV is written without it.
"""

import argparse
import csv
import glob
import json
from pathlib import Path

REWARD_ORDER = ("binary", "partial", "format_bonus", "distance")
# Categorical slots 1-4 of the reference palette, in fixed order, one colour per reward.
COLORS = {"binary": "#257de0", "partial": "#f47230", "format_bonus": "#00b894", "distance": "#f2a600"}
PANELS = (
    ("correct", "Correct replies", "Solved the puzzle"),
    ("format", "Correct format", "One <answer> block at the end"),
    ("cut_off", "Cut off at 512 tokens", "Reply never finished"),
    ("wrong_rewarded", "Wrong but rewarded", "Reward > 0 without solving it"),
)


def step_rates(path):
    """Share of the step's replies (2 puzzles x 8 samples) that are correct, formatted, cut off, or wrong but rewarded."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    replies, groups = record["replies"], record["groups"]
    n = len(replies)
    return {
        "replies": n,
        "puzzles": sorted({r["puzzle_id"] for r in replies}),
        "correct": sum(r["correct"] for r in replies) / n,
        "format": sum(r["format"] for r in replies) / n,
        "cut_off": sum(r["termination"] == "length" for r in replies) / n,
        "wrong_rewarded": sum(r["reward"] > 0 and not r["correct"] for r in replies) / n,
        # GRPO learns nothing from a group whose 8 replies all get the same reward (zero advantage).
        "groups": len(groups),
        "no_signal_zero": sum(not g["has_signal"] and g["mean"] == 0 for g in groups),
        "no_signal_same": sum(not g["has_signal"] and g["mean"] != 0 for g in groups),
    }


def load_run(directory):
    directory = Path(directory)
    run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    steps = sorted((directory / "rollouts").glob("step-*.json"), key=lambda p: int(p.stem.split("-")[1]))
    return run["reward"], {int(p.stem.split("-")[1]): step_rates(p) for p in steps}


def rolling(values, window):
    """Trailing mean over the last `window` steps (fewer at the start)."""
    return [sum(values[max(0, i - window + 1):i + 1]) / len(values[max(0, i - window + 1):i + 1])
            for i in range(len(values))]


def write_csv(runs, path):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["reward", "step", "replies", "correct", "format", "cut_off", "wrong_rewarded",
                         "groups", "no_signal_all_zero", "no_signal_all_same_nonzero"])
        for reward, steps in runs.items():
            for step, rates in sorted(steps.items()):
                writer.writerow([reward, step, rates["replies"],
                                 *(round(rates[key], 4) for key in ("correct", "format", "cut_off", "wrong_rewarded")),
                                 rates["groups"], rates["no_signal_zero"], rates["no_signal_same"]])


def no_signal_shares(steps):
    """(all replies scored 0, all replies scored the same non-zero reward, total groups) over a whole run."""
    total = sum(s["groups"] for s in steps.values())
    return (sum(s["no_signal_zero"] for s in steps.values()) / total,
            sum(s["no_signal_same"] for s in steps.values()) / total, total)


def draw_signal(runs, path):
    """Stacked bars: share of GRPO groups that gave no learning signal, split by why."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, secondary, grid = "#191919", "#666666", "#e7e7e7"
    rewards = [r for r in REWARD_ORDER if r in runs][::-1]
    shares = {r: no_signal_shares(runs[r]) for r in rewards}
    figure, ax = plt.subplots(figsize=(9, 3.6))
    for row, reward in enumerate(rewards):
        zero, same, total = shares[reward]
        ax.barh(row, 100 * zero, height=0.55, color="#1b64be", edgecolor="#ffffff", linewidth=2)
        ax.barh(row, 100 * same, left=100 * zero, height=0.55, color="#84b9f3", edgecolor="#ffffff", linewidth=2)
        ax.text(100 * (zero + same) + 1.2, row, f"{100 * (zero + same):.1f}% of {total} groups",
                va="center", fontsize=9.5, color=ink)
    ax.set_yticks(range(len(rewards)), rewards, fontsize=10, color=ink)
    ax.set_xlim(0, 75)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.tick_params(axis="x", colors=secondary)
    ax.grid(axis="x", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    figure.text(0.01, 0.97, "binary gave GRPO no learning signal on half of its puzzles", ha="left", va="top",
                fontsize=12.5, fontweight="bold", color=ink)
    figure.text(0.01, 0.885, "Training groups (8 replies to one puzzle) where every reply got the same reward, "
                "so GRPO had nothing to compare. Seed 42.",
                ha="left", va="top", fontsize=9, color=secondary)
    from matplotlib.patches import Patch
    figure.legend(handles=[Patch(color="#1b64be", label="all 8 replies scored 0"),
                           Patch(color="#84b9f3", label="all 8 got the same reward > 0")],
                  loc="upper left", bbox_to_anchor=(0.003, 0.80), ncol=2, frameon=False, fontsize=9.5)
    figure.tight_layout(rect=(0, 0, 1, 0.70))
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)


def draw(runs, window, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, secondary, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": axis, "axes.labelcolor": secondary,
                         "xtick.color": secondary, "ytick.color": secondary, "text.color": ink})
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
    for ax, (key, title, subtitle) in zip(axes.flat, PANELS):
        ends = []
        for reward in [r for r in REWARD_ORDER if r in runs]:
            steps = sorted(runs[reward])
            smooth = [100 * v for v in rolling([runs[reward][s][key] for s in steps], window)]
            ax.plot(steps, smooth, color=COLORS[reward], linewidth=2, solid_capstyle="round", label=reward)
            ends.append([smooth[-1], reward, steps[-1]])
        # Direct labels at the line ends, nudged apart (in data units, 5.5% of the axis) so they never overlap.
        top = 100 if key != "wrong_rewarded" else 60
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.055 * top)
        for y, reward, x in ends:
            ax.annotate(reward, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=9, color=ink)
        ax.set_title(f"{title}\n", loc="left", fontsize=11, fontweight="bold", color=ink)
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=secondary)
        ax.set_ylim(0, top)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlim(1, 100)
        ax.margins(x=0)
    for ax in axes[1]:
        ax.set_xlabel("Training step (2 puzzles x 8 replies per step)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper left", ncol=4, frameon=False, fontsize=10,
                  bbox_to_anchor=(0.003, 0.935), handlelength=1.6, columnspacing=1.4)
    figure.text(0.01, 0.985, "format_bonus learned the format, not the arithmetic", ha="left", va="top", fontsize=12.5,
                fontweight="bold", color=ink)
    figure.text(0.01, 0.952, f"Its correct rate stays flat while wrong-but-rewarded replies climb to about 25%. "
                f"GRPO on Countdown, Qwen3-4B with QLoRA, seed 42; rolling mean over {window} steps.", ha="left", va="top", fontsize=9.5, color=secondary)
    figure.text(0.01, 0.005, "All runs see the same puzzles in the same order, so shared dips (e.g. steps 55-65) "
                "are hard puzzles, not training. Each step has only 16 replies; read trends, not single points.",
                fontsize=8.5, color=secondary)
    figure.tight_layout(rect=(0, 0.02, 0.97, 0.90), h_pad=2.5, w_pad=4)
    figure.savefig(path, dpi=200, facecolor="#ffffff")
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m evaluation.training_curves", description=__doc__.split("\n")[0])
    parser.add_argument("--runs", nargs="+", required=True, help="Run directories (with run.json and rollouts/) or globs")
    parser.add_argument("--window", type=int, default=10, help="Rolling window in steps (default 10)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    directories = sorted({d for pattern in args.runs for d in glob.glob(pattern) if (Path(d) / "run.json").exists()})
    if not directories:
        raise SystemExit("No run directories with run.json found")
    runs = dict(load_run(d) for d in directories)

    orders = {reward: [steps[s]["puzzles"] for s in sorted(steps)] for reward, steps in runs.items()}
    matched = len({json.dumps(order) for order in orders.values()}) == 1
    print("Same puzzles at every step in all runs:", matched)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(runs, out / "training_curves.csv")
    for reward, steps in runs.items():
        first = [steps[s] for s in sorted(steps)[:20]]
        last = [steps[s] for s in sorted(steps)[-20:]]
        summary = ", ".join(f"{key} {100 * sum(r[key] for r in first) / len(first):.0f}->"
                            f"{100 * sum(r[key] for r in last) / len(last):.0f}%"
                            for key in ("correct", "format", "cut_off", "wrong_rewarded"))
        zero, same, total = no_signal_shares(steps)
        print(f"{reward:13} steps 1-20 -> 81-100: {summary}; no-signal groups {100 * (zero + same):.1f}% "
              f"({100 * zero:.1f}% all zero, {100 * same:.1f}% all same non-zero) of {total}")
    draw(runs, args.window, out / "training_curves.png")
    draw_signal(runs, out / "no_signal_groups.png")
    print(f"Wrote {out / 'training_curves.csv'}, {out / 'training_curves.png'} and {out / 'no_signal_groups.png'}")


if __name__ == "__main__":
    main()
