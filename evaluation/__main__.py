"""Command line for scoring saved replies.

    python -m evaluation score --split heldout --replies runs/*/heldout_replies.jsonl --out results/heldout
    python -m evaluation select-e5 --replies runs/*/pilot_replies.jsonl --out results/pilot
    python -m evaluation groups --split pilot --samples runs/base/pilot_samples.jsonl --out results/base-pilot-groups

Both commands read only saved replies, so rerunning them never calls a model.
"""

import argparse
import datetime
import glob
import json
import subprocess
import sys
from pathlib import Path

from .data import file_sha256, load_puzzles, load_runs
from .groups import groups_table, load_sample_runs, score_groups, summarize_groups
from .metrics import aggregate_conditions, choose_e5_reward, curriculum_deltas, paired_difference, score_run, summarize
from .report import conditions_table, deltas_table, runs_table, write_csv

DEFAULT_DATA = Path("data/puzzles/mixed")


def _git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _expand(patterns):
    paths = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise SystemExit(f"No replies file matches {pattern}")
        paths.extend(matches)
    return paths


def _score(split, puzzles_path, reply_patterns, out, baseline_id):
    puzzles_path = Path(puzzles_path or DEFAULT_DATA / f"{split}.jsonl")
    puzzles = load_puzzles(puzzles_path)
    reply_paths = _expand(reply_patterns)
    runs = load_runs(reply_paths, puzzles)

    scored = {run_id: score_run(run, puzzles) for run_id, run in sorted(runs.items())}
    summaries = [summarize(runs[run_id], rows) for run_id, rows in scored.items()]

    if baseline_id is None:
        bases = [s["run_id"] for s in summaries if s["condition"] == "base"]
        baseline_id = bases[0] if len(bases) == 1 else None
    elif baseline_id not in scored:
        raise SystemExit(f"Baseline run {baseline_id} is not among the replies")
    for s in summaries:
        if baseline_id and s["run_id"] != baseline_id:
            diff, ci = paired_difference(scored[s["run_id"]], scored[baseline_id])
            s["delta_vs_base"] = {"baseline": baseline_id, "mean": diff, "ci": ci}

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "scored.jsonl").open("w", encoding="utf-8") as handle:
        for rows in scored.values():
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_csv(out / "runs.csv", summaries)

    provenance = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "puzzles_file": str(puzzles_path),
        "puzzles_sha256": file_sha256(puzzles_path),
        "replies_files": {path: file_sha256(path) for path in reply_paths},
        "baseline": baseline_id,
    }
    return summaries, provenance, out


def _write_report(out, title, sections, payload):
    (out / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    text = f"# {title}\n\n" + "\n\n".join(f"## {name}\n\n{body}" for name, body in sections) + "\n"
    (out / "tables.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {out / 'tables.md'}, {out / 'runs.csv'}, {out / 'summary.json'} and {out / 'scored.jsonl'}")


def _groups(split, puzzles_path, patterns, out):
    """Score sampled replies (several per puzzle) for the pilot signal check."""
    puzzles_path = Path(puzzles_path or DEFAULT_DATA / f"{split}.jsonl")
    puzzles = load_puzzles(puzzles_path)
    paths = _expand(patterns)
    runs = load_sample_runs(paths, puzzles)
    records = {run_id: score_groups(run, puzzles) for run_id, run in sorted(runs.items())}
    summaries = [summarize_groups(runs[run_id], rows) for run_id, rows in records.items()]

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "scored_groups.jsonl").open("w", encoding="utf-8") as handle:
        for rows in records.values():
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    provenance = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "puzzles_file": str(puzzles_path),
        "puzzles_sha256": file_sha256(puzzles_path),
        "samples_files": {path: file_sha256(path) for path in paths},
    }
    payload = {"provenance": provenance, "runs": summaries}
    (out / "groups.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    text = (f"# Sampled groups on the {split} split\n\n"
            "*No signal* = share of puzzles where all k replies earn the same reward, "
            "so GRPO learns nothing from that group.\n\n" + groups_table(summaries) + "\n")
    (out / "groups.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {out / 'groups.md'}, {out / 'groups.json'} and {out / 'scored_groups.jsonl'}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m evaluation", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    score = commands.add_parser("score", help="Score runs on one split and build result tables")
    score.add_argument("--split", choices=("pilot", "heldout"), default="heldout")
    select = commands.add_parser("select-e5", help="Choose the E5 reward from random-order pilot runs")
    for command in (score, select):
        command.add_argument("--replies", nargs="+", required=True, help="Replies JSONL files or glob patterns")
        command.add_argument("--puzzles", help="Override the split file (default data/puzzles/mixed/<split>.jsonl)")
        command.add_argument("--out", required=True, help="Output directory")
        command.add_argument("--baseline", help="Run ID of the starting model (default: the only reward-free run)")
    groups = commands.add_parser("groups", help="Score several sampled replies per puzzle (GRPO signal check)")
    groups.add_argument("--split", choices=("pilot", "heldout"), default="pilot")
    groups.add_argument("--samples", nargs="+", required=True, help="Sampled replies JSONL files or glob patterns")
    groups.add_argument("--puzzles", help="Override the split file (default data/puzzles/mixed/<split>.jsonl)")
    groups.add_argument("--out", required=True, help="Output directory")
    args = parser.parse_args(argv)

    if args.command == "groups":
        try:
            return _groups(args.split, args.puzzles, args.samples, args.out)
        except ValueError as error:
            raise SystemExit(f"error: {error}")

    split = "pilot" if args.command == "select-e5" else args.split
    try:
        summaries, provenance, out = _score(split, args.puzzles, args.replies, args.out, args.baseline)
        if args.command == "score":
            conditions = aggregate_conditions(summaries)
            deltas = curriculum_deltas(summaries)
            sections = [("Runs", runs_table(summaries)), ("Conditions over seeds", conditions_table(conditions))]
            if deltas:
                sections.append(("Curriculum (E5) vs matching random run", deltas_table(deltas)))
            payload = {"provenance": provenance, "runs": summaries, "conditions": conditions, "curriculum": deltas}
            label = ", ".join(sorted({s["split"] or "unrecorded" for s in summaries}))
            _write_report(out, f"Results on the {label} split", sections, payload)
        else:
            trained = [s for s in summaries if s["condition"] != "base"]
            winner, rates = choose_e5_reward(trained)
            choice = {"winner": winner, "pilot_rates": rates, "provenance": provenance}
            (out / "e5_choice.json").write_text(json.dumps(choice, indent=2), encoding="utf-8")
            sections = [("Runs", runs_table(summaries)), ("E5 reward", f"Chosen reward: **{winner}**")]
            _write_report(out, "Pilot results and E5 choice", sections, {"provenance": provenance, "runs": summaries, "e5": choice})
    except ValueError as error:
        raise SystemExit(f"error: {error}")


if __name__ == "__main__":
    main()
