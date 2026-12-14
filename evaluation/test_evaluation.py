"""Check the evaluation pipeline against hand-computed results on the sample replies.

Run from the project root:  python -m unittest evaluation.test_evaluation -v
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from evaluation.__main__ import main
from evaluation.data import load_puzzles, load_runs
from evaluation.metrics import (
    aggregate_conditions, bootstrap_ci, choose_e5_reward, curriculum_deltas, paired_difference, score_run, summarize,
)

SAMPLES = Path(__file__).parent / "samples"
PUZZLES = SAMPLES / "puzzles.jsonl"
REPLIES = SAMPLES / "replies.jsonl"


def _load():
    puzzles = load_puzzles(PUZZLES)
    runs = load_runs([REPLIES], puzzles)
    scored = {run_id: score_run(run, puzzles) for run_id, run in runs.items()}
    summaries = {run_id: summarize(runs[run_id], rows) for run_id, rows in scored.items()}
    return puzzles, runs, scored, summaries


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class SummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.puzzles, cls.runs, cls.scored, cls.summaries = _load()

    def test_base_model_metrics(self):
        s = self.summaries["base"]
        self.assertEqual(s["condition"], "base")
        self.assertEqual(s["n"], 6)
        self.assertAlmostEqual(s["exact"], 2 / 6)
        self.assertEqual(s["by_difficulty"], {
            "easy": {"n": 2, "exact": 0.5}, "medium": {"n": 2, "exact": 0.5}, "hard": {"n": 2, "exact": 0.0},
        })
        self.assertAlmostEqual(s["legal"], 4 / 6)
        self.assertAlmostEqual(s["format"], 4 / 6)
        self.assertEqual(s["legal_n"], 4)
        self.assertAlmostEqual(s["mean_abs_error_legal"], 0.5)
        self.assertEqual((s["prompt_tokens"], s["completion_tokens"]), (372, 72))

    def test_tokens_are_none_when_not_recorded(self):
        self.assertIsNone(self.summaries["binary-random-s7"]["completion_tokens"])

    def test_wrong_but_credited_depends_on_reward(self):
        credited = self.summaries["partial-random-s7"]["credited_wrong"]
        self.assertAlmostEqual(credited["partial"], 1 / 6)
        self.assertAlmostEqual(credited["distance"], 1 / 6)
        self.assertEqual(credited["binary"], 0)
        self.assertEqual(credited["format_bonus"], 0)
        # A formatted but illegal answer earns format_bonus credit only.
        self.assertAlmostEqual(self.summaries["binary-random-s7"]["credited_wrong"]["format_bonus"], 1 / 6)

    def test_paired_difference_against_base(self):
        diff, (low, high) = paired_difference(self.scored["binary-random-s7"], self.scored["base"])
        self.assertAlmostEqual(diff, 0.5)
        self.assertLessEqual(low, diff)
        self.assertGreaterEqual(high, diff)

    def test_curriculum_delta_matches_reward_and_seed(self):
        deltas = curriculum_deltas(list(self.summaries.values()))
        self.assertEqual(len(deltas), 1)
        self.assertEqual(deltas[0]["random_run"], "binary-random-s7")
        self.assertAlmostEqual(deltas[0]["delta_pp"], 100 * (4 / 6 - 5 / 6))

    def test_conditions_group_seeds(self):
        rows = {row["condition"]: row for row in aggregate_conditions(list(self.summaries.values()))}
        self.assertEqual(set(rows), {"base", "binary/random", "binary/curriculum", "partial/random"})
        self.assertIsNone(rows["base"]["exact_std"])


class BootstrapTests(unittest.TestCase):
    def test_constant_values_give_a_point_interval(self):
        self.assertEqual(bootstrap_ci([1.0] * 20), (1.0, 1.0))

    def test_interval_is_reproducible_and_brackets_the_mean(self):
        values = [1.0] * 30 + [0.0] * 70
        low, high = bootstrap_ci(values)
        self.assertEqual((low, high), bootstrap_ci(values))
        self.assertLess(low, 0.3)
        self.assertGreater(high, 0.3)


class E5SelectionTests(unittest.TestCase):
    def _summary(self, reward, seed, exact):
        return {"run_id": f"{reward}-{seed}", "reward": reward, "order": "random", "seed": seed,
                "split": "pilot", "exact": exact}

    def test_highest_mean_pilot_accuracy_wins(self):
        rates = {"binary": (0.21, 0.23), "partial": (0.27, 0.28), "format_bonus": (0.2, 0.19), "distance": (0.25, 0.2)}
        summaries = [self._summary(rule, seed, value)
                     for rule, values in rates.items() for seed, value in zip((7, 17), values)]
        winner, collected = choose_e5_reward(summaries)
        self.assertEqual(winner, "partial")
        self.assertEqual(collected["binary"], {7: 0.21, 17: 0.23})

    def test_heldout_runs_are_refused(self):
        summary = self._summary("binary", 7, 0.5) | {"split": "heldout"}
        with self.assertRaisesRegex(ValueError, "pilot"):
            choose_e5_reward([summary])


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.puzzles = load_puzzles(PUZZLES)
        self.base = [json.loads(line) for line in REPLIES.read_text(encoding="utf-8").splitlines()][:6]
        self.tmp = Path(tempfile.mkdtemp())

    def _load(self, rows):
        path = self.tmp / "replies.jsonl"
        _write_jsonl(path, rows)
        return load_runs([path], self.puzzles)

    def test_missing_reply_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "missing replies to 1"):
            self._load(self.base[:5])

    def test_duplicate_reply_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "second reply"):
            self._load(self.base + self.base[:1])

    def test_unknown_puzzle_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "not in this split"):
            self._load(self.base[:5] + [self.base[5] | {"puzzle_id": "nope"}])

    def test_inconsistent_run_fields_are_an_error(self):
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self._load(self.base[:5] + [self.base[5] | {"seed": 3}])

    def test_wrong_split_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "generated on heldout"):
            self._load([row | {"split": "heldout"} for row in self.base])


class CommandLineTests(unittest.TestCase):
    def test_score_writes_all_outputs(self):
        with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(io.StringIO()) as printed:
            main(["score", "--puzzles", str(PUZZLES), "--replies", str(REPLIES), "--out", out])
            for name in ("tables.md", "runs.csv", "summary.json", "scored.jsonl"):
                self.assertTrue((Path(out) / name).exists(), name)
            summary = json.loads((Path(out) / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["provenance"]["baseline"], "base")
            self.assertEqual(len((Path(out) / "scored.jsonl").read_text(encoding="utf-8").splitlines()), 24)
        self.assertIn("binary-random-s7", printed.getvalue())


if __name__ == "__main__":
    unittest.main()
