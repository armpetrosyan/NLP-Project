"""Check sampled-group scoring and the sampled generation path with hand-made replies (no GPU)."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from evaluation.__main__ import main
from evaluation.data import load_puzzles, load_runs
from evaluation.generate import flatten_greedy, sample_rows
from evaluation.groups import load_sample_runs, score_groups, summarize_groups

PUZZLES = Path(__file__).parent / "samples" / "puzzles.jsonl"
RUN = {"run_id": "base-k2", "reward": None, "order": None, "seed": None, "split": "sample", "model": "fake",
       "model_revision": "abc", "checkpoint": None, "generation": {"decoding": "sample", "samples": 2}}

# Two replies per puzzle. Which rewards differ within each group (i.e. give GRPO a signal):
#   s-easy-1:   correct+tagged, legal miss     -> all four differ
#   s-easy-2:   correct untagged, correct tagged -> only format_bonus differs (0.75 vs 1)
#   s-medium-1: legal miss, illegal            -> partial and distance differ
#   s-medium-2: both illegal                   -> none differ
#   s-hard-1:   illegal tagged, illegal        -> only format_bonus differs
#   s-hard-2:   legal miss, illegal (extra 0)  -> partial and distance differ
REPLIES = {
    "s-easy-1": ["<answer>3 * (5 - 2)</answer>", "2 + 3 + 5"],
    "s-easy-2": ["(4 + 6) * 1", "<answer>(4 + 6) * 1</answer>"],
    "s-medium-1": ["2 + 3 + 4 + 5", "9"],
    "s-medium-2": ["no", "no"],
    "s-hard-1": ["<answer>1 + 2</answer>", "1 + 2"],
    "s-hard-2": ["2 * 3 + 4 + 5 + 6", "2 * 3 + 4 + 5 + 6 + 0"],
}


def _rows():
    return [RUN | {"puzzle_id": pid, "sample_index": i, "reply": text, "completion_tokens": 5}
            for pid, texts in REPLIES.items() for i, text in enumerate(texts)]


def _write(rows):
    path = Path(tempfile.mkdtemp()) / "samples.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


class GroupTests(unittest.TestCase):
    def setUp(self):
        self.puzzles = load_puzzles(PUZZLES)

    def _summary(self, rows):
        runs = load_sample_runs([_write(rows)], self.puzzles)
        run = runs["base-k2"]
        return summarize_groups(run, score_groups(run, self.puzzles))

    def test_metrics_match_hand_counts(self):
        s = self._summary(_rows())
        self.assertEqual((s["puzzles"], s["k"]), (6, 2))
        self.assertAlmostEqual(s["sample_exact"], 3 / 12)
        self.assertAlmostEqual(s["any_correct"], 2 / 6)
        self.assertAlmostEqual(s["format"], 3 / 12)
        no_signal = s["no_signal"]
        self.assertAlmostEqual(no_signal["binary"], 5 / 6)        # all but easy-1
        self.assertAlmostEqual(no_signal["partial"], 3 / 6)       # easy-2, medium-2, hard-1
        self.assertAlmostEqual(no_signal["format_bonus"], 3 / 6)  # medium-1, medium-2, hard-2
        self.assertAlmostEqual(no_signal["distance"], 3 / 6)      # easy-2, medium-2, hard-1
        self.assertEqual(s["by_difficulty"]["easy"]["any_correct"], 1.0)
        self.assertEqual(s["mean_completion_tokens"], 5)

    def test_uneven_group_sizes_are_an_error(self):
        with self.assertRaisesRegex(ValueError, "different numbers of samples"):
            self._summary(_rows()[:-1])

    def test_regular_scorer_refuses_sampled_file(self):
        with self.assertRaisesRegex(ValueError, "evaluation groups"):
            load_runs([_write(_rows())], self.puzzles)

    def test_command_writes_outputs(self):
        out = tempfile.mkdtemp()
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            main(["groups", "--puzzles", str(PUZZLES), "--samples", str(_write(_rows())), "--out", out])
        for name in ("groups.md", "groups.json", "scored_groups.jsonl"):
            self.assertTrue((Path(out) / name).exists(), name)
        self.assertIn("No signal: binary %", printed.getvalue())


class SampledGenerationTests(unittest.TestCase):
    def test_sample_rows_round_trip_into_groups(self):
        puzzles = load_puzzles(PUZZLES)
        results = {pid: {"prompt_tokens": 9, "samples": [
            {"text": t, "completion_tokens": 4, "finish_reason": "stop"} for t in texts]}
            for pid, texts in REPLIES.items()}
        rows = sample_rows(puzzles, results, RUN)
        self.assertEqual(len(rows), 12)
        runs = load_sample_runs([_write(rows)], puzzles)
        self.assertEqual(runs["base-k2"]["k"], 2)

    def test_greedy_output_keeps_the_original_cache_layout(self):
        flat = flatten_greedy({"prompt_tokens": 9, "samples": [
            {"text": "x", "completion_tokens": 1, "finish_reason": "stop"}]})
        self.assertEqual(flat, {"prompt_tokens": 9, "text": "x", "completion_tokens": 1, "finish_reason": "stop"})


if __name__ == "__main__":
    unittest.main()
