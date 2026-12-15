"""Check the benchmark comparison table on hand-made lm-eval outputs (no GPU, lm-eval not needed)."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from evaluation.benchmarks import BENCHMARKS, benchmark_table, load_results, main, per_item_scores, select_items


def _write_run(root, run_id, reward, gsm8k, ifeval):
    """gsm8k / ifeval: lists of 0/1 per item. GSM8K also gets a strict-match row that must be ignored."""
    folder = Path(root) / run_id
    folder.mkdir()
    record = {"run_id": run_id, "reward": reward, "order": reward and "random", "seed": reward and 7,
              "tasks": {"gsm8k": {}, "ifeval": {}}}
    (folder / "benchmarks.json").write_text(json.dumps(record), encoding="utf-8")
    with (folder / "gsm8k_samples.jsonl").open("w") as handle:
        for i, value in enumerate(gsm8k):
            handle.write(json.dumps({"doc_id": i, "filter": "flexible-extract", "exact_match": value}) + "\n")
            handle.write(json.dumps({"doc_id": i, "filter": "strict-match", "exact_match": 0.0}) + "\n")
    with (folder / "ifeval_samples.jsonl").open("w") as handle:
        for i, value in enumerate(ifeval):
            handle.write(json.dumps({"doc_id": i, "filter": "none", "prompt_level_strict_acc": bool(value),
                                     "inst_level_strict_acc": [bool(value)]}) + "\n")
    return folder


class BenchmarkTableTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.base = _write_run(self.root, "base", None, [1, 0, 1, 0], [1, 1, 0, 0])
        self.trained = _write_run(self.root, "binary-random-s7", "binary", [1, 1, 1, 0], [1, 0, 0, 0])

    def test_headline_filter_is_used(self):
        scores = per_item_scores(self.base / "gsm8k_samples.jsonl", *BENCHMARKS["gsm8k"]["headline"])
        self.assertEqual(scores, {0: 1.0, 1: 0.0, 2: 1.0, 3: 0.0})

    def test_table_has_accuracy_and_paired_delta(self):
        text = benchmark_table(load_results([self.base, self.trained]))
        row = next(line for line in text.splitlines() if line.startswith("| binary-random-s7"))
        self.assertIn("75.0 [", row)    # GSM8K 3/4
        self.assertIn("+25.0 [", row)   # vs base 2/4
        self.assertIn("-25.0 [", row)   # IFEval 1/4 vs 2/4
        self.assertIn("paired difference against `base`", text)

    def test_subset_run_is_paired_on_the_same_items_of_a_full_baseline(self):
        # lm-eval numbers a 2-item subset of items {1, 3} as doc 0 and doc 1.
        subset = _write_run(self.root, "partial-random-s7", "partial", [1, 1], [1, 0])
        record = json.loads((subset / "benchmarks.json").read_text())
        record["tasks"]["gsm8k"]["items"] = [3, 1]
        (subset / "benchmarks.json").write_text(json.dumps(record))
        runs = load_results([self.base, subset])
        self.assertEqual(runs[1]["scores"]["gsm8k"], {1: 1.0, 3: 1.0})
        row = next(line for line in benchmark_table(runs).splitlines() if line.startswith("| partial"))
        self.assertIn("+100.0 [", row)  # base got items 1 and 3 wrong, the subset run got both right

    def test_command_writes_table(self):
        out = tempfile.mkdtemp()
        with contextlib.redirect_stdout(io.StringIO()):
            main(["table", "--results", str(Path(self.root) / "*"), "--out", out])
        self.assertIn("binary-random-s7", (Path(out) / "benchmarks.md").read_text(encoding="utf-8"))


class ItemSelectionTests(unittest.TestCase):
    def test_subset_is_fixed_sorted_and_unique(self):
        items = select_items(1319, 300)
        self.assertEqual(items, select_items(1319, 300))
        self.assertEqual(items, sorted(set(items)))
        self.assertEqual(len(items), 300)

    def test_whole_task_when_no_count(self):
        self.assertIsNone(select_items(1319, None))
        self.assertIsNone(select_items(30, 50))


if __name__ == "__main__":
    unittest.main()
