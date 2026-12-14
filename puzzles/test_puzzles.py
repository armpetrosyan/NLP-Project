"""Run from the repository root with python -m unittest puzzles.test_puzzles."""

import json
import re
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .experiments import select_pilot_reward, training_orders
from .generate import LEVELS, _original_prompt, _prompt, _save_dataset, generate_splits
from .rewards import check_answer, make_reward_fn, reward_scores

EXAMPLES = json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))
PUZZLE = EXAMPLES["puzzle"]


class RewardTests(unittest.TestCase):
    def test_shared_examples(self):
        self.assertEqual(PUZZLE["prompt"], _prompt(PUZZLE["numbers"], PUZZLE["target"]))
        for case in EXAMPLES["cases"]:
            with self.subTest(reply=case["reply"]):
                checks = check_answer(PUZZLE, case["reply"])
                self.assertEqual(checks, case["checks"])
                self.assertEqual(reward_scores(checks), case["scores"])

    def test_format_is_independent_of_arithmetic(self):
        reply = "My answer is <answer>(5-2)*3</answer>."
        self.assertEqual(check_answer(PUZZLE, reply), EXAMPLES["cases"][1]["checks"])
        self.assertTrue(check_answer(PUZZLE, "  <answer> 3*(5-2) </answer>\n")["format"])
        checks = check_answer(PUZZLE, "<answer>9</answer>")
        self.assertEqual(checks, dict(correct=False, legal=False, format=True, absolute_error=None))

    def test_only_the_final_tagged_expression_is_scored(self):
        for prefix in ("", "Subtract first. ", "5 > 2, so 5 - 2 = 3.\n"):
            reply = prefix + "<answer>3*(5-2)</answer> \n"
            self.assertEqual(check_answer(PUZZLE, reply), EXAMPLES["cases"][0]["checks"])
        wrong = check_answer(PUZZLE, "3*(5-2) = 9.\n<answer>2*(5-3)</answer>")
        self.assertEqual(wrong, dict(correct=False, legal=True, format=True, absolute_error=5))
        self.assertFalse(check_answer(PUZZLE, "<answer>3*(5-2)=9</answer>")["format"])
        self.assertFalse(check_answer(PUZZLE, "First subtract. <answer> </answer>")["format"])

    def test_distance_only_rewards_legal_replies(self):
        score = make_reward_fn("distance")
        replies = ["3*(5-2)", "2+3+5", "3+5*2", "2*(5-3)", "2-5-3", "3*3", "<answer>9</answer>"]
        scores = score(replies, [[2, 3, 5]] * len(replies), [9] * len(replies))
        self.assertEqual(scores, [1, 1/2, 1/5, 1/6, 1/16, 0, 0])
        legacy = reward_scores({"correct": False, "legal": True, "format": True})
        self.assertEqual(legacy, {"binary": 0, "partial": 0.25, "format_bonus": 0.25})

    def test_mixed_batch_uses_all_inputs(self):
        inputs = [[2, 3, 5], [2, 3, 5, 7], [2, 3, 5, 7, 12]]
        texts = ["3*(5-2)", "(7-3)*(5+2)", "(12-2)*(7+5)*3"]
        score = make_reward_fn("distance")
        self.assertEqual(score(texts, inputs, [9, 28, 360]), [1, 1, 1])
        self.assertEqual(score(texts, inputs, [9, 30, 359]), [1, 1/3, 1/2])

    def test_empty_ambiguous_or_incomplete_answers(self):
        for text in (
            "", "<answer> </answer>", "<answer>3*(5-2)", "3*(5-2)</answer>",
            "<answer>3*(5-2)</answer><answer>2*(5-3)</answer>",
            "<answer><answer>3*(5-2)</answer></answer>",
        ):
            with self.subTest(text=text):
                self.assertFalse(any(check_answer(PUZZLE, text).values()))

    def test_only_the_requested_arithmetic_is_legal(self):
        for text in (
            "5+3", "3*3", "3*(5-2)+0", "52-3", "5+3+2=10", "2/5*3",
            "5//2+3", "3**2-5", "2+3%5", "5- -2+3", "5+(+2)*3", "5.0+2+3",
            "5+2+3 # hi", "sum([2,3,5])", "5(3-2)", "(" * 1000 + "2+3+5" + ")" * 1000,
        ):
            with self.subTest(text=text):
                self.assertFalse(check_answer(PUZZLE, text)["legal"])

    def test_repeats_precedence_and_negative_intermediates(self):
        puzzle = {"numbers": [4, 2, 4], "target": 12}
        self.assertTrue(check_answer(puzzle, "4 + 2 * 4")["correct"])
        self.assertFalse(check_answer(puzzle, "2 + 4 * 2")["legal"])
        self.assertFalse(check_answer(puzzle, "(4 + 2) * 4")["correct"])
        negative_step = {"numbers": [2, 3, 5], "target": 6}
        self.assertTrue(check_answer(negative_step, "3-(2-5)")["correct"])

    def test_batch_rewards_and_mismatched_inputs(self):
        cases = EXAMPLES["cases"]
        numbers = [PUZZLE["numbers"]] * len(cases)
        targets = [PUZZLE["target"]] * len(cases)
        texts = [case["reply"] for case in cases]
        chats = [[{"role": "assistant", "content": text}] for text in texts]
        for rule in ("binary", "partial", "format_bonus", "distance"):
            score = make_reward_fn(rule)
            expected = [case["scores"][rule] for case in cases]
            self.assertEqual(score(texts, numbers, targets), expected)
            self.assertEqual(score(chats, numbers, targets, prompts=[]), expected)
        with self.assertRaises(ValueError):
            make_reward_fn("typo")
        with self.assertRaises(ValueError):
            make_reward_fn("binary")(texts, numbers, targets[:-1])

    def test_each_reply_uses_its_own_puzzle(self):
        score = make_reward_fn("binary")
        replies = ["3*(5-2)", "4+2*4", "4+2*4", "3*(5-2)"]
        numbers = [[2, 3, 5], [4, 2, 4], [4, 2, 4], [2, 4, 5]]
        self.assertEqual(score(replies, numbers, [9, 12, 24, 9]), [1, 1, 0, 0])


class GeneratorTests(unittest.TestCase):
    def test_worked_example_is_correct_and_outside_the_puzzle_space(self):
        prompt = _prompt([2, 3, 5], 9)
        example, task = prompt.split("\n\nNow make ")
        match = re.search(r"Example: Make (\d+) using ([\d, ]+)\.\n(.+)", example, re.DOTALL)
        self.assertIsNotNone(match)
        target, inputs, reply = match.groups()
        numbers = [int(n) for n in inputs.split(",")]
        self.assertEqual(len(numbers), 3)
        self.assertGreater(max(numbers), 9)
        checks = check_answer({"numbers": numbers, "target": int(target)}, reply)
        self.assertTrue(checks["correct"] and checks["format"])
        self.assertTrue(task.startswith("9 using 2, 3, 5."))

    def test_prompt_refresh_preserves_existing_puzzles_and_rejects_other_changes(self):
        splits, answers = generate_splits(train=4, pilot=3, heldout=3)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name, rows in splits.items():
                previous = [
                    row | {"prompt": _original_prompt(row["numbers"], row["target"])}
                    for row in rows
                ]
                (root / f"{name}.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in previous), encoding="utf-8"
                )
            train = root / "train.jsonl"
            before = train.read_bytes()
            heldout = root / "heldout.jsonl"
            saved = heldout.read_bytes()
            heldout.write_text("custom data\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                _save_dataset(root, splits, answers)
            self.assertEqual(train.read_bytes(), before)
            heldout.write_bytes(saved)
            _save_dataset(root, splits, answers)
            _save_dataset(root, splits, answers)
            for name, rows in splits.items():
                lines = (root / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertEqual([json.loads(line) for line in lines], rows)

    def test_no_leakage_and_all_references_solve_their_puzzle(self):
        splits, answers = generate_splits()
        sizes = {split: len(rows) for split, rows in splits.items()}
        self.assertEqual(sizes, {"train": 1000, "pilot": 100, "heldout": 200})
        seen = set()
        ids = set()
        bounds = {"easy": (3, 9, 99), "medium": (4, 15, 200), "hard": (5, 20, 500)}
        for split, rows in splits.items():
            counts = Counter(row["difficulty"] for row in rows)
            self.assertEqual(set(counts), set(LEVELS))
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
            for row in rows:
                key = (tuple(sorted(row["numbers"])), row["target"])
                self.assertNotIn(key, seen)
                seen.add(key)
                self.assertEqual(set(row), {"puzzle_id", "split", "prompt", "numbers", "target", "difficulty"})
                count, upper, target_max = bounds[row["difficulty"]]
                self.assertEqual(len(row["numbers"]), count)
                self.assertTrue(all(1 <= n <= upper for n in row["numbers"]))
                self.assertTrue(1 <= row["target"] <= target_max)
                self.assertEqual(row["split"], split)
                puzzle_id = row["puzzle_id"]
                self.assertNotIn(puzzle_id, ids)
                ids.add(puzzle_id)
                self.assertTrue(check_answer(row, answers[puzzle_id])["correct"], puzzle_id)
        self.assertEqual(set(answers), ids)
        self.assertNotIn(PUZZLE["puzzle_id"], ids)

    def test_easy_examples_keep_their_original_split(self):
        old, _ = generate_splits(mixed=False)
        new, _ = generate_splits()
        for split, rows in old.items():
            self.assertTrue(all("difficulty" not in row for row in rows))
            old_ids = {row["puzzle_id"] for row in rows}
            for row in new[split]:
                if row["difficulty"] == "easy":
                    self.assertIn(row["puzzle_id"], old_ids)

    def test_seed_and_split_sizes(self):
        sizes = dict(train=12, pilot=2, heldout=4)
        first = generate_splits(seed=7, **sizes)
        self.assertEqual(first, generate_splits(seed=7, **sizes))
        self.assertNotEqual(first[0], generate_splits(seed=8, **sizes)[0])
        for count in (-1, 100000):
            with self.assertRaises(ValueError):
                generate_splits(train=count)


class ExperimentTests(unittest.TestCase):
    def test_short_and_full_runs_have_matched_puzzles(self):
        splits, _ = generate_splits(train=40, pilot=3, heldout=1)
        rows = splits["train"]
        original = rows.copy()
        for limit in (12, 13, 40):
            orders = training_orders(rows, seed=7, limit=limit)
            self.assertEqual(orders, training_orders(rows, seed=7, limit=limit))
            self.assertEqual(len(orders["random"]), limit)
            self.assertEqual(rows, original)
            counts = Counter(row["difficulty"] for row in orders["random"])
            self.assertEqual(set(counts), set(LEVELS))
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
            by_level = [row for level in LEVELS for row in orders["random"] if row["difficulty"] == level]
            self.assertEqual(orders["curriculum"], by_level)
        self.assertNotEqual(training_orders(rows, seed=7), training_orders(rows, seed=8))
        with self.assertRaises(ValueError):
            training_orders(splits["heldout"], seed=7)
        with self.assertRaises(ValueError):
            training_orders(rows, seed=7, limit=41)

    def test_pilot_selection_uses_matching_seeds_and_fixed_tie_break(self):
        results = {
            "binary": {1: 0.6, 2: 0.2},
            "partial": {1: 0.3, 2: 0.3},
            "format_bonus": {1: 0.2, 2: 0.4},
            "distance": {1: 0.5, 2: 0.5},
        }
        self.assertEqual(select_pilot_reward(results), "distance")
        results["binary"] = {1: 0.5, 2: 0.5}
        self.assertEqual(select_pilot_reward(results), "binary")
        del results["distance"][2]
        with self.assertRaises(ValueError):
            select_pilot_reward(results)
