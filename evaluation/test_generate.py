"""Check caching, resuming and the replies format of evaluation.generate with a fake model (no GPU)."""

import tempfile
import unittest
from pathlib import Path

from evaluation.data import load_puzzles, load_runs
from evaluation.generate import DiskCache, adapter_digest, cache_key, generate_replies, messages_for, replies_rows

PUZZLES = Path(__file__).parent / "samples" / "puzzles.jsonl"
IDENTITY = {"model": "fake", "revision": "abc", "adapter_sha256": None, "backend": "fake", "max_new_tokens": 8}
RUN = {"run_id": "base", "reward": None, "order": None, "seed": None, "split": "sample", "model": "fake",
       "model_revision": "abc", "checkpoint": None, "generation": {"backend": "fake"}}


class FakeModel:
    def __init__(self, fail_after=None):
        self.calls = []
        self.fail_after = fail_after

    def __call__(self, conversations):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise RuntimeError("session disconnected")
        self.calls.append(conversations)
        return [{"text": f"<answer>{c[0]['content'][:7]}</answer>", "prompt_tokens": 10, "completion_tokens": 3}
                for c in conversations]


class GenerateTests(unittest.TestCase):
    def setUp(self):
        self.puzzles = load_puzzles(PUZZLES)
        self.cache = DiskCache(tempfile.mkdtemp())

    def _generate(self, model, identity=IDENTITY, batch_size=4):
        return generate_replies(self.puzzles, model, identity, self.cache, batch_size=batch_size, log=lambda _: None)

    def test_second_run_reads_only_from_cache(self):
        first, stats = self._generate(FakeModel())
        self.assertEqual(stats["model_calls"], 6)
        model = FakeModel()
        second, stats = self._generate(model)
        self.assertEqual(model.calls, [])
        self.assertEqual((stats["model_calls"], stats["cache_hits"]), (0, 6))
        self.assertEqual({k: v["text"] for k, v in first.items()}, {k: v["text"] for k, v in second.items()})

    def test_interrupted_run_resumes_from_saved_batches(self):
        with self.assertRaises(RuntimeError):
            self._generate(FakeModel(fail_after=1), batch_size=4)
        model = FakeModel()
        _, stats = self._generate(model, batch_size=4)
        self.assertEqual((stats["cache_hits"], stats["model_calls"]), (4, 2))

    def test_changed_settings_do_not_reuse_cache(self):
        self._generate(FakeModel())
        _, stats = self._generate(FakeModel(), identity=IDENTITY | {"max_new_tokens": 16})
        self.assertEqual(stats["model_calls"], 6)

    def test_cache_key_depends_on_prompt(self):
        a, b = (messages_for(self.puzzles[pid]) for pid in ("s-easy-1", "s-easy-2"))
        self.assertNotEqual(cache_key(IDENTITY, a), cache_key(IDENTITY, b))

    def test_rows_load_in_the_scoring_pipeline(self):
        results, _ = self._generate(FakeModel())
        rows = replies_rows(self.puzzles, results, RUN)
        path = Path(tempfile.mkdtemp()) / "replies.jsonl"
        path.write_text("".join(__import__("json").dumps(row) + "\n" for row in rows), encoding="utf-8")
        runs = load_runs([path], self.puzzles)
        self.assertEqual(len(runs["base"]["replies"]), 6)
        self.assertEqual(rows[0]["prompt_tokens"], 10)


class AdapterDigestTests(unittest.TestCase):
    def test_digest_changes_with_weights(self):
        folder = Path(tempfile.mkdtemp())
        (folder / "adapter_config.json").write_text("{}")
        (folder / "adapter_model.safetensors").write_bytes(b"one")
        first = adapter_digest(folder)
        (folder / "adapter_model.safetensors").write_bytes(b"two")
        self.assertNotEqual(first, adapter_digest(folder))

    def test_missing_adapter_is_an_error(self):
        with self.assertRaises(ValueError):
            adapter_digest(tempfile.mkdtemp())

    def test_starting_model_has_no_digest(self):
        self.assertIsNone(adapter_digest(None))

    def test_4bit_loading_needs_the_hf_backend(self):
        from contextlib import redirect_stderr
        from io import StringIO

        from evaluation.generate import main

        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            main(["--split", "heldout", "--run-id", "x", "--model", "m", "--load-in-4bit", "--out", "x.jsonl"])
        self.assertIn("--load-in-4bit needs --backend hf", err.getvalue())


if __name__ == "__main__":
    unittest.main()
