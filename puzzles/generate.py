"""Generate deterministic, disjoint Countdown datasets with private answer keys."""

import argparse
import json
import operator
import random
from collections import Counter
from itertools import cycle, islice, product
from pathlib import Path
from tempfile import TemporaryDirectory

from .rewards import check_answer

OPERATORS = {"+": operator.add, "-": operator.sub, "*": operator.mul}
# The team uses this puzzle in examples and development checks.
EXAMPLE_ID = "2-3-5-9"
LEVELS = ("easy", "medium", "hard")


def _solution_pool():
    """Keep one witness for every distinct (sorted inputs, target) puzzle."""
    solutions = {}
    for a, b, c in product(range(1, 10), repeat=3):
        numbers = tuple(sorted((a, b, c)))
        for (op1, first), (op2, second) in product(OPERATORS.items(), repeat=2):
            candidates = (
                (second(first(a, b), c), f"({a} {op1} {b}) {op2} {c}"),
                (first(a, second(b, c)), f"{a} {op1} ({b} {op2} {c})"),
            )
            for target, expression in candidates:
                if 1 <= target <= 99:
                    solutions.setdefault((numbers, target), expression)
    return solutions


def _puzzle_id(numbers, target):
    return "-".join(str(value) for value in (*numbers, target))


def _prompt(numbers, target):
    # Three-number puzzles use only 1–9, so this example cannot be a test item.
    inputs = ", ".join(map(str, numbers))
    return (
        "Reach the target using each given number exactly once, including repeats. "
        "Use only binary +, -, * and parentheses.\n\n"
        "Example: Make 60 using 2, 4, 10.\n"
        "2 + 4 = 6, then 6 * 10 = 60.\n"
        "<answer>(2+4)*10</answer>\n\n"
        f"Now make {target} using {inputs}.\n"
        "You may briefly explain your calculation. Finish with exactly one "
        "<answer>expression</answer> block. Omit the equals sign inside the tags."
    )


def _original_prompt(numbers, target):
    """Recognize datasets generated before the worked example was introduced."""
    inputs = ", ".join(map(str, numbers))
    return (
        f"Make {target} using {inputs}. Use each given number exactly once, "
        "including any repeats. Use only binary +, -, * and parentheses. "
        "Reply only with <answer>expression</answer> without an equals sign."
    )


def _sample_solutions(rng, count, *, inputs, max_number, max_target):
    """Construct expressions from pairs of operands, keeping one per unique puzzle."""
    solutions = {}
    operators = tuple(OPERATORS.items())
    for _ in range(100 * count):
        numbers = tuple(sorted(rng.randint(1, max_number) for _ in range(inputs)))
        terms = [(n, str(n)) for n in numbers]
        while len(terms) > 1:
            left, left_text = terms.pop(rng.randrange(len(terms)))
            right, right_text = terms.pop(rng.randrange(len(terms)))
            symbol, operation = rng.choice(operators)
            terms.append((operation(left, right), f"({left_text} {symbol} {right_text})"))
        target, expression = terms[0]
        if 1 <= target <= max_target:
            solutions.setdefault((numbers, target), expression)
            if len(solutions) == count:
                break
    if len(solutions) != count:
        raise ValueError(f"Could not sample {count} unique puzzles with {inputs} inputs")
    return solutions


def generate_splits(*, seed=42, train=1000, pilot=100, heldout=200, mixed=True):
    """Return split records and a separate mapping from puzzle ID to one solution."""
    sizes = {"train": train, "pilot": pilot, "heldout": heldout}
    if any(type(count) is not int or count < 0 for count in sizes.values()):
        raise ValueError("Split sizes must be non-negative integers")

    easy = _solution_pool()
    keys = [key for key in sorted(easy) if _puzzle_id(*key) != EXAMPLE_ID]
    total = sum(sizes.values())
    if not 1 <= total <= len(keys):
        raise ValueError(f"Request between 1 and {len(keys)} puzzles in total")
    rng = random.Random(seed)
    rng.shuffle(keys)

    # Reserve the original easy-only partitions first. A former training puzzle
    # must never move into evaluation when the team switches to the mixed set.
    easy_partitions = {}
    for split, count in sizes.items():
        easy_partitions[split] = [keys.pop() for _ in range(count)]

    levels = cycle(LEVELS if mixed else ("easy",))
    split_levels = {name: list(islice(levels, count)) for name, count in sizes.items()}
    counts = Counter(level for group in split_levels.values() for level in group)
    medium = _sample_solutions(rng, counts["medium"], inputs=4, max_number=15, max_target=200)
    hard = _sample_solutions(rng, counts["hard"], inputs=5, max_number=20, max_target=500)
    sources = {"medium": iter(medium), "hard": iter(hard)}
    pool = easy | medium | hard

    splits = {}
    answers = {}
    for split, difficulties in split_levels.items():
        rows = []
        sources["easy"] = iter(easy_partitions[split])
        for level in difficulties:
            numbers, target = next(sources[level])
            puzzle_id = _puzzle_id(numbers, target)
            row = {
                "puzzle_id": puzzle_id,
                "split": split,
                "prompt": _prompt(numbers, target),
                "numbers": list(numbers),
                "target": target,
            }
            if mixed:
                row["difficulty"] = level
            solution = pool[numbers, target]
            if not check_answer(row, solution)["correct"]:
                raise RuntimeError(f"Invalid reference for {puzzle_id}: {solution}")
            answers[puzzle_id] = solution
            rows.append(row)
        if mixed:
            rng.shuffle(rows)
        splits[split] = rows
    return splits, answers


def _save_dataset(output_dir, splits, answers):
    """Refresh old prompts only when all original puzzle records match."""
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {output_dir / "solutions.json": json.dumps(answers, indent=2) + "\n"}
    for name, rows in splits.items():
        files[output_dir / f"{name}.jsonl"] = "".join(json.dumps(row) + "\n" for row in rows)

    pending = {}
    for path, content in files.items():
        if not path.exists():
            pending[path] = content
            continue
        existing = path.read_text(encoding="utf-8")
        if existing == content:
            continue
        original = "".join(
            json.dumps(row | {"prompt": _original_prompt(row["numbers"], row["target"])}) + "\n"
            for row in splits.get(path.stem, [])
        )
        if path.suffix != ".jsonl" or existing != original:
            raise ValueError(f"{path} already contains different data. Choose another --output-dir.")
        pending[path] = content

    # Validate every split before writing. Each replacement can be retried safely.
    if pending:
        with TemporaryDirectory(dir=output_dir) as staging:
            for path, content in pending.items():
                (Path(staging) / path.name).write_bytes(content.encode("utf-8"))
            for path in pending:
                (Path(staging) / path.name).replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", type=int, default=1000)
    parser.add_argument("--pilot", type=int, default=100)
    parser.add_argument("--heldout", type=int, default=200)
    parser.add_argument("--easy-only", action="store_true", help="Reproduce the original three-number dataset")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = Path("data/puzzles" if args.easy_only else "data/puzzles/mixed")
    try:
        splits, answers = generate_splits(
            seed=args.seed, train=args.train, pilot=args.pilot, heldout=args.heldout,
            mixed=not args.easy_only,
        )
        _save_dataset(args.output_dir, splits, answers)
    except ValueError as error:
        parser.error(str(error))

    print(f"Dataset in {args.output_dir} (seed {args.seed})")
    for name, rows in splits.items():
        print(f"{name}: {len(rows)} puzzles")


if __name__ == "__main__":
    main()
