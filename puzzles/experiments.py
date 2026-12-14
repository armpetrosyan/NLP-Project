"""Prepare matched training orders and choose the pilot reward for Project I."""

import random
from statistics import mean

from .generate import LEVELS
from .rewards import REWARD_RULES


def training_orders(rows, *, seed, limit=None):
    """Select the same prompts before ordering them for random and curriculum runs."""
    rng = random.Random(seed)
    groups = {level: [] for level in LEVELS}
    seen = set()
    for row in rows:
        if row["split"] != "train":
            raise ValueError("Training orders require the train split")
        if row["puzzle_id"] in seen:
            raise ValueError(f"Repeated training puzzle: {row['puzzle_id']}")
        seen.add(row["puzzle_id"])
        groups[row["difficulty"]].append(row)

    if limit is None:
        limit = len(seen)
    if type(limit) is not int or not 1 <= limit <= len(seen):
        raise ValueError("Choose a positive prompt limit within the training set")

    # Take turns across levels so even a short run gets a balanced sample.
    for group in groups.values():
        rng.shuffle(group)
    selected = []
    while len(selected) < limit:
        for group in groups.values():
            if group and len(selected) < limit:
                selected.append(group.pop())

    rng.shuffle(selected)
    # Stable sorting keeps the same relative order within each level.
    curriculum = sorted(selected, key=lambda row: LEVELS.index(row["difficulty"]))
    return {"random": selected, "curriculum": curriculum}


def select_pilot_reward(accuracies):
    """Choose by mean pilot exact accuracy over matching seeds. Ties favor R1 to R4."""
    if set(accuracies) != set(REWARD_RULES):
        raise ValueError("Provide pilot accuracies for all four rewards")
    seeds = set(accuracies["binary"])
    if not seeds or any(set(scores) != seeds for scores in accuracies.values()):
        raise ValueError("Use the same nonempty set of seeds for all four rewards")
    if any(not 0 <= value <= 1 for scores in accuracies.values() for value in scores.values()):
        raise ValueError("Pilot accuracy must be a fraction between 0 and 1")
    return max(REWARD_RULES, key=lambda rule: mean(accuracies[rule].values()))
