"""Shared checker and reward functions for training and evaluation."""

import ast
import operator
import re

OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}
ANSWER_TAG = re.compile(r"<answer>([^<>]*)</answer>")
MAX_EXPRESSION_LENGTH = 128
REWARD_RULES = ("binary", "partial", "format_bonus", "distance")


def _evaluate(expression, numbers):
    """Return the integer result only if the syntax and number counts are legal."""
    if len(expression) > MAX_EXPRESSION_LENGTH or not re.fullmatch(r"[0-9+*()\s-]+", expression):
        return None

    used = []

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            used.append(node.value)
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
            return OPERATIONS[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError("Only integers and binary +, -, * are allowed")

    try:
        value = visit(ast.parse(expression, mode="eval").body)
    except (SyntaxError, ValueError):
        return None
    return value if sorted(used) == sorted(numbers) else None


def check_answer(puzzle, reply):
    """Grade the expression separately from the placement of its answer block."""
    text = reply.strip()
    expression = text
    formatted = False
    if "<" in text or ">" in text:
        match = ANSWER_TAG.search(text)
        if match and text.count("<answer>") == 1 and text.count("</answer>") == 1:
            expression = match.group(1).strip()
            formatted = bool(expression) and "=" not in expression and match.end() == len(text)

    value = _evaluate(expression, puzzle["numbers"])
    error = None if value is None else abs(value - puzzle["target"])
    return {
        "correct": error == 0,
        "legal": value is not None,
        "format": formatted,
        "absolute_error": error,
    }


def reward_scores(checks):
    """Score a checked reply. Older saved checks lack the numerical error."""
    correct = float(checks["correct"])
    scores = {
        "binary": correct,
        "partial": 1.0 if checks["correct"] else 0.25 * checks["legal"],
        "format_bonus": 0.75 * correct + 0.25 * checks["format"],
    }
    if "absolute_error" in checks:
        error = checks["absolute_error"]
        scores["distance"] = 0.0 if error is None else 1.0 / (1 + error)
    return scores


def make_reward_fn(rule):
    """Select one scoring rule for a GRPO batch of text or assistant messages."""
    if rule not in REWARD_RULES:
        raise ValueError(f"Unknown reward rule: {rule}")

    def reward_fn(completions, numbers, target, **kwargs):
        scores = []
        for reply, inputs, goal in zip(completions, numbers, target, strict=True):
            if isinstance(reply, list):
                reply = reply[-1]["content"]
            checks = check_answer({"numbers": inputs, "target": goal}, reply)
            scores.append(reward_scores(checks)[rule])
        return scores

    reward_fn.__name__ = rule
    return reward_fn
