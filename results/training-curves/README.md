# Training curves and examples from the GRPO rollout logs (seed 42)

Made with `python -m evaluation.training_curves` from Hamlet's four runs (`hf-fallback-random-<reward>-100`):
every training reply with its reward, 100 steps x 2 puzzles x 8 replies = 1,600 replies per run. All four runs see
the same puzzles in the same order, so they can be compared step by step.

| File | Content |
|---|---|
| `training_curves.png` | Correct, format, cut-off and wrong-but-rewarded replies per step, rolling mean over 10 steps |
| `no_signal_groups.png` | Share of groups that gave GRPO no learning signal |
| `training_curves.csv` | The per-step numbers behind both figures |

## Groups with no learning signal

GRPO compares the 8 replies to one puzzle. When all 8 get the same reward, every advantage is zero and the
puzzle teaches nothing. The project plan asked us to track this, mainly as the risk of binary.

| Reward | No signal, training (of 200 groups) | All 8 scored 0 | All 8 same reward > 0 | Predicted from the pilot (starting model, 8 samples) |
|---|---|---|---|---|
| binary | 51.5% | 31.5% | 20.0% | 53% |
| partial | 39.5% | 17.0% | 22.5% | 37% |
| distance | 39.5% | 19.5% | 20.0% | 37% |
| format_bonus | 34.5% | 14.0% | 20.5% | 32% |

- binary learned from only about half of its puzzles: on 31.5% every reply was wrong, on 20% every reply was right.
- Partial credit, distance and the format bonus split more groups, because wrong replies can still differ in reward.
- The pilot predicted these shares within 3 points, so the 8-sample pilot check is a cheap, reliable forecast.

## Example: how format_bonus rewards a wrong answer

Step 96, puzzle *make 170 using 7, 9, 14, 16, 19*. Six of the eight replies ran out of tokens and scored 0. Two
replies stopped early with a well-formatted but wrong answer and scored 0.25:

```
- 16 + 14 = 30
- 9 + 7 = 16
- 30 * 16 = 480
- 480 - 19 = 170          <- actually 461

<answer>(16+14)*(9+7)-19</answer>
```

Within this group the two wrong replies get the only positive advantage, so GRPO pushes the model towards
stopping early with a confident, formatted wrong answer. Over training, format_bonus's wrong-but-rewarded share
climbs from 6% (steps 1–20) to 22% (steps 81–100) while its correct rate stays at 46%. On the held-out puzzles
(4-bit) 25% of its replies are wrong but rewarded.

A second case, step 100, *make 6 using 1, 3, 3*:

```
(3 + 3) - 1 = 6           <- actually 5

<answer>(3+3)-1</answer>
```

At step 96, five of the eight replies to *make 21 using 3, 6, 9* were the identical wrong line
`(3 * 6) + 9 = 21` (actually 27), each rewarded 0.25.

## Example: replies that hit 512 tokens are mostly loops

In every run, over half of the cut-off replies repeat the same line 3 or more times; finished replies almost never
do.

| Reward | Cut-off replies with a line repeated 3+ times | Finished replies with a line repeated 3+ times |
|---|---|---|
| binary | 55% (390/711) | 3% (28/889) |
| partial | 55% (376/678) | 4% (34/922) |
| format_bonus | 53% (371/697) | 4% (37/903) |
| distance | 56% (410/732) | 5% (43/868) |

Step 100 of binary, *make 29 using 2, 4, 7, 7, 12* (one answer: (12 - 7) * 7 - 4 - 2). The reply cycles through
the same three failed attempts until it is cut off (excerpt; the model's dashes are shown as "—"):

```
(12 + 7) = 19
(7 - 4) = 3
Then 19 + 3 = 22
Then 22 + 2 = 24 — not enough.
...
(7 * 4) = 28
28 + (12 - 7) = 28 + 5 = 33 — too high.
...
(7 * 4) = 28
28 + (12 - 7) = 28 + 5 = 33 — too high.
...
(7 * 4) = 28
28 + (12 - 7) = 28 + 5 = 33 — too high.
...
(12 + 7) = 19
(7 - 4) = 3
19 + 3 = 22
22 + 2 = 24 — not enough.
```

This is why the 1024-token test barely helped (held-out 42.0% → 42.5%): a looping reply is stuck, not short of space.

"A line repeated 3+ times" counts lines longer than 12 characters that appear at least three times in one reply.
