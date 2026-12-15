# External benchmarks

| Run | Reward | Order | Seed | gsm8k % [95% CI] | gsm8k Δ vs base, pp [95% CI] | ifeval % [95% CI] | ifeval Δ vs base, pp [95% CI] | aime24 % [95% CI] | aime24 Δ vs base, pp [95% CI] | aime25 % [95% CI] | aime25 Δ vs base, pp [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base-4b | – | – | – | 82.5 [80.4, 84.5] (n=1319) | – | 79.3 [76.0, 82.6] (n=541) | – | 23.3 [10.0, 40.0] (n=30) | – | 20.0 [6.7, 33.3] (n=30) | – |
| binary-random-s42 | binary | random | 42 | 84.6 [81.4, 87.6] (n=500) | +6.2 [+3.0, +9.8] | 80.4 [76.9, 83.7] (n=541) | +1.1 [-0.4, +2.6] | 23.3 [10.0, 40.0] (n=30) | +0.0 [+0.0, +0.0] | 13.3 [3.3, 26.7] (n=30) | -6.7 [-16.7, +0.0] |
| distance-random-s42 | distance | random | 42 | 83.6 [80.4, 86.8] (n=500) | +5.2 [+1.8, +8.6] | 79.7 [76.3, 83.0] (n=541) | +0.4 [-1.3, +2.0] | 20.0 [6.7, 36.7] (n=30) | -3.3 [-10.0, +0.0] | 10.0 [0.0, 20.0] (n=30) | -10.0 [-20.0, +0.0] |
| format_bonus-random-s42 | format_bonus | random | 42 | 84.0 [80.8, 87.2] (n=500) | +5.6 [+2.2, +9.0] | 79.9 [76.3, 83.2] (n=541) | +0.6 [-0.9, +1.8] | 23.3 [10.0, 40.0] (n=30) | +0.0 [-10.0, +10.0] | 10.0 [0.0, 20.0] (n=30) | -10.0 [-20.0, +0.0] |
| partial-random-s42 | partial | random | 42 | 84.4 [81.2, 87.4] (n=500) | +6.0 [+2.6, +9.8] | 79.7 [76.3, 83.2] (n=541) | +0.4 [-1.1, +1.8] | 20.0 [6.7, 33.3] (n=30) | -3.3 [-10.0, +0.0] | 10.0 [0.0, 20.0] (n=30) | -10.0 [-20.0, +0.0] |

Headline metrics: gsm8k = exact_match (flexible-extract); ifeval = prompt_level_strict_acc (none); aime24 = exact_match (none); aime25 = exact_match (none)
Δ = paired difference against `base-4b` on the same items.
