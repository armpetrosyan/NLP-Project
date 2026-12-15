# Results on the heldout split

## Runs

| Run | Condition | Seed | n | Exact % [95% CI] | Δ vs base, pp [95% CI] | Easy % (n=67) | Medium % (n=66) | Hard % (n=67) | Legal % | Format % | Mean absolute error (legal n) | Wrong but credited % | Mean chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base-4b | base | – | 200 | 41.5 [35.0, 48.5] | – | 62.7 | 40.9 | 20.9 | 53.0 | 58.0 | 1.78 (106) | – | 666 |
| binary-random-s42 | binary/random | 42 | 200 | 26.5 [20.5, 33.0] | -15.0 [-22.5, -7.5] | 46.3 | 19.7 | 13.4 | 64.5 | 72.5 | 12.34 (129) | 0.0 | 377 |
| distance-random-s42 | distance/random | 42 | 200 | 42.0 [35.5, 49.0] | +0.5 [-6.0, +6.5] | 61.2 | 48.5 | 16.4 | 53.5 | 59.0 | 4.46 (107) | 11.5 | 663 |
| format_bonus-random-s42 | format_bonus/random | 42 | 200 | 25.5 [19.5, 31.5] | -16.0 [-23.5, -8.5] | 44.8 | 18.2 | 13.4 | 69.5 | 81.0 | 11.23 (139) | 55.5 | 321 |
| partial-random-s42 | partial/random | 42 | 200 | 39.5 [32.5, 46.5] | -2.0 [-9.5, +5.5] | 52.2 | 50.0 | 16.4 | 59.5 | 67.5 | 7.76 (119) | 20.0 | 559 |

## Conditions over seeds

| Condition | Runs | Exact % mean ± std | Easy % | Medium % | Hard % |
|---|---|---|---|---|---|
| base | 1 | 41.5 | 62.7 | 40.9 | 20.9 |
| binary/random | 1 | 26.5 | 46.3 | 19.7 | 13.4 |
| distance/random | 1 | 42.0 | 61.2 | 48.5 | 16.4 |
| format_bonus/random | 1 | 25.5 | 44.8 | 18.2 | 13.4 |
| partial/random | 1 | 39.5 | 52.2 | 50.0 | 16.4 |
