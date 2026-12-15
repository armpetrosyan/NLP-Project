# Results on the heldout split

## Runs

| Run | Condition | Seed | n | Exact % [95% CI] | Δ vs base, pp [95% CI] | Easy % (n=67) | Medium % (n=66) | Hard % (n=67) | Legal % | Format % | Mean absolute error (legal n) | Wrong but credited % | Mean chars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base-4b-nf4 | base | – | 200 | 45.5 [38.5, 52.5] | – | 68.7 | 51.5 | 16.4 | 47.5 | 52.0 | 0.24 (95) | – | 776 |
| binary-random-s42-nf4 | binary/random | 42 | 200 | 52.0 [45.5, 59.5] | +6.5 [+0.0, +13.0] | 74.6 | 62.1 | 19.4 | 57.5 | 62.5 | 0.57 (115) | 0.0 | 600 |
| distance-random-s42-nf4 | distance/random | 42 | 200 | 54.5 [47.5, 61.5] | +9.0 [+2.5, +16.0] | 83.6 | 63.6 | 16.4 | 57.0 | 61.5 | 0.21 (114) | 2.5 | 660 |
| format_bonus-random-s42-nf4 | format_bonus/random | 42 | 200 | 44.5 [37.5, 51.5] | -1.0 [-8.5, +6.0] | 64.2 | 53.0 | 16.4 | 64.5 | 69.5 | 4.32 (129) | 25.0 | 559 |
| partial-random-s42-nf4 | partial/random | 42 | 200 | 52.0 [45.0, 59.0] | +6.5 [-0.5, +13.0] | 82.1 | 60.6 | 13.4 | 61.0 | 64.5 | 3.65 (122) | 9.0 | 604 |

## Conditions over seeds

| Condition | Runs | Exact % mean ± std | Easy % | Medium % | Hard % |
|---|---|---|---|---|---|
| base | 1 | 45.5 | 68.7 | 51.5 | 16.4 |
| binary/random | 1 | 52.0 | 74.6 | 62.1 | 19.4 |
| distance/random | 1 | 54.5 | 83.6 | 63.6 | 16.4 |
| format_bonus/random | 1 | 44.5 | 64.2 | 53.0 | 16.4 |
| partial/random | 1 | 52.0 | 82.1 | 60.6 | 13.4 |
