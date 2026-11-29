# Exit-signal results

Data: github.com/yc-oss/api companies/all.json (sha256 `477ba1cf4671…`, matches pinned snapshot: True).
Cohorts 2006-2018: 1658 companies; 1432 used, 180 dropped for missing fields, 46 dropped because the one-liner states the outcome.

## Main test: train 2006-2014 (n=533, 37.7% exited), test 2015-2018 (n=899, 24.8% exited)

| Model | AUC (95% CI) | Brier | Exit rate in top 10% (95% CI) |
|---|---|---|---|
| Base rate | 0.500 (0.500-0.500) | 0.2032 | 24.8% (21.9%-27.7%) |
| Industry rate | 0.557 (0.518-0.599) | 0.1999 | 29.0% (20.8%-37.9%) |
| Clean model | 0.562 (0.519-0.607) | 0.2022 | 36.7% (27.2%-46.8%) |
| Leaky model | 0.583 (0.541-0.628) | 0.2028 | 32.2% (23.3%-42.2%) |

Clean minus industry AUC: +0.004 (95% CI -0.026 to +0.035); clean is ahead in 60% of resamples.

Clean minus industry Brier: +0.0023 (95% CI -0.0013 to +0.0061; lower is better). Clean minus industry top-10% exit rate: +7.7% (95% CI -2.8% to +18.8%).

Still active at download: 28% of training companies, 47% of test companies. Younger cohorts have had less time to exit, so part of the lower test exit rate is censoring.

## Rolling-origin backtest (AUC)

| Train through | Test | n | Industry | Clean | Leaky |
|---|---|---|---|---|---|
| 2011 | 2012-2013 | 211 | 0.441 | 0.417 | 0.477 |
| 2012 | 2013-2014 | 227 | 0.584 | 0.548 | 0.469 |
| 2013 | 2014-2015 | 332 | 0.595 | 0.571 | 0.570 |
| 2014 | 2015-2016 | 407 | 0.570 | 0.571 | 0.587 |
| 2015 | 2016-2017 | 438 | 0.560 | 0.525 | 0.558 |
| 2016 | 2017-2018 | 492 | 0.556 | 0.555 | 0.592 |

Mean: industry 0.551, clean 0.531, leaky 0.542. Clean beats industry in 1 of 6 folds.

## Leakage ablation

Keeping the 46 outcome-stating one-liners: AUC 0.553, top feature `word: acquired`. 41 of these rows are in training years, so the leak shows up in the top feature rather than in the test score.
