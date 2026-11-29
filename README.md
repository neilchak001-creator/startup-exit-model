# Startup Exit Model

Can public data predict which Y Combinator startups get acquired or go public? I built a logistic regression model in Python on 1,432 YC companies to find out. It did no better than a one-line rule, each industry's historical exit rate. Along the way I caught a data leak that had inflated early results.

The full write-up, with charts, is on the [project page](https://claude.ai/artifact/M9FSAXmBKU5U7QdrELhwcX).

## The answer

On 899 companies from the 2015-2018 batches, the model's AUC was 0.562 and the industry rule's was 0.557. The gap of +0.004 has a 95% interval of -0.026 to +0.035, so it could easily be zero or negative. Across six rolling backtests the model averaged 0.531 against the rule's 0.551 and beat it in 1 of 6.

| Model | AUC (95% CI) | Brier, lower is better | Exit rate in top 10% (95% CI) |
|---|---|---|---|
| Same rate for everyone (37.7%) | 0.500 | 0.2032 | 24.8% |
| Industry rate | 0.557 (0.518-0.599) | 0.1999 | 29.0% (20.8-37.9%) |
| Clean model | 0.562 (0.519-0.607) | 0.2022 | 36.7% (27.2-46.8%) |
| Leaky model, shown as a warning | 0.583 (0.541-0.628) | 0.2028 | 32.2% (23.3-42.2%) |

Paired against the industry rule, the clean model's Brier score is slightly worse (+0.0023, 95% CI -0.0013 to +0.0061) and its top-10% edge (+7.7 points, 95% CI -2.8 to +18.8) isn't established.

![AUC with 95% intervals](results/auc.svg)

## Data

- Source is the public `yc-oss/api` mirror of the Y Combinator directory, file `companies/all.json`, pinned to upstream commit `f57d4e0`. `exit_signal/data.py` checks the file's SHA-256 before any run.
- Batches 2006-2018 hold 1,658 companies. 180 were dropped for missing fields and 46 because the one-liner states the outcome, which leaves 1,432.
- An exit means Acquired or Public in the directory. 29.6% of the companies used had exited.
- The data isn't redistributed here because the upstream repo states no license. `make data` downloads the pinned file and refuses it if the hash differs.

## Method

- L2-penalized logistic regression fit by Newton's method in NumPy, about forty lines, in `exit_signal/model.py`.
- Features are industry, winter or summer batch, and the 13 words that appear in at least 15 training one-liners.
- Training uses the 2006-2014 batches (533 companies, 37.7% exited) and testing uses 2015-2018 (899 companies, 24.8% exited). Splitting by batch year keeps later companies out of training.
- The penalty is tuned on the last two training years only, never on the test set.
- The baseline is each industry's training exit rate, shrunk toward the overall rate, which is what a person with a spreadsheet would guess.
- Every interval comes from 2,000 bootstrap resamples of companies, and differences between models are resampled as pairs.

## The leak I caught

1. **Outcome written into the text.** In the first run the model's top feature was the word "acquired". Some one-liners read like "Acquired by Dropbox", which was written after the exit. I dropped the 46 profiles whose one-liner states the outcome, using a whole-word match after a looser filter also caught words like "shuttles" and "pre-IPO". Putting them back brings "acquired" back as the top feature.
2. **Fields edited after founding.** A version that also used tag count, region count, former names, description length and one-liner length scored 0.583 on the test split, against 0.562 for the clean model, and averaged 0.542 across rolling folds against 0.531. Those fields are edited throughout a company's life, so they can't be dated to founding. They're out of the clean model on timing grounds. The higher score alone doesn't prove leakage, since the intervals overlap.

## Calibration

The model's forecasts ran 7.6 to 14.2 points high in every fifth of the test set. Test companies exited less often (24.8% against 37.7%), and 47% of them are still active against 28% in training. Younger companies simply haven't had time to exit, which is a likely main reason the forecasts ran high.

![Predicted exit rate against actual by score quintile](results/calibration.svg)

## Limits

- One accelerator, and only its publicly launched companies, so it's not a random sample of startups.
- Small acquihires count as exits. An exit here is not a return.
- Each profile is today's text, not what it said at founding. Only dated snapshots would fix that.
- Directory facts can't measure founders, which is what pre-seed investors say they judge.

## Locked forecasts for the Fall 2026 batch

On 2026-11-19 the model scored the 235 Fall 2026 companies in the directory. The scores are locked by SHA-256 in `predictions/2026-11-19_fall-2026.lock.json`, and the named ranking stays private until those companies are old enough to judge. The scoring plan in `predictions/2026-11-19_fall-2026.plan.json` was written on 2026-11-20, before any outcome could be known. It resolves on 2034-11-19, and the model wins only if the whole 95% interval for its Brier score minus the industry rule's is below zero. A test fails if the scoring code in `exit_signal/reveal.py` changes after the plan.

## Run it

```
make setup
make data
make test
make reproduce
```

Rebuilt from a clean copy on 2026-11-29, every file in `results/` came back byte for byte identical, and all tests passed (two skip because the private forecast file isn't in this repo).

## Files

- `exit_signal/` holds the data loader, features, model, metrics, evaluation, charts, export and reveal scorer.
- `results/` holds the committed numbers and charts.
- `predictions/` holds the forecast lock and the scoring plan.
- `docs/` holds the model card, the datasheet and the full write-up.
- `tests/` checks the metrics, the model, the leakage rules, the reveal plan and that results reproduce.

Copyright 2026 Neil Chakravarti. See `LICENSE`.
