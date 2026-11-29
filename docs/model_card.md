# Model card: exit signal (clean model)

**What it is.** An L2 logistic regression that scores a YC company's chance of an exit
(acquired or public) from facts about it: industry, winter or summer batch, and the 13
words that appear in at least 15 training one-liners. Numpy only, about forty lines.

**What it is for.** An evaluation exercise: do public directory facts carry signal about
exits once leakage is removed? It is **not** a tool for picking companies. The answer it
gives is no better than a one-line industry rule.

## Evaluation

Rules fixed before scoring: cohorts 2006-2018, train 2006-2014 (n=533), test 2015-2018
(n=899), penalty tuned inside the training years only, 2,000 bootstrap resamples of
companies for every interval, differences bootstrapped as pairs.

| Model | AUC (95% CI) | Brier (lower is better) | Exit rate in top 10% (95% CI) |
|---|---|---|---|
| Same rate for everyone (37.7%, the training years' rate) | 0.500 | 0.2032 | 24.8% |
| Industry rate | 0.557 (0.518-0.599) | 0.1999 | 29.0% (20.8-37.9%) |
| Clean model | 0.562 (0.519-0.607) | 0.2022 | 36.7% (27.2-46.8%) |
| Leaky model | 0.583 (0.541-0.628) | 0.2028 | 32.2% (23.3-42.2%) |

- Clean minus industry AUC: +0.004, 95% CI -0.026 to +0.035. No real difference.
- Clean minus industry Brier: +0.0023, 95% CI -0.0013 to +0.0061. The industry rule is
  slightly better calibrated; the difference is inside the noise.
- Clean minus industry top-10% exit rate: +7.7 points, 95% CI -2.8 to +18.8. Not established.
- Rolling-origin backtest over six cut-off years: mean AUC industry 0.551, clean 0.531,
  leaky 0.542. The clean model beats the industry rule in 1 of 6 folds.
- Calibration: predictions run 8 to 14 points high in every quintile. The test cohorts
  exited less (24.8% vs 37.7%), and much of that is censoring: 47% of test companies are
  still active against 28% of training companies, because they've had less time to exit.
  The gap may also differ by industry, which this test doesn't separate.

## Leakage argument

| Leak | How it would get in | What I did |
|---|---|---|
| Outcome in the text | One-liners like "Acquired by Dropbox" | Dropped 46 profiles whose one-liner states the outcome (whole-word match, so "shuttles" and "pre-IPO" don't count). Putting them back makes "acquired" the top feature. 41 of the 46 sit in training years, so the leak shows up in the coefficients, not the test score. |
| Profile upkeep | Tag counts, description length and extra regions are edited over a company's life | Excluded from the clean model because they can't be dated to founding. Shown separately as the leaky model. Its higher main-split AUC is not proof of leakage on its own (the intervals overlap, and it averages 0.542 in the rolling folds); the exclusion rests on timing. |
| Missing fields | 180 incomplete profiles, which exit at 18.9% vs 29.6% | Dropped, so missingness can't act as a feature |
| Future in training | Random splits mix 2018 into training for 2010 | Split by batch year only; a test enforces it |
| Tuning on the test | Picking the penalty by test AUC | Tuned on the last two training years |
| Unseen categories | A test-year industry with no training rows would silently become the reference | Refused in code; a test enforces it (none occurred here) |

What remains: one-liners and industry labels are today's versions, so a pivoted company
shows its current pitch. Only dated snapshots fix that.

## How this compares to published work

Published startup-outcome models report AUCs around 0.86, but they use funding rounds and
investor names, which are partly outcomes themselves, and some use news without date
filters. With directory facts only (today's text), a weak signal is the expected result.
This data can't say anything about founder quality, which is what pre-seed investors say
they judge.

## Limits

- YC companies only, and only publicly launched ones. Not a random sample of pre-seed startups.
- "Exit" includes small acquihires. It is not a return.
- Status labels are maintained by YC and lag; a few "Inactive" profiles describe an acquisition.
- One data source, one snapshot (Nov 19 2026, pinned to an upstream commit).
