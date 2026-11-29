# Public-data test: do public directory facts predict a startup exit?

**In short.** I trained a small model on public Y Combinator directory facts to see
whether they predict which companies get acquired or go public. They showed no measurable
edge over a one-line rule (each industry's exit rate). The directory text is today's, not
what it said at founding.

**In this project.** On 899 companies from the 2015-2018 batches, the model's AUC was 0.562
against the industry rule's 0.557. The gap, +0.004, has a 95% range of -0.026 to +0.035,
so it could easily be zero or negative.

**How to read it.**
- *AUC*: pick one company that exited and one that didn't. AUC is the chance the model
  scores the exited one higher. 0.5 is a coin flip; 1.0 is perfect.
- *Brier score*: the average squared gap between the forecast probability and what
  happened (1 for an exit, 0 otherwise). Lower is better. Giving every company the same forecast, the
  training years' exit rate of 37.7%, scores 0.2032 here.
- *95% range (confidence interval)*: the companies were re-drawn 2,000 times and the score
  recomputed each time; the range holds the middle 95% of those results. A range that
  includes zero means the data can't tell the difference from no difference.
- *Calibration*: of the companies the model gave about a 40% chance, did about 40% exit?
  Here every group came in lower than forecast.
- *Censoring*: many test companies are still running, so their outcome isn't known yet.
  Counting them as non-exits makes recent batches look worse than they will.

**Why this method.** Training on earlier batches and testing on later ones is how a model
would be used: on companies whose outcomes aren't known yet. Comparing against a rule a
person would actually use, rather than against a coin flip, is the fair test.

**Limits.** One accelerator's launched companies only; small acquihires count as exits;
each company's text is today's version, not its founding one.

## The test and what it showed

I tested this on public data, 1,432 Y Combinator companies from 2006-2018 batches, trained on 2006-2014,
tested on 2015-2018, against a one-line rule a person would use (the industry's exit rate).

Data source: the public `yc-oss/api` repository on GitHub (an unofficial mirror of the Y Combinator
directory), file `companies/all.json`, pinned to commit `f57d4e0ff57388d7c763fecc512c5f7ce12c1e1a`.
`exit_signal/data.py` checks the downloaded file's SHA-256 against the pinned value before any run.

<img src="../results/auc.svg" alt="AUC with 95% intervals: base rate 0.500, industry rate 0.557, clean model 0.562, leaky model 0.583" width="640">

| Model | AUC (95% CI) | Brier, lower is better | Exit rate in top 10% (95% CI) |
|---|---|---|---|
| Same rate for everyone (37.7%, the training years' rate) | 0.500 | 0.2032 | 24.8% |
| Industry rate | 0.557 (0.518-0.599) | 0.1999 | 29.0% (20.8-37.9%) |
| Clean model | 0.562 (0.519-0.607) | 0.2022 | 36.7% (27.2-46.8%) |
| Leaky model (warning only) | 0.583 (0.541-0.628) | 0.2028 | 32.2% (23.3-42.2%) |

**The answer is no better than the industry rule.** Paired against it, the clean model's AUC
gap is +0.004 (95% CI -0.026 to +0.035), its Brier score is slightly worse (+0.0023, CI
-0.0013 to +0.0061), and its top-10% edge (+7.7 points, CI -2.8 to +18.8) isn't established.
Over six rolling cut-off years it averages 0.531 against the rule's 0.551 and wins 1 of 6.
Directory facts showed no measurable signal beyond industry here. This data can't test founder signal,
which is what pre-seed investors say they judge.

What it taught me about leakage:

1. **Run 1's best feature was the word "acquired".** Some one-liners read "Acquired by
   Dropbox", text written after the outcome. I dropped the 46 profiles whose one-liner
   states the outcome (whole-word match, after a looser filter also caught "shuttles" and
   "pre-IPO"). Putting them back brings "acquired" back as the top feature. Most of those
   rows are in training years, so the leak shows in the coefficients, not the test score.
2. **Profile fields that change over time stay out.** Tag counts and description length
   are edited throughout a company's life, so they can't be dated to founding. A model
   using them scored 0.583 on the main split but averaged 0.542 across rolling folds; the
   exclusion rests on timing, not on that score.
3. **Younger companies haven't had time to exit.** Exits fell from 37.7% in the training
   cohorts to 24.8% in the test cohorts, and 47% of test companies are still active against
   28% in training. That right-censoring is a likely main reason probabilities ran 8-14 points high.

<img src="../results/calibration.svg" alt="Predicted exit rate is above actual in every score quintile" width="640">

Details: [model card](model_card.md), [datasheet](datasheet.md),
[full results](../results/exit_signal.md). Scores for the Fall 2026 batch are locked by hash in
[`predictions/`](../predictions/): the named ranking stays private (publishing a ranking of
young companies from a model whose edge isn't established yet wouldn't be fair to them) and gets revealed once
those companies are old enough to judge.

## How the locked predictions will be scored

The scoring plan was written on 2026-11-20, before any outcome of the Fall 2026 batch can
be known, in [`predictions/2026-11-19_fall-2026.plan.json`](../predictions/2026-11-19_fall-2026.plan.json).
The lock file itself is unchanged (the runbook says never to edit a committed lock); the
plan sits beside it and records the lock file's sha256. Writing the plan down first is the
point of pre-registration: "An effective solution is to define the research questions and
analysis plan prior to observing the research outcomes" (Nosek et al. 2018,
[preprint record](https://econpapers.repec.org/RePEc:osf:osfxxx:2dxu5)). Without it, the
reveal could be scored whichever way looked best.

- **When:** `resolution_date` 2034-11-19, eight years after the lock, the age of the
  youngest training cohort when the model was fit. A look at five years (`interim_look`)
  may be reported, labelled interim, with no win or loss called.
- **What counts:** `outcome_definition`: Acquired or Public in the directory is an exit,
  and acquihires count as exits, as in training. `censoring`: a company still Active on
  that date counts as not exited, and the reveal says how many were still Active.
- **Against what:** `baseline`: each industry's exit rate in the training rows, shrunk
  toward the overall rate, with the table of rates written into the plan.
- **Scores, in order:** `scores`: Brier, log loss, AUC, then exit rate in the top tenth.
  Each is reported as model minus baseline with a paired bootstrap 95% interval (2,000
  company resamples, seed 7). Brier and log loss are *strictly proper*: the best expected
  score goes to the forecaster who reports the probability they actually believe. In
  Gneiting and Raftery's words, "strictly proper scoring rules encourage the forecaster to
  make careful assessments and to be honest"
  ([technical report](https://apps.dtic.mil/sti/html/tr/ADA459827/index.html)). Brier is
  also what large forecasting tournaments used: "The official metric was cumulative Brier
  scores" (Tetlock, Mellers and colleagues 2014,
  [paper](https://faculty.wharton.upenn.edu/wp-content/uploads/2015/07/2014---forecasting-tournaments-tools-for-increasing-transparency-and-improving-debate.pdf)).
- **Win rule:** `win_rule`: the model wins only if the whole interval for (model Brier
  minus baseline Brier) is below zero. The other scores are reported and never overturn
  that call.
- **Calibration:** `calibration`: mean forecast against observed exit rate in each fifth,
  for model and baseline, whatever the verdict, since the past-batch test ran high.
- **Code:** `scoring_code`: `python -m exit_signal.reveal score <plan> <private csv>
  <outcomes.json>`. The plan records the sha256 of `exit_signal/reveal.py`, and a test fails
  if that file changes.

Checked on 2026-11-20: the private CSV regenerates byte for byte from committed code on the
pinned data, so its hash matches the lock. The lock's `code_sha` field matches no committed
version of the code; the plan's `reproduction` field records this.

### When the lock was made: time stamps

A hash proves the scores did not change, not when they were made. A git commit date is set
by whoever commits, so it proves nothing alone. Two records the author does not control
can close that gap.

**GitHub's push record (now).** When a commit is pushed, GitHub records on its own servers
the time it received the push. That time is not set by the committer. To read it for the
push that first carried the lock commit `0989749` (run from a clone with `gh` signed in;
replace OWNER/REPO):

```
gh api --paginate "repos/OWNER/REPO/activity?activity_type=push" \
  --jq '.[] | [.timestamp, .ref, .after] | @tsv' > pushes.tsv
# the earliest push whose new head contains the lock commit:
sort pushes.tsv | while IFS=$'\t' read -r ts ref after; do
  git merge-base --is-ancestor 0989749 "$after" 2>/dev/null && { echo "$ts $ref $after"; break; }
done
```

Do the same for the commit that adds the plan. Record the result in the build log. This
was not run on the build machine, and this machine holds no record of when, or whether, the
lock commit was pushed. Limits: the record is GitHub's, not signed for outside checking, and
only people with access to the repository can see it while it is private.

**RFC 3161 time-stamp token (later, from another machine).** A time-stamping authority
signs a hash together with the time it received it: "The TSA's role is to time-stamp a
datum to establish evidence indicating that a datum existed before a particular time"
([RFC 3161](https://rfc-editor.org/rfc/rfc3161)). Anyone with the authority's certificate
can check the token. The build machine's proxy blocks every public time-stamping
authority, so no token was requested. From a machine that can reach one, at the commit
that adds the plan, with `TSA_URL` set to the chosen authority's RFC 3161 address:

```
mkdir -p predictions/timestamps
for f in predictions/2026-11-19_fall-2026.lock.json predictions/2026-11-19_fall-2026.plan.json; do
  b=predictions/timestamps/$(basename "$f")
  openssl ts -query -data "$f" -sha256 -cert -out "$b.tsq"
  curl -sS -H "Content-Type: application/timestamp-query" --data-binary @"$b.tsq" "$TSA_URL" -o "$b.tsr"
  openssl ts -reply -in "$b.tsr" -text          # shows the time and the hash that was signed
done
# check each token against the authority's CA certificate (saved as tsa-ca.pem):
openssl ts -verify -data predictions/2026-11-19_fall-2026.lock.json \
  -in predictions/timestamps/2026-11-19_fall-2026.lock.json.tsr -CAfile tsa-ca.pem
```

Commit the `.tsq` and `.tsr` files, the authority's CA certificate and a one-line note of
which authority signed. The request for the lock file carries its sha256,
`db94c709e06d0495756e98a4cfc14a158459a02c037565126b5d67f3c11e48c6` (the first command was
run offline here to check it). A token proves the files existed at the token's time, not
at the commit's; any date before outcomes are known still does the job.
