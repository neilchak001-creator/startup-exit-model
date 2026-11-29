"""Run every test and write results/exit_signal.json and results/exit_signal.md.

Rules fixed before any test set was scored:
  * cohorts 2006-2018; target = Acquired or Public
  * main split: train on 2006-2014 batches, test on 2015-2018 (the model never sees the future)
  * penalty chosen inside the training years only (fit on all but the last two years, validate on those)
  * baselines: one rate for everyone, and the industry's training-era exit rate
Usage: python -m exit_signal.evaluate [path/to/all.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from . import data
from .features import Featurizer
from .metrics import auc, bootstrap, brier, top_share
from .model import GroupRate, Logistic

GRID = [1, 3, 10, 30, 100, 300]
OUT = Path(__file__).resolve().parent.parent / "results"


def split(rows, last_train_year, last_test_year=None):
    """Year split, keeping only test rows whose industry appears in training (the rest
    would silently fall into the reference industry). Returns train, test, n_dropped."""
    train, test = data.split_by_year(rows, last_train_year, last_test_year)
    seen = {r["industry"] for r in train}
    kept = [r for r in test if r["industry"] in seen]
    return train, kept, len(test) - len(kept)


def y_of(rows):
    return np.array([data.exited(r) for r in rows], dtype=float)


def tune(rows, leaky, last_train_year):
    fit_rows, val_rows, _ = split([r for r in rows if data.batch_year(r["batch"]) <= last_train_year],
                                  last_train_year - 2, last_train_year)
    fz = Featurizer(leaky).fit(fit_rows)
    Xf, Xv = fz.transform(fit_rows), fz.transform(val_rows)
    yf, yv = y_of(fit_rows), y_of(val_rows)
    scores = {lam: auc(yv, Logistic(lam).fit(Xf, yf).predict(Xv)) for lam in GRID}
    return max(scores, key=scores.get)


def fit_predict(train, test, leaky, last_train_year):
    lam = tune(train, leaky, last_train_year)
    fz = Featurizer(leaky).fit(train)
    m = Logistic(lam).fit(fz.transform(train), y_of(train))
    return m.predict(fz.transform(test)), m, fz, lam


def score_all(train, test, last_train_year):
    ytr, yte = y_of(train), y_of(test)
    preds = {
        "Base rate": np.full(len(test), ytr.mean()),
        "Industry rate": GroupRate().fit(train, ytr).predict(test),
    }
    extra = {}
    for name, leaky in (("Clean model", False), ("Leaky model", True)):
        p, m, fz, lam = fit_predict(train, test, leaky, last_train_year)
        preds[name], extra[name] = p, (m, fz, lam)
    return yte, preds, extra


def summarize(yte, preds):
    rows = []
    for name, p in preds.items():
        flat = np.ptp(p) == 0
        rows.append({
            "model": name,
            "auc": 0.5 if flat else round(auc(yte, p), 3),
            "auc_95": [0.5, 0.5] if flat else [round(v, 3) for v in bootstrap(auc, yte, p)[0]],
            "brier": round(brier(yte, p), 4),
            "top10_exit_rate": round(top_share(yte, p), 3),
            "top10_95": [round(v, 3) for v in bootstrap(top_share, yte, p)[0]],
        })
    return rows


def main(path: str | None = None):
    companies, digest = data.load(Path(path) if path else data.RAW)
    groups = data.cohort(companies)
    used = groups["used"]
    res = {
        "source": "github.com/yc-oss/api companies/all.json",
        "sha256": digest,
        "matches_pinned_snapshot": digest == data.PINNED_SHA256,
        "counts": {k: len(v) for k, v in groups.items()},
        "exit_rate": {k: round(float(y_of(v).mean()), 3) for k, v in groups.items()},
    }

    # 1. main out-of-time test
    train, test, dropped = split(used, 2014)
    yte, preds, extra = score_all(train, test, 2014)
    res["main"] = {"train_years": "2006-2014", "test_years": "2015-2018", "n_train": len(train), "n_test": len(test),
                   "exit_rate_train": round(float(y_of(train).mean()), 3), "exit_rate_test": round(float(yte.mean()), 3),
                   "test_rows_dropped_unseen_industry": dropped,
                   "still_active_share": {"train": round(float(np.mean([r["status"] == "Active" for r in train])), 3),
                                          "test": round(float(np.mean([r["status"] == "Active" for r in test])), 3)},
                   "n_words": len(extra["Clean model"][1].vocab),
                   "rows": summarize(yte, preds),
                   "penalty": {k: v[2] for k, v in extra.items()}}
    ci, diffs = bootstrap(lambda y, a, b: auc(y, a) - auc(y, b), yte, preds["Clean model"], preds["Industry rate"])
    res["main"]["clean_minus_industry_auc"] = {"est": round(auc(yte, preds["Clean model"]) - auc(yte, preds["Industry rate"]), 3),
                                               "ci95": [round(v, 3) for v in ci],
                                               "share_of_resamples_clean_better": round(float((diffs > 0).mean()), 3)}
    ci, diffs = bootstrap(lambda y, a, b: brier(y, a) - brier(y, b), yte, preds["Clean model"], preds["Industry rate"])
    res["main"]["clean_minus_industry_brier"] = {"est": round(brier(yte, preds["Clean model"]) - brier(yte, preds["Industry rate"]), 4),
                                                 "ci95": [round(v, 4) for v in ci], "note": "lower Brier is better"}
    ci, diffs = bootstrap(lambda y, a, b: top_share(y, a) - top_share(y, b), yte, preds["Clean model"], preds["Industry rate"])
    res["main"]["clean_minus_industry_top10"] = {"est": round(top_share(yte, preds["Clean model"]) - top_share(yte, preds["Industry rate"]), 3),
                                                 "ci95": [round(v, 3) for v in ci],
                                                 "share_of_resamples_clean_better": round(float((diffs > 0).mean()), 3)}
    b0 = brier(yte, preds["Base rate"])
    res["main"]["brier_skill_vs_base"] = {k: round(1 - brier(yte, p) / b0, 3) for k, p in preds.items()}

    pc = preds["Clean model"]
    q = np.quantile(pc, [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(pc, q)
    res["main"]["calibration"] = [{"quintile": int(b) + 1, "predicted": round(float(pc[bins == b].mean()), 3),
                                   "actual": round(float(yte[bins == b].mean()), 3), "n": int((bins == b).sum())} for b in range(5)]
    gaps = [c["predicted"] - c["actual"] for c in res["main"]["calibration"]]
    res["main"]["calibration_gap_points"] = [round(100 * min(gaps), 1), round(100 * max(gaps), 1)]
    m, fz, _ = extra["Clean model"]
    coefs = sorted(zip(fz.names[1:], m.coef[1:]), key=lambda t: -abs(t[1]))
    res["main"]["top_features"] = [{"feature": n, "std_coef": round(float(c), 3)} for n, c in coefs[:10]]
    m, fz, _ = extra["Leaky model"]
    res["main"]["leaky_fields_coef"] = {n: round(float(c), 3) for n, c in zip(fz.names, m.coef) if n in fz.names[-5:]}

    # 2. ablation: put the outcome-text rows back in (this is what run 1 did)
    with_text = groups["used"] + groups["outcome_text"]
    tr2, te2, _ = split(with_text, 2014)
    p2, m2, fz2, _ = fit_predict(tr2, te2, False, 2014)
    top = max(zip(fz2.names[1:], m2.coef[1:]), key=lambda t: abs(t[1]))
    in_train = sum(data.batch_year(r["batch"]) <= 2014 for r in groups["outcome_text"])
    res["ablation_outcome_text_kept"] = {"auc": round(auc(y_of(te2), p2), 3), "top_feature": top[0],
                                         "top_std_coef": round(float(top[1]), 3), "rows_added": len(groups["outcome_text"]),
                                         "rows_added_in_train_years": in_train,
                                         "note": "most of these rows sit in training years, so the leak shows up as the top "
                                                 "feature, not as a higher test score"}

    # 3. rolling-origin backtest: does the answer hold at other cut-off years?
    folds = []
    for t in range(2011, 2017):
        tr, te, _ = split(used, t, t + 2)
        y, pr, _ = score_all(tr, te, t)
        folds.append({"train_through": t, "test_years": f"{t + 1}-{t + 2}", "n_test": len(te),
                      **{k: round(auc(y, p), 3) for k, p in pr.items() if k != "Base rate"}})
    res["rolling"] = folds
    res["rolling_mean"] = {k: round(float(np.mean([f[k] for f in folds])), 3) for k in ("Industry rate", "Clean model", "Leaky model")}
    res["rolling_clean_beats_industry"] = sum(f["Clean model"] > f["Industry rate"] for f in folds)

    OUT.mkdir(exist_ok=True)
    with open(OUT / "exit_signal.json", "w") as f:
        json.dump(res, f, indent=1)
    (OUT / "exit_signal.md").write_text(report(res))
    print(report(res))
    return res


def report(r):
    m = r["main"]
    lines = ["# Exit-signal results", "",
             f"Data: {r['source']} (sha256 `{r['sha256'][:12]}…`, matches pinned snapshot: {r['matches_pinned_snapshot']}).",
             f"Cohorts 2006-2018: {r['counts']['all']} companies; {r['counts']['used']} used, "
             f"{r['counts']['incomplete']} dropped for missing fields, {r['counts']['outcome_text']} dropped because the one-liner states the outcome.", "",
             f"## Main test: train {m['train_years']} (n={m['n_train']}, {m['exit_rate_train']:.1%} exited), "
             f"test {m['test_years']} (n={m['n_test']}, {m['exit_rate_test']:.1%} exited)", "",
             "| Model | AUC (95% CI) | Brier | Exit rate in top 10% (95% CI) |", "|---|---|---|---|"]
    for row in m["rows"]:
        lines.append(f"| {row['model']} | {row['auc']:.3f} ({row['auc_95'][0]:.3f}-{row['auc_95'][1]:.3f}) | {row['brier']:.4f} | "
                     f"{row['top10_exit_rate']:.1%} ({row['top10_95'][0]:.1%}-{row['top10_95'][1]:.1%}) |")
    d = m["clean_minus_industry_auc"]
    lines += ["", f"Clean minus industry AUC: {d['est']:+.3f} (95% CI {d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}); "
                  f"clean is ahead in {d['share_of_resamples_clean_better']:.0%} of resamples.", "",
              f"Clean minus industry Brier: {m['clean_minus_industry_brier']['est']:+.4f} (95% CI {m['clean_minus_industry_brier']['ci95'][0]:+.4f} to "
              f"{m['clean_minus_industry_brier']['ci95'][1]:+.4f}; lower is better). Clean minus industry top-10% exit rate: "
              f"{m['clean_minus_industry_top10']['est']:+.1%} (95% CI {m['clean_minus_industry_top10']['ci95'][0]:+.1%} to {m['clean_minus_industry_top10']['ci95'][1]:+.1%}).", "",
              f"Still active at download: {m['still_active_share']['train']:.0%} of training companies, {m['still_active_share']['test']:.0%} of test companies. "
              "Younger cohorts have had less time to exit, so part of the lower test exit rate is censoring.", "",
              "## Rolling-origin backtest (AUC)", "", "| Train through | Test | n | Industry | Clean | Leaky |", "|---|---|---|---|---|---|"]
    for f in r["rolling"]:
        lines.append(f"| {f['train_through']} | {f['test_years']} | {f['n_test']} | {f['Industry rate']:.3f} | {f['Clean model']:.3f} | {f['Leaky model']:.3f} |")
    rm = r["rolling_mean"]
    lines += ["", f"Mean: industry {rm['Industry rate']:.3f}, clean {rm['Clean model']:.3f}, leaky {rm['Leaky model']:.3f}. "
                  f"Clean beats industry in {r['rolling_clean_beats_industry']} of {len(r['rolling'])} folds.", "",
              "## Leakage ablation", "",
              f"Keeping the {r['ablation_outcome_text_kept']['rows_added']} outcome-stating one-liners: AUC {r['ablation_outcome_text_kept']['auc']:.3f}, "
              f"top feature `{r['ablation_outcome_text_kept']['top_feature']}`. {r['ablation_outcome_text_kept']['rows_added_in_train_years']} of these rows "
              "are in training years, so the leak shows up in the top feature rather than in the test score.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
