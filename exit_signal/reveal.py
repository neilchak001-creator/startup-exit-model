"""Score the locked batch predictions once outcomes are known, exactly as pre-registered.

The plan is fixed in predictions/<stem>.plan.json, committed beside the lock and before
any outcome of the batch is known. That file names this module's sha256, so a change to
the scoring code after the fact shows up (tests/test_reveal.py checks it). Everything a
reveal reports is computed here from three inputs: the plan, the private CSV the lock
hashes, and an outcomes file.

Order of scores (the plan's "scores"): Brier first, then log loss, AUC and the exit rate
in the top tenth. Brier and log loss are strictly proper scoring rules: a forecaster gets
the best expected score only by reporting the probability they believe (Gneiting and
Raftery 2007). Brier is the primary score; the others are reported and never overturn it.

    python -m exit_signal.reveal baseline                            print the baseline table (needs `make data`)
    python -m exit_signal.reveal score <plan.json> <predictions.csv> <outcomes.json>

outcomes.json maps each company name to its directory status on the resolution date
("Acquired", "Public", "Active" or "Inactive"); see the plan's outcome rules.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from .metrics import auc, brier, top_share

EXIT = ("Acquired", "Public")
NOT_EXIT = ("Active", "Inactive")
SCORE_ORDER = ("brier", "log_loss", "auc", "top_decile_exit_rate")
LOWER_IS_BETTER = {"brier": True, "log_loss": True, "auc": False, "top_decile_exit_rate": False}


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def log_loss(y: np.ndarray, p: np.ndarray, eps: float) -> float:
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def metric(name: str, y: np.ndarray, p: np.ndarray, eps: float) -> float:
    if name == "brier":
        return brier(y, p)
    if name == "log_loss":
        return log_loss(y, p, eps)
    if name == "auc":
        return auc(y, p)
    if name == "top_decile_exit_rate":
        return top_share(y, p, 0.10)
    raise ValueError(name)


# ---- building the plan (before outcomes) ---------------------------------------------------

def industry_table(k: float = 20.0) -> dict:
    """The baseline: each industry's exit rate in the training rows (all used 2006-2018
    rows, the same rows the locked model was fit on), shrunk toward the overall rate with
    k pseudo-companies, as exit_signal.model.GroupRate does."""
    from . import data
    from .evaluate import y_of
    from .model import GroupRate
    used = data.cohort(data.load()[0])["used"]
    g = GroupRate(k=k).fit(used, y_of(used))
    rates = {ind: round((s[0] + k * g.base) / (s[1] + k), 6) for ind, s in sorted(g.stats.items())}
    return {"k": k, "training_rows": len(used), "training_exit_rate": round(g.base, 6),
            "rates": rates, "unseen_industry_rate": round(g.base, 6)}


# ---- scoring (after outcomes) --------------------------------------------------------------

def read_predictions(path: str | Path) -> list[dict]:
    with open(path, newline="") as f:
        return [{"rank": int(r["rank"]), "company": r["company"], "batch": r["batch"], "industry": r["industry"],
                 "score": float(r["score"])} for r in csv.DictReader(f)]


def join(preds: list[dict], outcomes: dict[str, str], plan: dict) -> tuple[list[dict], dict]:
    """Attach outcomes by exact company name. Unknown statuses and missing names are left
    out and counted, never guessed."""
    tab = plan["baseline"]
    rows, missing, unknown = [], [], []
    for p in preds:
        status = outcomes.get(p["company"])
        if status is None:
            missing.append(p["company"])
            continue
        if status not in EXIT + NOT_EXIT:
            unknown.append(p["company"])
            continue
        rows.append({**p, "status": status, "y": 1.0 if status in EXIT else 0.0,
                     "baseline": tab["rates"].get(p["industry"], tab["unseen_industry_rate"])})
    counts = {"locked": len(preds), "scored": len(rows), "missing_outcome": len(missing),
              "unknown_status": len(unknown), "missing_names": missing, "unknown_names": unknown,
              "by_status": {s: sum(1 for r in rows if r["status"] == s) for s in EXIT + NOT_EXIT}}
    return rows, counts


def paired_intervals(y, model, base, plan: dict) -> dict:
    """Model minus baseline for every score, on the same company resamples. A resample
    with only one outcome class is dropped for every score, so all four share draws."""
    b = plan["bootstrap"]
    eps = plan["log_loss_clip"]
    rng = np.random.default_rng(b["seed"])
    y, model, base = np.asarray(y), np.asarray(model), np.asarray(base)
    diffs = {k: [] for k in SCORE_ORDER}
    for _ in range(b["resamples"]):
        i = rng.integers(0, len(y), len(y))
        if not 0 < y[i].sum() < len(i):
            continue
        for k in SCORE_ORDER:
            diffs[k].append(metric(k, y[i], model[i], eps) - metric(k, y[i], base[i], eps))
    a = (1 - b["level"]) / 2
    return {k: [float(np.percentile(v, 100 * a)), float(np.percentile(v, 100 * (1 - a)))] for k, v in diffs.items()}


def calibration(y, p, groups: int) -> list[dict]:
    """Forecast against outcome by fifth of forecast (ranked high to low, ties kept in the
    locked rank order)."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    order = np.argsort(-p, kind="stable")
    out = []
    for g, idx in enumerate(np.array_split(order, groups), 1):
        out.append({"fifth": g, "n": int(len(idx)), "mean_forecast": round(float(p[idx].mean()), 4),
                    "observed_exit_rate": round(float(y[idx].mean()), 4)})
    return out


def verdict(diff_ci: list[float]) -> str:
    lo, hi = diff_ci
    if hi < 0:
        return "model better (Brier difference interval entirely below zero)"
    if lo > 0:
        return "baseline better (Brier difference interval entirely above zero)"
    return "no measurable difference (Brier difference interval includes zero)"


def score(plan: dict, pred_csv: str | Path, outcomes: dict[str, str]) -> dict:
    got = sha256_file(pred_csv)
    if got != plan["lock"]["csv_sha256"]:
        raise ValueError(f"predictions file sha256 {got[:12]} does not match the lock")
    preds = sorted(read_predictions(pred_csv), key=lambda r: r["rank"])
    rows, counts = join(preds, outcomes, plan)
    y = np.array([r["y"] for r in rows])
    model = np.array([r["score"] for r in rows])
    base = np.array([r["baseline"] for r in rows])
    eps = plan["log_loss_clip"]
    ci = paired_intervals(y, model, base, plan)
    scores = []
    for k in SCORE_ORDER:
        m, b = metric(k, y, model, eps), metric(k, y, base, eps)
        scores.append({"score": k, "lower_is_better": LOWER_IS_BETTER[k], "model": round(m, 4),
                       "baseline": round(b, 4), "model_minus_baseline": round(m - b, 4),
                       "interval": [round(x, 4) for x in ci[k]]})
    return {"counts": counts, "exit_rate": round(float(y.mean()), 4) if len(y) else None,
            "mean_forecast": {"model": round(float(model.mean()), 4), "baseline": round(float(base.mean()), 4)},
            "scores": scores, "primary": "brier", "verdict": verdict(ci["brier"]),
            "calibration": {"model": calibration(y, model, plan["calibration_groups"]),
                            "baseline": calibration(y, base, plan["calibration_groups"])}}


def main(argv: list[str]) -> int:
    if argv == ["baseline"]:
        print(json.dumps(industry_table(), indent=1))
        return 0
    if len(argv) == 4 and argv[0] == "score":
        plan = json.loads(Path(argv[1]).read_text())
        out = score(plan, argv[2], json.loads(Path(argv[3]).read_text()))
        print(json.dumps(out, indent=1))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
