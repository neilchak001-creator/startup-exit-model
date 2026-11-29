"""Export the evaluated clean model (trained on 2006-2014 batches) as plain numbers for the
demo: coefficients, scaling, vocabulary, industry levels and baseline rates. No company
names or rows leave this script, only fitted parameters and the test-score quantiles.

Usage: python -m exit_signal.export   (writes results/model_params.json)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import data
from .evaluate import fit_predict, split, y_of
from .metrics import auc
from .model import GroupRate

OUT = Path(__file__).resolve().parent.parent / "results" / "model_params.json"


def main():
    companies, digest = data.load()
    used = data.cohort(companies)["used"]
    train, test, _ = split(used, 2014)
    p, m, fz, lam = fit_predict(train, test, False, 2014)
    gr = GroupRate().fit(train, y_of(train))
    params = {
        "trained_on": "YC batches 2006-2014", "tested_on": "YC batches 2015-2018", "data_sha256": digest,
        "penalty": lam, "test_auc": round(auc(y_of(test), p), 3),
        "names": fz.names, "coef": [float(c) for c in m.coef],
        "mu": [float(v) for v in m.mu], "sd": [float(v) for v in m.sd],
        "vocab": fz.vocab, "industries": fz.levels, "reference_industry": fz.levels[0],
        "industry_rate": {k: round((s[0] + gr.k * gr.base) / (s[1] + gr.k), 4) for k, s in gr.stats.items()},
        "base_rate_train": round(gr.base, 4),
        "test_score_quantiles": [round(float(q), 4) for q in np.quantile(p, np.linspace(0, 1, 101))],
    }
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(params, f, indent=1)
    print(f"wrote {OUT.relative_to(OUT.parent.parent)} (test AUC {params['test_auc']})")


if __name__ == "__main__":
    main()
