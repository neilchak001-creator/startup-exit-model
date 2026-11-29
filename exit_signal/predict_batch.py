"""Lock scores for a current batch now, so they can be checked honestly years from now.

Commit-then-reveal. The scored file names real, young companies, and this model barely
ranks better than an industry rule, so publishing a named ranking would be unfair to them.
Instead the full CSV stays local (predictions/private/, gitignored) and only its sha256
goes into the repo. When the batch is old enough to judge, the CSV is published and anyone
can check it hashes to the committed value. A commit date is set by the committer, so the
time of the lock rests on records the author does not control (GitHub's push record, an
RFC 3161 token); see docs/yc_exit_test.md. How the reveal is scored is fixed beforehand in
a plan file beside the lock (exit_signal/reveal.py).

Usage: python -m exit_signal.predict_batch "Fall 2026"
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

from . import data
from .evaluate import tune, y_of
from .features import Featurizer
from .model import Logistic

ROOT = Path(__file__).resolve().parent
PRED = ROOT.parent / "predictions"


def code_hash() -> str:
    h = hashlib.sha256()
    for f in sorted(ROOT.glob("*.py")):
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def main(batch: str):
    companies, digest = data.load()
    used = data.cohort(companies)["used"]
    lam = tune(used, False, data.LAST_COHORT)
    fz = Featurizer(False).fit(used)
    m = Logistic(lam).fit(fz.transform(used), y_of(used))
    listed = [c for c in companies if c.get("batch") == batch and c.get("one_liner") and c.get("industry")]
    rows = fz.known(listed)
    scores = m.predict(fz.transform(rows))
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    stem = f"{date.today().isoformat()}_{batch.lower().replace(' ', '-')}"
    private = PRED / "private" / f"{stem}.csv"
    private.parent.mkdir(parents=True, exist_ok=True)
    with open(private, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "company", "batch", "industry", "score", "percentile"])
        for r, i in enumerate(order, 1):
            w.writerow([r, rows[i]["name"], batch, rows[i]["industry"], round(float(scores[i]), 4),
                        round(100 * (1 - (r - 1) / len(order)), 1)])
    manifest = {
        "batch": batch, "locked_on": date.today().isoformat(), "companies_scored": len(rows),
        "companies_skipped_unseen_industry": len(listed) - len(rows),
        "csv_sha256": data.sha256(private), "code_sha": code_hash(), "data_sha256": digest,
        "reveal": "publish predictions/private/" + private.name + " once the batch is old enough to judge",
    }
    with open(PRED / f"{stem}.lock.json", "w") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Fall 2026")
