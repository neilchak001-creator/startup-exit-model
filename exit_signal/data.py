"""Load the YC directory snapshot and apply the cohort and leakage rules.

Source: github.com/yc-oss/api, file companies/all.json, an unofficial public mirror of
Y Combinator's company directory (publicly launched companies only). Upstream changes
daily, so `fetch` pulls the file at one fixed upstream commit and every result records the
sha256 of the file it was computed from. The data has no stated license, so this repo does
not redistribute it; the pinned commit makes the download reproducible instead.
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from pathlib import Path

UPSTREAM_COMMIT = "f57d4e0ff57388d7c763fecc512c5f7ce12c1e1a"  # yc-oss/api HEAD on Nov 19 2026
URL = f"https://raw.githubusercontent.com/yc-oss/api/{UPSTREAM_COMMIT}/companies/all.json"
PINNED_SHA256 = "477ba1cf46715c89450e528bb738efe927deeecb74403655625e66deb583dd01"  # Nov 19 2026
RAW = Path(__file__).resolve().parent.parent / "data" / "raw" / "yc_companies.json"

FIRST_COHORT, LAST_COHORT = 2006, 2018  # 2018 batches are 8 years old, so most outcomes resolved

# One-liners that report the outcome ("Acquired by Dropbox", "Shut down in 2013") were
# written after the fact. Found in run 1, when the model's top word was "acquired".
# Whole words only: an earlier, looser pattern also caught "shuttles", "pre-IPO" and
# "user acquisition", which describe the product, not the outcome.
OUTCOME_TEXT = re.compile(
    r"\bacquired\b|\bmerged\b|\bshut down\b|\bdefunct\b|\bnasdaq\b|\bnyse\b|\bnow part of\b|"
    r"\bwas an?\b|\bwound down\b|\bno longer in business\b|\bno longer involved\b|\bformerly\b|"
    r"\bclosed (?:down|its doors)\b",
    re.I,
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(dest: Path = RAW) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "ops-evidence-lab"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        f.write(r.read())
    got = sha256(dest)
    if got != PINNED_SHA256:
        raise RuntimeError(f"downloaded file sha256 {got[:12]} does not match the pinned snapshot")
    return dest


def load(path: Path = RAW) -> tuple[list[dict], str]:
    with open(path) as f:
        return json.load(f), sha256(path)


def batch_year(batch: str) -> int | None:
    try:
        return int(batch.split()[-1])
    except (ValueError, AttributeError, IndexError):
        return None


def exited(company: dict) -> int:
    """Target. Acquired or Public = 1. Active and Inactive = 0."""
    return 1 if company.get("status") in ("Acquired", "Public") else 0


def cohort(companies: list[dict]) -> dict[str, list[dict]]:
    """Split the 2006-2018 cohorts into used rows and the two excluded groups."""
    rows = [c for c in companies if (y := batch_year(c.get("batch"))) and FIRST_COHORT <= y <= LAST_COHORT]
    complete, incomplete, outcome_text = [], [], []
    for c in rows:
        if not (c.get("one_liner") and c.get("all_locations") and c.get("industry") not in (None, "", "Unspecified")):
            incomplete.append(c)  # missing fields correlate with status, so they would leak
        elif OUTCOME_TEXT.search(c["one_liner"]):
            outcome_text.append(c)
        else:
            complete.append(c)
    return {"all": rows, "used": complete, "incomplete": incomplete, "outcome_text": outcome_text}


def split_by_year(rows: list[dict], last_train_year: int, last_test_year: int | None = None):
    train = [r for r in rows if batch_year(r["batch"]) <= last_train_year]
    test = [r for r in rows if last_train_year < batch_year(r["batch"]) <= (last_test_year or 9999)]
    return train, test
