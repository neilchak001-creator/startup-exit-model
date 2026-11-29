"""Feature sets. "clean" uses only facts you could have known at founding (as best the
directory allows). "leaky" adds profile-upkeep fields to show how leakage flatters a model."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

STOP = set(
    "a an the for of to and in on with your you is are by from that as at we our its it be or "
    "into via all any more most new".split()
)
LEAKY_FIELDS = ["tag count", "region count", "has former names", "description length", "one-liner length"]


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z0-9\-]+", text.lower()) if w not in STOP and len(w) > 2}


class Featurizer:
    def __init__(self, leaky: bool = False, min_word_count: int = 15):
        self.leaky, self.min_word_count = leaky, min_word_count

    def fit(self, rows: list[dict]) -> "Featurizer":
        counts = Counter(w for r in rows for w in words(r["one_liner"]))
        self.vocab = sorted(w for w, c in counts.items() if c >= self.min_word_count)
        self.levels = sorted({r["industry"] for r in rows})
        self.industries = self.levels[1:]  # first level is the reference
        return self

    def known(self, rows: list[dict]) -> list[dict]:
        """Rows whose industry was seen in training. Others would silently become the
        reference industry, so callers must drop them and say how many."""
        return [r for r in rows if r["industry"] in self.levels]

    @property
    def names(self) -> list[str]:
        n = ["intercept"] + [f"industry: {i}" for i in self.industries] + ["winter batch"]
        n += [f"word: {v}" for v in self.vocab]
        return n + (LEAKY_FIELDS if self.leaky else [])

    def transform(self, rows: list[dict]) -> np.ndarray:
        unseen = sorted({r["industry"] for r in rows} - set(self.levels))
        if unseen:
            raise ValueError(f"industries not seen in training: {unseen}; filter with known() first")
        out = []
        for r in rows:
            w = words(r["one_liner"])
            f = [1.0] + [float(r["industry"] == i) for i in self.industries]
            f += [float(r["batch"].startswith("Winter"))] + [float(v in w) for v in self.vocab]
            if self.leaky:
                f += [len(r.get("tags") or []), len(r.get("regions") or []), float(bool(r.get("former_names"))),
                      len(r.get("long_description") or "") / 100.0, len(r["one_liner"]) / 10.0]
            out.append(f)
        return np.array(out, dtype=float)
