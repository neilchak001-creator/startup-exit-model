"""If the pinned snapshot is present (make data), the committed results must reproduce
exactly, and the committed prediction lock must match the private file when it exists."""
import json
import unittest
from pathlib import Path

from exit_signal import data
from exit_signal.metrics import auc

ROOT = Path(__file__).resolve().parent.parent


@unittest.skipUnless(data.RAW.exists() and data.sha256(data.RAW) == data.PINNED_SHA256,
                     "pinned snapshot not downloaded; run `make data`")
class TestReproduce(unittest.TestCase):
    def test_headline_numbers_reproduce(self):
        from exit_signal.evaluate import score_all, split
        committed = json.loads((ROOT / "results" / "exit_signal.json").read_text())
        companies, _ = data.load()
        used = data.cohort(companies)["used"]
        self.assertEqual(len(used), committed["counts"]["used"])
        train, test, _ = split(used, 2014)
        y, preds, _ = score_all(train, test, 2014)
        for row in committed["main"]["rows"]:
            if row["model"] != "Base rate":
                self.assertEqual(round(auc(y, preds[row["model"]]), 3), row["auc"], row["model"])

    def test_prediction_lock_matches_private_file(self):
        locks = sorted((ROOT / "predictions").glob("*.lock.json"))
        checked = 0
        for lock in locks:
            meta = json.loads(lock.read_text())
            private = ROOT / "predictions" / "private" / lock.name.replace(".lock.json", ".csv")
            if private.exists():
                self.assertEqual(data.sha256(private), meta["csv_sha256"])
                checked += 1
        if checked == 0:
            self.skipTest("no private prediction CSV here (gitignored until reveal); lock not checked")


if __name__ == "__main__":
    unittest.main()
