"""Guards on the rules that keep the test honest."""
import unittest

from exit_signal import data
from exit_signal.features import Featurizer


def co(batch, status="Active", one="Payments for clinics", industry="Fintech", **kw):
    return {"batch": batch, "status": status, "one_liner": one, "all_locations": "Somewhere",
            "industry": industry, "tags": [], "regions": [], "former_names": [], **kw}


class TestLeakage(unittest.TestCase):
    def test_outcome_text_is_caught(self):
        for t in ["Photo backup (acquired by Dropbox).", "Carpooling. Shut down in 2013.", "Now part of Acme.",
                  "Givespark was a charity platform", "Analytics. IPO on NASDAQ"]:
            self.assertTrue(data.OUTCOME_TEXT.search(t), t)
        for t in ["Payments for clinics", "Acoustic sensors for factories", "Public transit data",
                  "Autonomous shuttles for campuses", "Robinhood for pre-IPO startups", "Scale new user acquisition",
                  "Talent Acquisition Suite"]:
            self.assertFalse(data.OUTCOME_TEXT.search(t), t)

    def test_cohort_excludes_incomplete_and_outcome_text(self):
        rows = [co("Winter 2010"), co("Summer 2012", one=""), co("Winter 2015", industry="Unspecified"),
                co("Summer 2016", one="Maps. Acquired by Apple."), co("Winter 2021"), co("Summer 2005")]
        g = data.cohort(rows)
        self.assertEqual(len(g["used"]), 1)
        self.assertEqual(len(g["incomplete"]), 2)
        self.assertEqual(len(g["outcome_text"]), 1)

    def test_split_never_trains_on_the_future(self):
        rows = [co(f"Winter {y}") for y in range(2006, 2019)]
        train, test = data.split_by_year(rows, 2014)
        self.assertLess(max(data.batch_year(r["batch"]) for r in train), min(data.batch_year(r["batch"]) for r in test))

    def test_clean_features_ignore_upkeep_fields(self):
        a = co("Winter 2010", tags=["x"] * 9, regions=["y"] * 5, long_description="z" * 900)
        b = co("Winter 2010")
        fz = Featurizer(leaky=False, min_word_count=1).fit([a, b])
        self.assertTrue((fz.transform([a]) == fz.transform([b])).all())

    def test_unseen_industry_is_refused_not_guessed(self):
        fz = Featurizer(min_word_count=1).fit([co("Winter 2010"), co("Winter 2011", industry="B2B")])
        new = co("Winter 2012", industry="Space")
        self.assertEqual(fz.known([new]), [])
        with self.assertRaises(ValueError):
            fz.transform([new])

    def test_target(self):
        self.assertEqual([data.exited(co("Winter 2010", s)) for s in ("Acquired", "Public", "Active", "Inactive")], [1, 1, 0, 0])


if __name__ == "__main__":
    unittest.main()
