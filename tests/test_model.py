"""Checks independent of the large source archives."""
import unittest

import numpy as np
from scipy.optimize import check_grad

from audit.history import History, split, year_start
from audit.model import Features, Index, choice_loss, evidence, gate_loss, rank_of, words


def entry(t, sha, subject, linked=""):
    return dict(timestamp=t, sha=sha, subject=subject, path_terms="panel cable", linked_sha=linked)


class MathTest(unittest.TestCase):
    def test_gradient_of_grouped_softmax(self):
        x = np.random.default_rng(2).normal(size=(7, 12, 3))
        self.check_gradient(choice_loss, x, np.arange(7))

    def test_gradient_of_unpenalized_bias(self):
        x = np.c_[np.arange(6)/3., np.ones(6)]
        self.check_gradient(gate_loss, x, np.arange(6) % 2)

    def check_gradient(self, fn, x, y):
        args = x, y, .1
        w = np.linspace(-1, 1, x.shape[-1])
        delta = check_grad(lambda v: fn(v, *args)[0], lambda v: fn(v, *args)[1], w)
        self.assertLess(delta, 1e-6)

    def test_softmax_offset_and_numerical_stability(self):
        x = np.arange(12.).reshape(2, 3, 2)
        a, b = choice_loss(np.ones(2), x, [0, 1], 0)
        aa, bb = choice_loss(np.ones(2), x+10000, [0, 1], 0)
        self.assertAlmostEqual(a, aa)
        np.testing.assert_allclose(b, bb, atol=1e-7)

    def test_rank_ties_and_outside(self):
        scores = np.array([2, 3, 2, 0])
        self.assertEqual([rank_of(scores, i) for i in range(6)], [0, 2, 1, 3, 4, 0])

    def test_gate_sees_distribution_only(self):
        p = np.zeros((10, 6))
        self.assertAlmostEqual(evidence(p, np.ones(10))[0], .5)

    def test_bounded_index_with_unseen_token(self):
        idx = Index([words(x) for x in ["old", "cable", "panel", "cable", "other"]], 2)
        np.testing.assert_allclose(idx.cosine(["cable"], 4, 2), [1., 0.])
        np.testing.assert_allclose(idx.cosine(["panel"], 4, 2), [0., 1.])
        self.assertEqual(idx.idf.get("panel"), None)


class ChronologyTest(unittest.TestCase):
    def test_equal_timestamp_never_enters_panel(self):
        rows = [entry(t, str(i), "drm: panel" if t < 3 else "drm: cable")
                for i, t in enumerate([1, 2, 3, 3, 4])]
        h = History(rows)
        self.assertEqual(h.earlier(3), 2)
        panel = Features(h).panel("drm: cable", 3, 2)
        np.testing.assert_allclose(panel[:, 1], 0.)
        self.assertTrue(np.all(panel[:, 4] > 0))

    def test_future_titles_and_query_patch_do_not_change_test_features(self):
        t = year_start(2022)
        rows = [entry(t-10, "a", "x"), entry(t-1, "b", "panel fix"),
                entry(t, "c", "panel", "b"), entry(t+1, "d", "panel")]
        before = Features(History(rows)).panel("panel", t, 2)
        rows[-1]["subject"] = "future path"
        rows[-2].update(path_terms="private", linked_sha="a")
        after = Features(History(rows)).panel("panel", t, 2)
        np.testing.assert_array_equal(before, after)

    def test_no_target_injection_and_dedup(self):
        t = year_start(2018)
        rows = [entry(t+i, str(i), "base") for i in range(2000)]
        rows += [entry(t+2000, "a", "drm: display", "missing"),
                 entry(t+2001, "b", "drm: cable", "missing"),
                 entry(t+2002, "c", "drm: Revert change", "1"),
                 entry(t+2003, "d", "drm: cable fix", "1999"),
                 entry(t+2004, "e", "DRM cable fix!", "1998")]
        cases, counts = History(rows).cohort()
        self.assertEqual([c.distance for c in cases], [0, 4])
        self.assertEqual(counts["repeated_target"], 1)
        self.assertEqual(counts["repeated_subject"], 1)
        self.assertEqual(counts["explicit_or_empty"], 1)

    def test_year_boundaries(self):
        self.assertEqual([split(year_start(y)) for y in range(2019, 2024)],
                         ["train", "gate", "validation", "test", "test"])


if __name__ == "__main__":
    unittest.main()
