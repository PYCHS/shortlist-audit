"""Run from the project root with python -m unittest discover -s tests."""

import json
import unittest

import numpy as np

from audit.metrics import gate_stats, paired_month_ci, risk_curve, summarize


class RankingTests(unittest.TestCase):
    def test_pool_losses_and_ranking_losses_are_separate(self):
        s = summarize([0, 1, 5, 6], 10)
        self.assertEqual((s["n"], s["in_pool"], s["hits"]), (4, 3, 2))
        self.assertEqual(s["pool_recall"], 0.75)
        self.assertEqual(s["conditional_hit5"], 2 / 3)
        self.assertEqual(s["hit5"], 0.50)
        self.assertEqual(s["hit1"], 0.25)
        self.assertAlmostEqual(s["mrr"], (1 + 1 / 5 + 1 / 6) / 4)
        self.assertEqual(s["random_hit5"], 0.375)

    def test_small_window_caps_random_baseline(self):
        self.assertEqual(summarize([0, 1, 3], 3)["random_hit5"], 2 / 3)

    def test_undefined_ratios_do_not_inflate_performance(self):
        s = summarize([0, 0], 100)
        self.assertIsNone(s["conditional_hit5"])
        self.assertEqual(s["mrr"], 0)
        self.assertEqual(s["hit5"], 0)
        self.assertIsNone(summarize([], 5)["hit5"])

    def test_invalid_rank_or_window(self):
        for r, w in [([-1], 10), ([11], 10), ([1.3], 10), ([0], 0), ([[1]], 1)]:
            with self.assertRaises(ValueError):
                summarize(r, w)


class GateTests(unittest.TestCase):
    def test_retained_hits_and_precision_use_different_denominators(self):
        stats = gate_stats([0, 1, 5, 6, 3], [True, False, True, False, False])
        self.assertEqual(stats, dict(n=5, shown=2, hits=1, coverage=0.4,
                                     precision=0.5, miss_rate=0.5, retained_hits=1 / 3))

    def test_no_lists_shown_or_no_hits(self):
        g = gate_stats([1, 7], [False, False])
        self.assertEqual((g["coverage"], g["retained_hits"]), (0, 0))
        self.assertIsNone(g["precision"])
        self.assertIsNone(g["miss_rate"])
        self.assertIsNone(gate_stats([0], [True])["retained_hits"])
        self.assertIsNone(gate_stats([], [])["coverage"])
        self.assertEqual(risk_curve([], []), [])

    def test_attainable_thresholds_keep_ties_intact(self):
        ranks = np.array([0, 2, 5, 7, 1])
        scores = np.array([0.7, 0.9, 0.3, 0.9, 0.7])
        points = risk_curve(ranks, scores)
        self.assertEqual([p["shown"] for p in points], [2, 4, 5])
        for point, cut in zip(points, [0.9, 0.7, 0.3]):
            stats = gate_stats(ranks, scores >= cut)
            self.assertEqual(point, {key: stats[key] for key in point})
        self.assertEqual(points, risk_curve(ranks[::-1], scores[::-1]))

    def test_reject_misaligned_or_nonfinite_inputs(self):
        with self.assertRaises(ValueError):
            gate_stats([1], [True, False])
        with self.assertRaises(ValueError):
            gate_stats([1], [1])
        with self.assertRaises(ValueError):
            risk_curve([0], [float("nan")])


class BootstrapTests(unittest.TestCase):
    def test_cluster_draws_preserve_case_weights(self):
        # Expand a reference sample directly rather than reducing to group sums.
        months = np.repeat(["2021-12", "2022-01", "2022-02", "2022-03"], [1, 4, 2, 3])
        a = np.arange(10) / 10
        b = np.array([1, 0, 1, 1, 1, 0, 1, 1, 0, 0])
        groups = [(a - b)[months == month] for month in np.unique(months)]
        draws = np.random.default_rng(189).integers(4, size=(1200, 4))
        means = [np.concatenate([groups[i] for i in row]).mean() for row in draws]
        actual = paired_month_ci(a, b, months, reps=1200)
        np.testing.assert_allclose(actual, np.quantile(means, [0.025, 0.975]))

    def test_constant_difference_and_one_month(self):
        self.assertEqual(paired_month_ci([1, 0], [1, 0], ["a", "b"]), [0, 0])
        self.assertEqual(paired_month_ci([1, 0], [0, 0], ["a", "a"]), [0.5, 0.5])

    def test_invalid_bootstrap_input(self):
        for args in [([], [], []), ([1], [0], []), ([1], [np.inf], ["x"])]:
            with self.assertRaises(ValueError):
                paired_month_ci(*args)
        with self.assertRaises(ValueError):
            paired_month_ci([0], [1], ["x"], reps=0)

    def test_json_native_output(self):
        outputs = [
            summarize(np.array([0, 5]), np.int64(5)),
            gate_stats([0], [False]),
            risk_curve([1], [1]),
            paired_month_ci([1], [0], ["2020-01"]),
        ]
        json.dumps(outputs, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
