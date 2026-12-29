"""Coverage, normalization and ranking checks for automatic collapse."""

import math
import unittest

from dimensional import Dimension
from dimensional._axes import _prepare_search, _valid_axes
from dimensional._ranking import _rank_axes, _score_pair


class ScoreTests(unittest.TestCase):
    def test_exact_offset_and_scale_invariance(self):
        x = [[0, 1, 2], [0, 2]]
        for factor in (1, -1, 1e-200, 1e200):
            y = [[v*factor for v in run] for run in [[0, 1, 2], [1, 3]]]
            result = _score_pair(x, y)
            self.assertAlmostEqual(result.scale / abs(factor), 2)
            self.assertAlmostEqual(result.score, 0.5)
            self.assertEqual(result.penalty, 0)
            for run in result.runs:
                self.assertAlmostEqual(run.nrmse, 0.5)
                self.assertEqual(run.predicted, run.total)

    def test_equal_experiment_weight(self):
        # Two identical lines and one offset by 2. The held-out RMSEs
        # are 1, 1 and 2, respectively. The common response range is 4.
        for n in (2, 101):
            x = [[0, 4], [0, 2, 4], [4*i/(n-1) for i in range(n)]]
            y = [x[0], x[1], [t+2 for t in x[2]]]
            result = _score_pair(x, y)
            self.assertAlmostEqual(result.score, 1/3)
            for run, expected in zip(result.runs, (0.25, 0.25, 0.5)):
                self.assertAlmostEqual(run.nrmse, expected)

    def test_response_scale_includes_uncovered_points(self):
        x = [[0, 1, 2, 3], [1, 2, 3, 4]]
        y = [[-10, 1, 2, 3], [1, 2, 3, 10]]
        result = _score_pair(x, y)
        self.assertEqual(result.scale, 11)
        self.assertEqual(result.error, 0)
        self.assertAlmostEqual(result.penalty, 1/3)
        self.assertAlmostEqual(result.score, 1/3)
        self.assertEqual(result.runs[0].predicted, 3)
        self.assertAlmostEqual(result.runs[0].range_coverage, 2/3)

    def test_dense_samples_in_tiny_overlap(self):
        x = [[0, 99, 99.5, 100], [99, 99.5, 100, 199]]
        result = _score_pair(x, x)
        self.assertEqual(result.error, 0)
        self.assertEqual(result.runs[0].predicted, 3)
        self.assertAlmostEqual(result.penalty, 0.99)
        self.assertEqual(result.score, math.inf)
        self.assertEqual(_rank_axes([({"x": 1}, x)], [({"y": 1}, x)]), [])

    def test_few_samples_in_wide_overlap(self):
        x = [[0, 1, 2, 3, 4, 10], [4, 6, 10]]
        result = _score_pair(x, x)
        first, second = result.runs
        self.assertEqual(first.range_coverage, 0.6)
        self.assertEqual(first.coverage, 1/3)
        self.assertEqual(second.coverage, 1)
        self.assertEqual(result.score, math.inf)
        self.assertAlmostEqual(_score_pair(x, x, min_overlap=1/3).score, 1/3)

    def test_no_comparison_or_only_one_knot(self):
        x = [[0, 1], [0, 1], [3, 4]]
        result = _score_pair(x, x)
        self.assertEqual(result.runs[2].predicted, 0)
        self.assertIsNone(result.runs[2].nrmse)
        self.assertIsNone(result.error)
        self.assertEqual(result.score, math.inf)
        touching = [[0, 1], [1, 2]]
        self.assertEqual(_score_pair(touching, touching).score, math.inf)
        single = [[0, 2], [1, 3]]
        self.assertEqual(_score_pair(single, single).score, math.inf)

    def test_disconnected_clusters(self):
        x = [[0, 1], [0, 1], [3, 4], [3, 4]]
        result = _score_pair(x, x)
        self.assertTrue(all(run.predicted == 2 for run in result.runs))
        self.assertAlmostEqual(result.runs[0].range_coverage, 1/3)
        self.assertEqual(result.score, math.inf)

    def test_extreme_offsets(self):
        x = [[0, 1], [0, 1]]
        y = [[-1.5e308, -0.5e308], [0.5e308, 1.5e308]]
        self.assertAlmostEqual(_score_pair(x, y).score, 2)

    def test_invalid_options_and_flat_responses(self):
        x = [[0, 1], [0, 1]]
        for threshold in (0, True, -0.1, 2, float("nan")):
            with self.assertRaises(ValueError):
                _score_pair(x, x, min_overlap=threshold)
        with self.assertRaises(ValueError):
            _score_pair(x, [[1, 1], [2, 2]])
        for limit in (0, 1.2, True):
            with self.assertRaises(ValueError):
                _rank_axes([], [], limit=limit)


class RankingTests(unittest.TestCase):
    def test_full_support_beats_exact_but_partial_fit(self):
        full = [[0, 1, 2, 3, 4]]*2
        partial = [full[0], [0.5, 1.5, 2.5, 3.5, 4.5]]
        axes = [({"x": 1, "a": -1}, partial), ({"x": 1, "b": -1}, full)]
        ranked = _rank_axes(iter(axes), iter([({"y": 1}, partial)]))
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0].x_group, axes[1][0])
        self.assertAlmostEqual(ranked[0].evaluation.score, 0.125)
        self.assertEqual(ranked[1].evaluation.error, 0)
        self.assertAlmostEqual(ranked[1].evaluation.score, 0.2)

    def test_smaller_absolute_errors_do_not_buy_a_better_rank(self):
        x = [[0, 1], [0, 1]]
        responses = [({"y": 1, "a": -1}, [[0, 1e-8], [1e-8, 2e-8]]),
                     ({"y": 1, "b": -1}, [[0, 100], [10, 110]])]
        first, second = _rank_axes([({"x": 1}, x)], responses)
        self.assertEqual(first.y_group, responses[1][0])
        self.assertAlmostEqual(first.evaluation.score, 0.1)
        self.assertAlmostEqual(second.evaluation.score, 1)

    def test_ties_and_limit(self):
        x = [[0, 1], [0, 1]]
        axes = [({"x": 1, "a": -1, "b": 1}, x), ({"x": 1}, x)]
        ranked = _rank_axes(axes, [({"y": 1}, x)], limit=1)
        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0].x_group, {"x": 1})

    def test_rank_transformed_groups(self):
        length, time = Dimension(L=1), Dimension(T=1)
        dims = dict(t=time, d=length, V=length/time, L=length, R=length)
        runs = [[dict(t=z*size/v, d=(1+2*z)*size, V=v, L=size, R=r)
                 for z in (0, 0.25, 0.5, 0.75, 1)]
                for size, v, r in [(1, 2, 4), (2, 1, 1), (4, 1, 2), (8, 2, 1)]]
        rows, gx, gy = _prepare_search(runs, dims, x="t", y="d", scales=["V", "L", "R"])
        xs = _valid_axes(rows, gx, axis="t", predictor=True)
        ys = _valid_axes(rows, gy, axis="d", predictor=False)
        ranked = _rank_axes(xs, ys)
        self.assertEqual(ranked[0].x_group, dict(t=1, V=1, L=-1))
        self.assertEqual(ranked[0].y_group, dict(d=1, L=-1))
        self.assertLess(ranked[0].evaluation.score, 1e-14)
        self.assertGreater(ranked[1].evaluation.score, 0.5)
