"""Regression checks for whole-experiment interpolation."""

import math
import random
import unittest

from dimensional import Dimension
from dimensional._axes import _prepare_search, _valid_axes
from dimensional.collapse import _leave_one_out


class LeaveOneOutTests(unittest.TestCase):
    def test_unsorted_transformed_runs(self):
        L, T = Dimension(L=1), Dimension(T=1)
        dims = dict(t=T, d=L, v=L/T, length=L)
        runs = [[dict(t=t, d=t*v, v=v, length=4) for t in times]
                for v, times in [(2, (2, 0)), (4, (0.5, 1, 0, 2))]]
        rows, xs, ys = _prepare_search(runs, dims, x="t", y="d", scales=["v", "length"])
        _, x = next(_valid_axes(rows, xs, axis="t", predictor=True))
        _, y = next(_valid_axes(rows, ys, axis="d", predictor=False))
        self.assertEqual(_leave_one_out(x, y), [[1, 0], [0.5, 1, 0, None]])
        self.assertEqual(x[0], [1, 0])

    def test_hold_out_entire_run(self):
        x = [[0, 1, 2], [0, 2], [0, 1, 2]]
        y = [[4, 8, 12], [2, 6], [0, 0, 0]]
        before = _leave_one_out(x, y)
        self.assertEqual(before, [[1, 2, 3], [2, 6], [3, 6, 9]])
        for i in range(len(x)):
            changed = y.copy()
            changed[i] = [1000 + j for j in range(len(y[i]))]
            self.assertEqual(_leave_one_out(x, changed)[i], before[i])

    def test_equal_weight_for_sparse_and_dense_experiments(self):
        for count in (2, 17, 1001):
            dense = [i/(count - 1) for i in range(count)]
            x = [[0, 0.25, 1], [0, 1], dense]
            y = [[-7, 42, 3], [0, 2], [10 + 2*t for t in dense]]
            self.assertEqual(_leave_one_out(x, y)[0], [5, 5.5, 7])

    def test_interpolate_locally_then_average_only_covering_runs(self):
        x = [[0, 1, 2, 3, 4], [0, 2, 3], [1, 4]]
        y = [[0]*5, [0, 6, 1], [1, 7]]
        self.assertEqual(_leave_one_out(x, y)[0], [0, 2, 4.5, 3, 7])

    def test_no_interpolation_across_gaps_or_isolated_runs(self):
        x = [[0, 1], [3, 4], [0.5, 2, 3.5], [8, 9]]
        y = [[0, 2], [10, 12], [1, 5, 11], [0, 0]]
        predictions = _leave_one_out(x, y)
        self.assertEqual(predictions[2], [1, None, 11])
        self.assertEqual(predictions[3], [None, None])

    def test_closed_endpoints_no_extrapolation_even_one_ulp_outside(self):
        grid = [math.nextafter(1, 0), 1, 2, math.nextafter(2, 3)]
        predictions = _leave_one_out([grid, [1, 2]], [[0]*4, [-3, 7]])
        self.assertEqual(predictions[0], [None, -3, 7, None])

    def test_widely_spaced_knots(self):
        for bounds in ([-1e20, 1.0], [0.0, 1e20]):
            x = [[0.25, 0.5], bounds]
            for actual, expected in zip(_leave_one_out(x, x)[0], x[0]):
                self.assertAlmostEqual(actual, expected, delta=1e-15)

    def test_invalid_pairs(self):
        for x, y in (([[0, 1]], [[1, 2]]),
                     ([[0, 1], [2, 3]], [[1, 2]]),
                     ([[0], [1, 2]], [[1], [2, 3]]),
                     ([[1, 1], [2, 3]], [[1, 2], [2, 3]]),
                     ([[0, 1], [2, 3]], [[1, 2], [1]]),
                     ([[-1e308, 1e308], [2, 3]], [[1, 2], [2, 3]]),
                     ([[0, math.inf], [2, 3]], [[1, 2], [2, 3]]),
                     ([[0, 1], [2, 3]], [[1, 2], [2, math.nan]])):
            with self.subTest(x=x, y=y), self.assertRaises(ValueError):
                _leave_one_out(x, y)

    def test_affine_recovery(self):
        errors = list(affine_errors())
        self.assertEqual(len(errors), 128 * (2 + 7 + 31 + 101))
        self.assertLess(max(errors), 1e-12)


def affine_errors():
    """Compare to the analytic mean of the other lines on unequal grids."""
    rng = random.Random(2810)
    for _ in range(128):
        lines = [(rng.uniform(-5, 5), rng.uniform(-5, 5)) for _ in range(4)]
        xs = [[-1.0, 1.0] + [rng.uniform(-1, 1) for _ in range(n - 2)]
              for n in (2, 7, 31, 101)]
        ys = [[a*t + b for t in grid] for (a, b), grid in zip(lines, xs)]
        for i, predictions in enumerate(_leave_one_out(xs, ys)):
            for t, actual in zip(xs[i], predictions):
                expected = sum(a*t + b for j, (a, b) in enumerate(lines) if j != i)/3
                yield abs(actual - expected)
