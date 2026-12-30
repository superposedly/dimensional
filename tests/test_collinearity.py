"""Regression checks for rank loss and near-collinear design columns."""

import math
import random
import unittest
from itertools import permutations

from dimensional._least_squares import _least_squares


def separation_errors():
    """Compare QR diagnostics with distances to planes via 3D cross products."""
    rng = random.Random(123017)
    for _ in range(128):
        columns = [[rng.uniform(-1, 1) for _ in range(3)] for _ in range(3)]
        fit = _least_squares(list(zip(*columns)), [1, 2, 3])
        for i, separation in enumerate(fit.column_separation):
            a, b, c = columns[i:] + columns[:i]
            normal = (b[1]*c[2] - b[2]*c[1], b[2]*c[0] - b[0]*c[2],
                      b[0]*c[1] - b[1]*c[0])
            distance = abs(math.fsum(x*y for x, y in zip(a, normal))) / math.hypot(*normal)
            yield abs(separation - distance/math.hypot(*a))


class CollinearityTests(unittest.TestCase):
    def test_deficient_designs_report_pivot_choices(self):
        for matrix, rank in [
            ([[1, 2], [2, 4], [3, 6]], 1),
            ([[0, 0], [0, 0]], 0),
            ([[1, 0, 2], [0, 1, 0]], 2),
            ([[1, x, y, 2*x-y] for x in (-1, 1) for y in (-1, 1)], 3),
        ]:
            fit = _least_squares(matrix, [1]*len(matrix))
            self.assertTrue(fit.rank_deficient)
            self.assertEqual(fit.rank, rank)
            self.assertEqual(fit.dropped_columns, fit.permutation[rank:])
            self.assertTrue(all(fit.coefficients[j] == 0 for j in fit.dropped_columns))
            self.assertIsNone(fit.column_separation)
            self.assertIsNone(fit.near_collinear_columns())

    def test_rank_cutoff_and_column_scale(self):
        # Small and orthogonal is different from nearly parallel.
        matrix = [[1e-8, 0], [0, 1]]
        fit = _least_squares(matrix, [1, 1])
        self.assertFalse(fit.rank_deficient)
        self.assertEqual(fit.column_separation, (1, 1))
        self.assertEqual(fit.near_collinear_columns(), ())
        truncated = _least_squares(matrix, [1, 1], rcond=1e-6)
        self.assertEqual(truncated.dropped_columns, (0,))
        self.assertIsNone(truncated.column_separation)
        empty = _least_squares([[], []], [1, 2])
        self.assertFalse(empty.rank_deficient)
        self.assertEqual(empty.column_separation, ())

    def test_nearly_parallel_inputs_amplify_response_noise(self):
        matrix = [[1, 1], [0, 1e-9]]
        base = _least_squares(matrix, [1, 0])
        changed = _least_squares(matrix, [1, 1e-8])
        self.assertEqual(base.rank, 2)
        self.assertEqual(base.near_collinear_columns(), (0, 1))
        self.assertEqual(base.near_collinear_columns(1e-10), ())
        self.assertEqual(base.column_separation, changed.column_separation)
        self.assertAlmostEqual(changed.coefficients[1] - base.coefficients[1], 10)
        self.assertLess(changed.residual_norm, 1e-14)
        self.assertTrue(_least_squares(matrix, [1, 0], rcond=1e-8).rank_deficient)

    def test_joint_dependency_across_pivots_and_scales(self):
        # Centered orthogonal x,y,z. No predictor pair has |correlation|
        # above 0.71, yet the third predictor almost equals x + y.
        d = 1e-6
        rows = [[1, x, y, x+y+d*x*y] for x in (-1, 1) for y in (-1, 1)]
        expected = (1, d/math.hypot(1, d), d/math.hypot(1, d), d/math.hypot(1, 1, d))
        for scale in (1e-200, 1, 1e200):
            for order in permutations(range(4)):
                factors = (1, -0.25, 8, -2)
                matrix = [[scale*factors[j]*row[j] for j in order] for row in rows]
                fit = _least_squares(matrix, [0]*4)
                self.assertEqual(fit.rank, 4)
                self.assertEqual(fit.near_collinear_columns(),
                                 tuple(i for i, j in enumerate(order) if j != 0))
                for actual, j in zip(fit.column_separation, order):
                    self.assertAlmostEqual(actual, expected[j], delta=1e-14)

    def test_offset_requires_intercept(self):
        rows = [[x, x+3] for x in range(-2, 3)]
        self.assertEqual(_least_squares(rows, [0]*5).near_collinear_columns(), ())
        fit = _least_squares([[1, *row] for row in rows], [0]*5)
        self.assertEqual(fit.rank, 2)
        self.assertTrue(fit.rank_deficient)

    def test_invalid_threshold(self):
        fit = _least_squares([[1]], [1])
        for threshold in (0, -1, 1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                fit.near_collinear_columns(threshold)

    def test_independent_geometric_check(self):
        errors = list(separation_errors())
        self.assertEqual(len(errors), 384)
        self.assertLess(max(errors), 1e-13)
