"""Regression tests for the internal column-pivoted QR solver."""

import math
import random
import unittest

from dimensional._least_squares import _least_squares


class LeastSquaresTests(unittest.TestCase):
    def assertCoefficients(self, result, expected):
        self.assertEqual(len(result.coefficients), len(expected))
        for actual, target in zip(result.coefficients, expected):
            self.assertAlmostEqual(actual, target, places=10)

    def test_exact_fit_with_pivot(self):
        matrix = [[1, 0], [1, 10], [1, 20]]
        rhs = [2, 32, 62]
        fit = _least_squares(matrix, rhs)
        self.assertCoefficients(fit, (2, 3))
        self.assertEqual(fit.rank, 2)
        self.assertEqual(fit.permutation, (1, 0))
        self.assertLess(fit.residual_norm, 1e-12)
        self.assertEqual(matrix, [[1, 0], [1, 10], [1, 20]])
        self.assertEqual(rhs, [2, 32, 62])

    def test_known_orthogonal_residual(self):
        matrix = [[1, -1], [1, 0], [1, 1]]
        # (1, -2, 1) is orthogonal to both columns.
        fit = _least_squares(matrix, [0, 0, 6])
        self.assertCoefficients(fit, (2, 3))
        self.assertAlmostEqual(fit.residual_norm, math.sqrt(6))
        self.assertEqual(fit.rank, 2)

    def test_exact_rank_deficiency(self):
        fit = _least_squares([[1, 2], [2, 4], [3, 6]], [3, 6, 9])
        self.assertCoefficients(fit, (0, 1.5))
        self.assertEqual(fit.rank, 1)
        self.assertLess(fit.residual_norm, 1e-12)

    def test_wide_and_zero_designs(self):
        fit = _least_squares([[1, 0, 2], [0, 1, 0]], [6, 4])
        self.assertEqual(fit.rank, 2)
        self.assertCoefficients(fit, (0, 4, 3))
        for matrix, expected in (([[0, 0], [0, 0]], (0, 0)), ([[], []], ())):
            fit = _least_squares(matrix, [3, 4])
            self.assertCoefficients(fit, expected)
            self.assertEqual(fit.rank, 0)
            self.assertAlmostEqual(fit.residual_norm, 5)
        fit = _least_squares([[1, 2], [2, -1]], [0, 0])
        self.assertCoefficients(fit, (0, 0))
        self.assertEqual(fit.rank, 2)
        self.assertEqual(fit.residual_norm, 0)

    def test_rcond_controls_rank(self):
        matrix = [[1, 0], [0, 1e-8]]
        self.assertEqual(_least_squares(matrix, [1, 1e-8]).rank, 2)
        fit = _least_squares(matrix, [1, 1e-8], rcond=1e-6)
        self.assertEqual(fit.rank, 1)
        self.assertCoefficients(fit, (1, 0))
        self.assertAlmostEqual(fit.residual_norm, 1e-8, places=15)

    def test_uniform_rescaling(self):
        for scale in (1e-200, 1e200, 1e-300, 1e300):
            with self.subTest(scale=scale):
                fit = _least_squares([[scale, 0], [scale, scale], [scale, 2*scale]],
                                     [2*scale, 5*scale, 8*scale])
                self.assertCoefficients(fit, (2, 3))
                self.assertEqual(fit.rank, 2)
                self.assertLess(fit.residual_norm / scale, 1e-12)

    def test_seeded_synthetic_fits(self):
        rng = random.Random(1230)
        for n in range(1, 9):
            for _ in range(12):
                matrix = [[rng.uniform(-1, 1) for _ in range(n)] for _ in range(3*n+4)]
                expected = [rng.uniform(-3, 3) for _ in range(n)]
                rhs = [math.fsum(a*b for a, b in zip(row, expected)) for row in matrix]
                fit = _least_squares(matrix, rhs)
                self.assertEqual(fit.rank, n)
                self.assertCoefficients(fit, expected)
                self.assertLess(fit.residual_norm, 1e-12)

    def test_invalid_inputs(self):
        for matrix, rhs in (([], []), ([[1]], []), ([[1], [1, 2]], [1, 2]),
                            ([[math.nan]], [1]), ([[1]], [math.inf])):
            with self.subTest(matrix=matrix, rhs=rhs):
                with self.assertRaises(ValueError):
                    _least_squares(matrix, rhs)
        for rcond in (-1, 1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                _least_squares([[1]], [1], rcond=rcond)
