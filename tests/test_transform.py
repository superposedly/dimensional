"""Regression and unit-conversion checks for private collapse transforms."""

import math
import random
import unittest

from dimensional import Dimension
from dimensional._axes import _prepare_search, _valid_axes


def transformed(runs, dimensions, scales, x="x", y="y"):
    rows, xs, ys = _prepare_search(runs, dimensions, x=x, y=y, scales=scales)
    return (list(_valid_axes(rows, xs, axis=x, predictor=True)),
            list(_valid_axes(rows, ys, axis=y, predictor=False)))


class TransformationTests(unittest.TestCase):
    dims = dict.fromkeys("xyab", Dimension(L=1))

    def test_reject_only_bad_candidates(self):
        # x/a repeats only in the second experiment. y/a is constant
        # within each experiment, but its two constants are different.
        runs = [[dict(x=t, y=k*a, a=a, b=k) for t, a in zip((3, 1, 2), refs)]
                for k, refs in [(1, (2, 1, 3)), (2, (3, 1, 4))]]
        xs, ys = transformed(runs, self.dims, ["a", "b"])
        self.assertNotIn(dict(x=1, a=-1), [g for g, _ in xs])
        self.assertNotIn(dict(y=1, a=-1), [g for g, _ in ys])
        xv = next(vals for g, vals in xs if g == dict(x=1, b=-1))
        yv = next(vals for g, vals in ys if g == dict(y=1, b=-1))
        self.assertEqual(xv, [[3, 1, 2], [1.5, .5, 1]])
        self.assertEqual(yv, [[2, 1, 3], [3, 1, 4]])

    def test_rejection_survives_changes_of_length_unit(self):
        # x/a and y/a are constant, while x/b and y/b retain variation.
        def accepted(unit):
            runs = [[dict(x=t*unit, y=-2*t*unit, a=t*unit, b=k*unit)
                     for t in (1, 2, 3)] for k in (2, 5)]
            return [[g for g, _ in axes]
                    for axes in transformed(runs, self.dims, ["a", "b"])]

        baseline = accepted(1)
        self.assertEqual([len(groups) for groups in baseline], [6, 6])
        for unit in (1e-90, 0.001, 100, 1e90):
            self.assertEqual(accepted(unit), baseline)

    def test_repeated_and_nearly_repeated_locations(self):
        for delta in (0, 1e-14):
            runs = [[dict(x=t, y=t, a=a) for t, a in [(3, 1), (1, 1), (2, 2+delta)]]]*2
            with self.assertRaisesRegex(ValueError, "transformations for 'x'"):
                transformed(runs, self.dims, ["a"])

    def test_no_response_shape(self):
        for pair in ((0, 0), (5, 5+1e-13), (-2, -2)):
            runs = [[dict(x=t, y=y, a=1) for t, y in enumerate(pair)]]*2
            with self.assertRaisesRegex(ValueError, "transformations for 'y'"):
                transformed(runs, self.dims, ["a"])

    def test_small_signals_and_one_flat_run(self):
        runs = [[dict(x=t, y=k*t, a=1) for t in (-1e-200, 0, 1e-200)]
                for k in (0, 1)]
        xs, ys = transformed(runs, self.dims, ["a"])
        self.assertEqual(ys[0][1][0], [0, 0, 0])
        self.assertEqual(xs[0][1][1], ys[0][1][1])
        for actual, expected in zip(xs[0][1][1], (-1e-200, 0, 1e-200)):
            self.assertTrue(math.isclose(actual, expected, rel_tol=1e-12))

    def test_unrepresentable_values_and_span(self):
        for x, a in ((1e250, 1e-250), (1e-250, 1e250), (1e-300, 1e10), (1e308, 1)):
            runs = [[dict(x=t, y=i, a=a) for i, t in enumerate((-x, x))]]*2
            with self.assertRaisesRegex(ValueError, "transformations for 'x'"):
                transformed(runs, self.dims, ["a"])

    def test_intermediate_overflow(self):
        # The two references are proportional. Neither extreme power
        # fits on its own, but x*b**2/a**3 is finite in both runs.
        runs = [[dict(x=i*k, y=-i*k, a=k, b=k) for i in (0, 1, 2)]
                for k in (1e200, 1e-200)]
        xs, _ = transformed(runs, self.dims, ["a", "b"])
        vals = next(v for g, v in xs if g == dict(x=1, a=-3, b=2))
        for run in vals:
            for i, value in enumerate(run):
                self.assertTrue(math.isclose(value, i, rel_tol=1e-12))

    def test_unit_conversions(self):
        errors = list(conversion_errors())
        self.assertEqual(len(errors), 64 * 9 * 3 * 5)
        self.assertLess(max(errors), 1e-12)


def conversion_errors():
    """Compare every retained candidate with direct products in original units."""
    L, T, M = Dimension(L=1), Dimension(T=1), Dimension(M=1)
    dims = dict(t=T, F=M*L/T**2, m=M, A=L**2, v=L/T, g=L/T**2)
    runs = [[dict(t=t, F=m*(t**2-1), m=m, A=2*m+1, v=3+m, g=9.81)
             for t in (-1, 0, 0.5, 1.5, 3)] for m in (1, 2, 4)]
    refs = ["m", "A", "v", "g"]
    original = transformed(runs, dims, refs, "t", "F")
    rng = random.Random(2712)
    for _ in range(64):
        length, time, mass = (10**rng.uniform(-12, 12) for _ in range(3))
        factors = dict(t=time, F=mass*length/time**2, m=mass,
                       A=length**2, v=length/time, g=length/time**2)
        converted = [[{k: v*factors[k] for k, v in row.items()} for row in run]
                     for run in runs]
        for base, rescaled in zip(original, transformed(converted, dims, refs, "t", "F")):
            if [g for g, _ in base] != [g for g, _ in rescaled]:
                raise AssertionError("Unit change altered the accepted axes")
            for group, values in rescaled:
                for run, series in zip(runs, values):
                    for row, actual in zip(run, series):
                        expected = math.prod(row[k]**float(p) for k, p in group.items())
                        yield abs(actual/expected - 1) if expected else abs(actual)
