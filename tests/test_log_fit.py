"""Constrained log fits, exact dimensional checks and invalid observations."""

import math
import random
import unittest
from fractions import Fraction
from itertools import permutations

from dimensional import Dimension
from dimensional._log_fit import _fit_log_law


M, L, T = Dimension(M=1), Dimension(L=1), Dimension(T=1)
DRAG = dict(F=M*L/T**2, rho=M/L**3, v=L/T, L=L, mu=M/L/T)


def drag_trials():
    """Generate positive force laws with a variable viscosity exponent."""
    rng = random.Random(123022)
    for _ in range(64):
        beta = rng.uniform(-1, 2)
        powers = dict(rho=1-beta, v=2-beta, L=2-beta, mu=beta)
        constant = rng.uniform(0.25, 4)
        rows = []
        for _ in range(16):
            row = {k: math.exp(rng.uniform(-4, 4)) for k in powers}
            row["F"] = constant * math.prod(row[k]**p for k, p in powers.items())
            rows.append(row)
        names = list(powers)
        rng.shuffle(names)
        fit = _fit_log_law(rows, DRAG, target="F", inputs=names)
        yield fit, powers, math.log(constant)


class LogFitTests(unittest.TestCase):
    def test_drag_recovery(self):
        for fit, expected, intercept in drag_trials():
            powers = fit.powers
            product = Dimension()
            for name, p in powers.items():
                self.assertIsInstance(p, Fraction)
                self.assertAlmostEqual(float(p), expected[name], delta=1e-12)
                product *= DRAG[name]**p
            self.assertEqual(product.exponents, DRAG["F"].exponents)
            self.assertAlmostEqual(fit.log_intercept, intercept, delta=1e-12)
            self.assertLess(fit.least_squares.residual_norm, 1e-12)

    def test_known_log_noise_and_nonzero_center(self):
        # The log noise is orthogonal to both the intercept and log(z/x).
        # A common scale changes with t, but p_x + p_z must equal one.
        rows = [dict(x=t*t, z=t*t*math.exp(t),
                     y=t*t*math.exp(2 - 0.25*t + noise))
                for t, noise in zip((2, 3, 4), (0.1, -0.2, 0.1))]
        for names in permutations(("x", "z")):
            fit = _fit_log_law(iter(rows), dict.fromkeys("xyz", L),
                               target="y", inputs=iter(names))
            self.assertEqual(sum(fit.powers.values()), 1)
            self.assertAlmostEqual(float(fit.powers["z"]), -0.25)
            self.assertAlmostEqual(fit.log_intercept, 2)
            self.assertAlmostEqual(fit.least_squares.residual_norm, math.sqrt(0.06))

    def test_multiple_free_directions(self):
        rows = [dict(a=a, b=b, c=c, y=5*a**0.25*b**-1.5*c**2.25)
                for a, b, c in [(1, 1, 1), (2, 1, 1), (1, 3, 1), (1, 1, 4)]]
        for order in permutations("abc"):
            fit = _fit_log_law(rows, dict.fromkeys("abcy", L), target="y", inputs=order)
            self.assertEqual(fit.least_squares.rank, 3)
            self.assertEqual(sum(fit.powers.values()), 1)
            for key, expected in zip("abc", (0.25, -1.5, 2.25)):
                self.assertAlmostEqual(float(fit.powers[key]), expected)

    def test_fractional_target_constraint_survives_numerical_fit(self):
        dims = dict(y=L**Fraction(1, 3), area=L**2, volume=L**3)
        rows = [dict(y=2*a**(-1/12)*v**(1/6), area=a, volume=v)
                for a, v in [(1, 1), (2, 3), (4, 1), (7, 5)]]
        fit = _fit_log_law(rows, dims, target="y", inputs=["area", "volume"])
        p = fit.powers
        self.assertAlmostEqual(float(p["volume"]), 1/6)
        self.assertEqual(2*p["area"] + 3*p["volume"], Fraction(1, 3))

    def test_fixed_powers_and_no_inputs(self):
        # Neither A**2 nor its reciprocal needs to be representable.
        rows = [dict(A=a, y=1) for a in (1e-300, 1e300)]
        fit = _fit_log_law(rows, dict(A=L, y=L**2), target="y", inputs=["A"])
        self.assertEqual(fit.powers, {"A": 2})
        self.assertAlmostEqual(fit.log_intercept, 0)
        self.assertAlmostEqual(fit.least_squares.residual_norm,
                               math.sqrt(2)*600*math.log(10))
        fit = _fit_log_law([dict(y=2), dict(y=8)], dict(y=Dimension()),
                           target="y", inputs=[])
        self.assertEqual(fit.powers, {})
        self.assertAlmostEqual(fit.log_intercept, math.log(4))

    def test_unidentifiable_ratio_and_insufficient_rows(self):
        # Rounding log(z) and log(x) independently could fake a varying ratio.
        rows = [dict(x=x, z=3*x, y=2*x) for x in (2.0**-1000, 1, 2.0**1000)]
        for data in (rows, rows[:1]):
            with self.assertRaisesRegex(ValueError, "Rank-deficient.*1 of 2"):
                _fit_log_law(data, dict.fromkeys("xyz", L), target="y", inputs=["x", "z"])

    def test_near_collinear_diagnostics_and_cutoff(self):
        rows = [dict(x=math.exp(t), z=math.exp(t+s*1e-7), y=math.exp(2*t+s*1e-7))
                for t in (-1, 1) for s in (-1, 1)]
        dims = dict.fromkeys("xyz", Dimension())
        fit = _fit_log_law(rows, dims, target="y", inputs=["x", "z"])
        self.assertEqual(fit.least_squares.near_collinear_columns(), (1, 2))
        with self.assertRaisesRegex(ValueError, "Rank-deficient"):
            _fit_log_law(rows, dims, target="y", inputs=["x", "z"], rcond=1e-5)

    def test_invalid_measurements_are_never_dropped(self):
        for name in ("x", "y"):
            for bad in (0, -1, -0.0, False, True, math.inf, math.nan, None, "bad", 10**500):
                rows = [dict(x=1, y=2), dict(x=2, y=4), dict(x=3, y=6)]
                rows[1][name] = bad
                with self.subTest(name=name, bad=bad), self.assertRaisesRegex(
                        ValueError, f"Row 2: .*'{name}'"):
                    _fit_log_law(rows, dict(x=L, y=L), target="y", inputs=["x"])

    def test_invalid_schema_and_impossible_dimensions(self):
        dims = dict(x=L, y=L)
        for inputs in (["x", "x"], ["y"], ["unknown"], [""]):
            with self.assertRaises(ValueError):
                _fit_log_law([dict(x=1, y=1)], dims, target="y", inputs=inputs)
        for inputs in ("x", {"x"}):
            with self.assertRaises(TypeError):
                _fit_log_law([dict(x=1, y=1)], dims, target="y", inputs=inputs)
        for rows in ([], [dict(x=1)], [dict(y=1)]):
            with self.assertRaises(ValueError):
                _fit_log_law(rows, dims, target="y", inputs=["x"])
        with self.assertRaises(TypeError):
            _fit_log_law([None], dims, target="y", inputs=["x"])
        with self.assertRaisesRegex(ValueError, "No solution"):
            _fit_log_law([dict(x=1, y=1)], dict(x=L, y=T), target="y", inputs=["x"])
