"""Prefactors and power-law predictions in coherent unit systems."""

import math
import random
import unittest

from dimensional import Dimension
from dimensional._log_fit import _fit_log_law
from tests.test_log_fit import DRAG, L, T, drag_trials


def conversion_errors():
    """Compare the same noisy drag fit before and after 64 base unit changes."""
    rng = random.Random(123112)
    names = ("rho", "v", "L", "mu")

    def sample():
        return {k: math.exp(rng.uniform(-3, 3)) for k in names}

    rows = []
    for _ in range(24):
        row = sample()
        reynolds = row["rho"]*row["v"]*row["L"]/row["mu"]
        force = 2.5*row["rho"]*row["v"]**2*row["L"]**2 / reynolds**0.3
        rows.append(dict(row, F=force*math.exp(rng.gauss(0, 0.04))))
    probes = [sample() for _ in range(8)]
    base = _fit_log_law(rows, DRAG, target="F", inputs=names)

    for _ in range(64):
        mass, length, time = (10**rng.uniform(-40, 40) for _ in range(3))
        factors = dict(rho=mass/length**3, v=length/time, L=length,
                       mu=mass/(length*time), F=mass*length/time**2)

        def convert(row):
            return {k: value*factors[k] for k, value in row.items()}

        refit = _fit_log_law(map(convert, rows), DRAG, target="F", inputs=names)
        # Both the original and refitted law should work in the new units.
        expected = [base.predict(x)*factors["F"] for x in probes]
        yield (abs(refit.prefactor/base.prefactor - 1),
               max(abs(float(refit.powers[k] - base.powers[k])) for k in names),
               max(abs(fit.predict(convert(x))/y - 1)
                   for fit in (base, refit) for x, y in zip(probes, expected)))


class PredictionTests(unittest.TestCase):
    def test_noisy_unit_changes(self):
        errors = list(conversion_errors())
        self.assertEqual(len(errors), 64)
        for column in zip(*errors):
            self.assertLess(max(column), 1e-12)

    def test_drag_prefactors_and_new_observations(self):
        point = dict(mu=0.04, L=0.6, rho=800, v=3)
        for fit, powers, log_constant in drag_trials():
            constant = math.exp(log_constant)
            expected = constant * math.prod(point[k]**p for k, p in powers.items())
            self.assertLess(abs(fit.prefactor/constant - 1), 1e-12)
            self.assertLess(abs(fit.predict(point)/expected - 1), 1e-12)
            self.assertAlmostEqual(fit.predict_log(point), math.log(expected))

    def test_fractional_powers_convert_period_to_milliseconds(self):
        fit = _fit_log_law([dict(length=1, g=9.81, period=math.tau/math.sqrt(9.81))],
                           dict(length=L, g=L/T**2, period=T),
                           target="period", inputs=["g", "length"])
        self.assertAlmostEqual(fit.prefactor, math.tau)
        seconds = fit.predict(dict(length=4, g=9.81))
        milliseconds = fit.predict(dict(length=400, g=9.81*100/1000**2))
        self.assertAlmostEqual(milliseconds, 1000*seconds)
        self.assertAlmostEqual(seconds, 2*math.tau/math.sqrt(9.81))

    def test_constant_law_uses_geometric_mean(self):
        fit = _fit_log_law([dict(y=2), dict(y=8)], dict(y=Dimension()),
                           target="y", inputs=[])
        self.assertAlmostEqual(fit.prefactor, 4)
        self.assertAlmostEqual(fit.predict({}), 4)
        self.assertAlmostEqual(fit.predict_log({}), math.log(4))

    def test_only_predictors_are_read_and_validated(self):
        fit = _fit_log_law([dict(x=2, y=6)], dict(x=L, y=L), target="y", inputs=["x"])
        self.assertAlmostEqual(fit.predict(dict(x=4, y=-99, extra=None)), 12)
        for bad in (0, -1, math.nan, math.inf, True, None):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "'x'"):
                fit.predict(dict(x=bad))
        with self.assertRaisesRegex(ValueError, "missing 'x'"):
            fit.predict({})
        with self.assertRaises(TypeError):
            fit.predict([4])

    def test_extreme_prefactors_can_give_finite_predictions(self):
        # C = 1e-410 or 1e410. Neither C nor the corresponding x**2
        # fits in a positive float, but the product is one.
        for x, y, probe in [(1e200, 1e-10, 1e205), (1e-200, 1e10, 1e-205)]:
            fit = _fit_log_law([dict(x=x, y=y)], dict(x=L, y=L**2),
                               target="y", inputs=["x"])
            with self.assertRaisesRegex(OverflowError, "Prefactor"):
                _ = fit.prefactor
            self.assertAlmostEqual(fit.predict(dict(x=probe)), 1, delta=1e-12)

    def test_extreme_predictions_remain_available_as_logs(self):
        fit = _fit_log_law([dict(x=1, y=1)], dict(x=L, y=L**2),
                           target="y", inputs=["x"])
        for x in (1e-300, 1e300):
            self.assertAlmostEqual(fit.predict_log(dict(x=x)), 2*math.log(x))
            with self.assertRaisesRegex(OverflowError, "Prediction"):
                fit.predict(dict(x=x))
