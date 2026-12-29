"""Run python3 -m tests.test_auto_collapse to reproduce the recovery benchmark."""

import math
import random
import unittest
from statistics import mean

from dimensional import (AutoCollapseResult, CollapseResult, CollapseScore,
                         Dimension, RunScore, auto_collapse, data_collapse)


def recovery_trials():
    """Vary both true references, training noise and unequal sampling."""
    length, time = Dimension(L=1), Dimension(T=1)
    dims = dict(t=time, d=length, V=length/time, L=length, R=length)
    for seed in range(12):
        rng = random.Random(1200 + seed)
        horizontal = "LR"[seed % 2]
        vertical = "LR"[(seed // 2) % 2]
        runs = []
        for i in range(8):
            size = 2**(i % 4)
            speed = 2**(i % 3)
            refs = dict(V=speed, L=size, R=size*rng.uniform(0.65, 1.4))
            n = 7 + i % 4
            points = []
            for k in range(n):
                z = k/(n-1) if i < 6 else 0.05 + 0.9*k/(n-1)
                response = 1 + 2*z + 0.5*z*z + rng.gauss(0, 0.04)
                points.append(dict(t=z*refs[horizontal]/speed,
                                   d=response*refs[vertical], **refs))
            runs.append(points)
        fit = auto_collapse(runs[:6], dims, x="t", y="d", scales=["V", "L", "R"],
                            validation=runs[6:], max_power=1, resamples=8, seed=seed)
        recovered = (fit.x_group == {"t": 1, "V": 1, horizontal: -1}
                     and fit.y_group == {"d": 1, vertical: -1})
        yield recovered, fit


def line(size, points=(0, 1, 2, 3, 4), offset=0):
    return [dict(x=t*size, y=(t+offset)*size, L=size) for t in points]


class AutomaticTests(unittest.TestCase):
    dims = dict.fromkeys("xyL", Dimension(L=1))

    def setUp(self):
        self.train = [line(s) for s in (1, 2, 4, 8)]

    def fit(self, held, **options):
        return auto_collapse(self.train, self.dims, x="x", y="y", scales=["L"],
                             validation=held, **options)

    def test_manual_and_automatic_api(self):
        manual = data_collapse(self.train, self.dims, x="x", y="y", scales=["L"])
        fit = auto_collapse((iter(run) for run in self.train), self.dims,
                            x="x", y="y", scales=iter(["L"]),
                            validation=iter([iter(line(16, (3, 2, 1)))]))
        self.assertIsInstance(manual, CollapseResult)
        self.assertEqual(manual.rmse, 0)
        self.assertIsInstance(fit, AutoCollapseResult)
        self.assertIsInstance(fit.training, CollapseScore)
        self.assertIsInstance(fit.validation.runs[0], RunScore)
        self.assertEqual(fit.x_group, manual.x_group)
        self.assertEqual(fit.y_group, manual.y_group)
        self.assertEqual(fit.curves, manual.curves)
        self.assertAlmostEqual(fit.validation.score, 0)
        self.assertEqual(fit.stability, 1)
        self.assertFalse(fit.weak)

    def test_validation_has_no_vote_or_effect_on_scale(self):
        first = line(16, (0, 2, 4), offset=1)
        fit = self.fit([first])
        other = line(32)
        for row in other:
            row["y"] *= 1000
        both = self.fit([first, other])
        self.assertEqual(fit.validation.runs[0], both.validation.runs[0])
        self.assertAlmostEqual(both.validation.runs[0].nrmse, 0.25)
        self.assertEqual(both.validation.scale, 4)
        self.assertEqual(both.training, fit.training)
        self.assertEqual(both.shuffle_scores, fit.shuffle_scores)
        self.assertEqual(both.curves, fit.curves)
        self.assertAlmostEqual(both.validation.error,
                               (0.25 + both.validation.runs[1].nrmse)/2)

    def test_adversarial_holdout_cannot_reselect(self):
        dims = {**self.dims, "R": Dimension(L=1)}
        train = [[dict(row, R=r) for row in run]
                 for r, run in zip((2, 8, 1, 4), self.train)]
        # On the second holdout y/R would agree perfectly instead of y/L.
        for factor in (1, 16):
            held = [[dict(row, R=256, y=row["y"]*factor) for row in line(16)]]
            fit = auto_collapse(train, dims, x="x", y="y", scales=["L", "R"],
                                validation=held, max_power=1)
            self.assertEqual(fit.x_group, {"x": 1, "L": -1})
            self.assertEqual(fit.y_group, {"y": 1, "L": -1})
            self.assertEqual(fit.weak, factor == 16)
            if factor == 16:
                self.assertIn("large normalized validation error", fit.warnings)

    def test_each_training_curve_has_one_vote_where_supported(self):
        self.train = [line(1, (0, 2, 4)), line(2, (2, 2.5, 3, 3.5, 4, 6), offset=2)]
        # At x=1,3,5 the predictions are 1,4,7. Each training interval
        # covers 3/4 of the validation interval. Neither covers it all.
        held = [dict(x=t*4, y=y*4, L=4) for t, y in [(5, 7), (3, 4), (1, 1)]]
        fit = self.fit([held])
        self.assertAlmostEqual(fit.validation.error, 0)
        self.assertAlmostEqual(fit.validation.penalty, 0.25)
        self.assertIsNone(fit.stability)
        self.assertIn("too few distinct subsets", fit.warnings)

    def test_flat_validation_is_scored(self):
        flat = [dict(row, y=0) for row in line(16)]
        fit = self.fit([flat])
        self.assertAlmostEqual(fit.validation.error, math.sqrt(6)/4)
        self.assertTrue(fit.weak)

    def test_partial_support_and_no_extrapolation(self):
        held = [line(16, (-2, 0, 2, 4, 6))]
        fit = self.fit(held)
        run, = fit.validation.runs
        self.assertEqual((run.predicted, run.total), (3, 5))
        self.assertAlmostEqual(run.coverage, 0.5)
        self.assertAlmostEqual(fit.validation.score, 0.5)
        self.assertEqual(self.fit(held, min_overlap=0.6).validation.score, math.inf)
        # The two held-out experiments overlap only with one another.
        disjoint = self.fit([line(16, (6, 8)), line(32, (6, 8))])
        self.assertIsNone(disjoint.validation.error)
        self.assertEqual(disjoint.validation.score, math.inf)
        self.assertIn("unsupported validation score", disjoint.warnings)

    def test_reject_reused_or_invalid_experiments(self):
        copied = [dict(row) for row in reversed(self.train[0])]
        for held in ([], [copied], [line(16, (1,))], [line(16, (0, 0))],
                     [line(0)], [line(16, (0, math.nan))]):
            with self.subTest(held=held), self.assertRaises(ValueError):
                self.fit(held)
        self.train = [line(1, (0, 1)), line(2, (3, 4))]
        with self.assertRaisesRegex(ValueError, "No supported axis pair"):
            self.fit([line(4)])

    def test_noisy_recovery(self):
        for seed, (ok, fit) in enumerate(recovery_trials()):
            with self.subTest(seed=seed):
                self.assertTrue(ok)
                self.assertLess(fit.validation.error, 0.03)
                self.assertEqual(fit.validation.penalty, 0)
                self.assertFalse(fit.weak)


if __name__ == "__main__":
    trials = list(recovery_trials())
    print("Exact axis pairs:", sum(ok for ok, _ in trials), "/", len(trials))
    print("Mean validation NRMSE:", mean(f.validation.error for _, f in trials))
    print("Worst validation NRMSE:", max(f.validation.error for _, f in trials))
    print("Weak evidence:", sum(f.weak for _, f in trials))
