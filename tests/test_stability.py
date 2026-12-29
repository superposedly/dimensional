"""Seeded checks for noisy collapse, negative controls and ambiguity."""

import random
import unittest
from copy import deepcopy

from dimensional import Dimension
from dimensional._axes import _prepare_search
from dimensional._stability import _assess_stability, _shuffle_response, _subsets


def noisy_runs(seed=29):
    """Known d/L = 1 + 2*t*V/L plus Gaussian noise with SD 0.04."""
    rng = random.Random(seed)
    runs = []
    for i in range(8):
        size, speed = 2**(i % 4), 2**(i % 3)
        radius = 2**((3*i + 1) % 5)
        runs.append([dict(t=z*size/speed, V=speed, L=size, R=radius,
                          d=size*(1 + 2*z + rng.gauss(0, 0.04)))
                     for z in (k/8 for k in range(9))])
    return runs


def assess(runs, **options):
    length, time = Dimension(L=1), Dimension(T=1)
    dims = dict(t=time, d=length, V=length/time, L=length, R=length)
    prepared = _prepare_search(runs, dims, x="t", y="d", scales=["V", "L", "R"],
                               max_power=1)
    return _assess_stability(*prepared, x="t", y="d", **options)


def simple(rows, **options):
    return _assess_stability(rows, [{"t": 1}], [{"d": 1}], x="t", y="d", **options)


class StabilityTests(unittest.TestCase):
    def test_noisy_scaling_and_shuffled_negative_control(self):
        runs = noisy_runs()
        signal = assess(runs, seed=31, resamples=12)
        self.assertEqual(signal.best.x_group, dict(t=1, V=1, L=-1))
        self.assertEqual(signal.best.y_group, dict(d=1, L=-1))
        self.assertEqual((signal.wins, signal.subsets), (12, 12))
        self.assertLess(signal.best.evaluation.score, 0.03)
        self.assertGreater(min(signal.shuffle_scores), 0.2)
        self.assertFalse(signal.weak)

        # The same axes can win consistently even after destroying the trend.
        control = _shuffle_response(runs, "d", random.Random(123))
        noise = assess(control, seed=31, resamples=12)
        self.assertEqual(noise.stability, 1)
        self.assertGreater(noise.best.evaluation.score, 0.3)
        self.assertTrue(noise.weak)
        self.assertIn("large normalized prediction error", noise.warnings)
        self.assertIn("insufficient separation from shuffled controls", noise.warnings)

    def test_distinct_whole_experiment_subsets(self):
        draws = list(_subsets(8, 12, random.Random(31)))
        self.assertEqual(draws, list(_subsets(8, 12, random.Random(31))))
        self.assertNotEqual(draws, list(_subsets(8, 12, random.Random(32))))
        self.assertEqual(len(set(draws)), 12)
        for indices in draws:
            self.assertEqual(len(indices), 6)
            self.assertEqual(indices, tuple(sorted(set(indices))))
        self.assertEqual(list(_subsets(3, 10, random.Random(1))),
                         [(0, 1), (0, 2), (1, 2)])

    def test_local_seed_and_independent_control_stream(self):
        rows = [[dict(t=i, d=i+j) for i in range(5)] for j in range(8)]
        before, state = deepcopy(rows), random.getstate()
        check = simple(rows, seed=12, resamples=4)
        self.assertEqual(len(check.shuffle_scores), 19)
        self.assertEqual(check, simple(rows, seed=12, resamples=4))
        self.assertEqual(check.shuffle_scores, simple(rows, seed=12).shuffle_scores)
        self.assertNotEqual(check.shuffle_scores, simple(rows, seed=13).shuffle_scores)
        self.assertEqual(random.getstate(), state)
        self.assertEqual(rows, before)

    def test_shuffle_only_raw_responses_within_runs(self):
        runs = noisy_runs()
        shuffled = _shuffle_response(runs, "d", random.Random(9))
        self.assertNotEqual(shuffled, runs)
        for old, new in zip(runs, shuffled):
            self.assertCountEqual([r["d"] for r in old], [r["d"] for r in new])
            for a, b in zip(old, new):
                self.assertEqual({**a, "d": b["d"]}, b)

    def test_each_control_reranks_the_full_search(self):
        rows = [[dict(t=i, d=i+1, s=1+0.1*((j+i) % 3)) for i in range(5)]
                for j in range(5)]
        groups = [{"d": 1}, {"d": 1, "s": -1}]

        def scores(ys):
            return _assess_stability(rows, [{"t": 1}], ys, x="t", y="d").shuffle_scores

        left, right = [scores([group]) for group in groups]
        self.assertTrue(any(a > b for a, b in zip(left, right)))
        self.assertTrue(any(a < b for a, b in zip(left, right)))
        self.assertEqual(scores(groups), tuple(map(min, left, right)))

    def test_equivalent_candidates_are_ambiguous(self):
        rows = [[dict(t=i, d=i, s=1) for i in range(5)] for _ in range(4)]
        check = _assess_stability(rows, [{"t": 1}, {"t": 1, "s": -1}],
                                  [{"d": 1}], x="t", y="d")
        self.assertEqual(check.stability, 0)
        self.assertIn("ambiguous axis selection", check.warnings)
        self.assertIn("unstable axis selection", check.warnings)

    def test_unsupported_subsets_are_counted(self):
        rows = [[dict(t=i, d=i if j == 0 else 0) for i in range(4)]
                for j in range(4)]
        check = simple(rows)
        self.assertEqual((check.subsets, check.wins, check.unsupported), (4, 3, 1))
        self.assertEqual(check.stability, 0.75)
        self.assertTrue(check.weak)

    def test_insufficient_data_or_budget(self):
        rows = [[dict(t=i, d=i) for i in range(5)] for _ in range(4)]
        check = simple(rows[:2])
        self.assertIsNone(check.stability)
        self.assertIn("too few distinct subsets", check.warnings)
        self.assertIn("too few shuffled controls", simple(rows, shuffles=18).warnings)
        for runs in (rows[:1] + [[dict(t=8, d=0), dict(t=9, d=1)]],
                     [[dict(t=i, d=0) for i in range(3)] for _ in range(4)]):
            check = simple(runs)
            self.assertIsNone(check.best)
            self.assertIsNone(check.stability)
            self.assertTrue(check.weak)

    def test_invalid_options(self):
        rows = [[dict(t=i, d=i) for i in range(3)] for _ in range(4)]
        for options in (dict(seed=True), dict(seed=1.2), dict(resamples=0),
                        dict(shuffles=-1), dict(shuffles=True), dict(min_overlap=2)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                simple(rows, **options)
