"""Independent checks for leave-one-experiment-out power-law scoring."""

import math
import random
import unittest
from fractions import Fraction

from dimensional import Dimension
from dimensional._law_candidates import _candidate_laws
from dimensional._law_validation import _grouped_splits, _score_law
from dimensional._log_fit import _fit_log_law


L, T = Dimension(L=1), Dimension(T=1)
DIMS = dict(y=L, x=L, z=L)


def score(rows, groups, powers=None):
    return _score_law(rows, DIMS, target="y", groups=groups,
                      powers={"x": 1} if powers is None else powers)


class GroupedSplitsTests(unittest.TestCase):
    def test_interleaved_groups_split_exhaustively(self):
        labels = ["b", 4, "b", "c", 4, "b"]
        splits = list(_grouped_splits(iter(labels), len(labels)))
        self.assertEqual([group for group, _, _ in splits], ["b", 4, "c"])
        held = []
        for group, train, test in splits:
            self.assertCountEqual(train + test, range(len(labels)))
            self.assertTrue(all(labels[i] != group for i in train))
            self.assertTrue(all(labels[i] == group for i in test))
            held.extend(test)
        self.assertCountEqual(held, range(len(labels)))

    def test_invalid_grouping(self):
        for groups in ([], [1], [2, 2], [1, 2, 3], [1, None], [1, " "],
                       [1, False], [1, math.nan], [1, []]):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                list(_grouped_splits(groups, 2))
        for groups in ("AB", b"AB", {1, 2}, {1: 0, 2: 1}):
            with self.assertRaises(TypeError):
                list(_grouped_splits(groups, 2))


class HeldOutLawTests(unittest.TestCase):
    def test_unequal_groups_closed_form(self):
        # In log base two, group A has ratios 0 and 2, B has 4, C has 6.
        # Their training means are 5, 8/3 and 2. MSEs are 17, 16/9 and 16.
        rows = [dict(x=x, y=x*2**r) for x, r in enumerate((0, 4, 2, 6), 1)]
        result = score(iter(rows), iter(["A", "B", "A", "C"]))
        for fold, a, mse in zip(result.folds, (5, 8/3, 2), (17, 16/9, 16)):
            self.assertAlmostEqual(fold.log_prefactor, a*math.log(2))
            self.assertAlmostEqual(fold.log_rmse, math.sqrt(mse)*math.log(2))
        for p, x, a in zip(result.log_predictions, range(1, 5), (5, 8/3, 5, 2)):
            self.assertAlmostEqual(p, math.log(x) + a*math.log(2))
        self.assertAlmostEqual(result.log_rmse, math.sqrt(313/27)*math.log(2))

    def test_holdout_cannot_influence_its_predictions(self):
        rows = [dict(x=i, y=i*i) for i in range(1, 9)]
        labels = [0, 1, 2, 1, 2, 1, 0, 2]
        original = score(rows, labels)
        for j, fold in enumerate(original.folds):
            modified = [dict(row, y=1e300) if i in fold.held_out else row
                        for i, row in enumerate(rows)]
            other = score(modified, labels)
            self.assertEqual(fold.log_prefactor, other.folds[j].log_prefactor)
            self.assertGreater(other.folds[j].log_rmse, 600)
            for i in fold.held_out:
                self.assertEqual(original.log_predictions[i], other.log_predictions[i])

    def test_fractional_candidate_and_coherent_unit_changes(self):
        dims = dict(period=T, length=L, g=L/T**2)
        law, = _candidate_laws(dims, target="period", inputs=["length", "g"])
        rows = [dict(length=l, g=g, period=math.tau*math.sqrt(l/g))
                for l, g in ((1, 2), (5, 3), (7, 11), (8, 10))]
        for length, time in ((1, 1), (1e80, 1e-60), (1e-80, 1e60)):
            converted = [dict(length=r["length"]*length, g=r["g"]*length/time**2,
                              period=r["period"]*time) for r in rows]
            result = _score_law(converted, dims, target="period", powers=law, groups=[1, 2, 1, 3])
            self.assertLess(result.log_rmse, 1e-12)
            for p, row in zip(result.log_predictions, converted):
                self.assertAlmostEqual(p, math.log(row["period"]), delta=1e-12)

    def test_underdetermined_input_dimensions_keep_candidate_fixed(self):
        # Regressing free powers here would spuriously recover y = z.
        rows = [dict(x=1, z=4**i, y=4**i) for i in range(3)]
        result = score(rows, [1, 2, 3], dict(x=Fraction(1, 2), z=Fraction(1, 2)))
        self.assertAlmostEqual(result.log_rmse, math.sqrt(1.5)*math.log(2))

    def test_seeded_predictions_match_separate_training_fits(self):
        rng = random.Random(1011930)
        for _ in range(16):
            labels = [i for i in range(6) for _ in range(i+1)]
            rng.shuffle(labels)
            rows = [dict(x=math.exp(rng.uniform(-4, 4)), y=math.exp(rng.uniform(-4, 4)))
                    for _ in labels]
            result = score(rows, labels)
            for group in range(6):
                train = [r for r, g in zip(rows, labels) if g != group]
                fit = _fit_log_law(train, DIMS, target="y", inputs=["x"])
                for i, g in enumerate(labels):
                    if g == group:
                        self.assertAlmostEqual(result.log_predictions[i],
                                               fit.predict_log(rows[i]), delta=1e-12)

    def test_constant_and_extreme_predictions(self):
        result = _score_law([dict(y=2), dict(y=8)], dict(y=Dimension()),
                            target="y", powers={}, groups=[1, 0])
        self.assertAlmostEqual(result.log_rmse, math.log(4))
        rows = [dict(x=1e-300, y=1), dict(x=1e300, y=1)]
        result = score(rows, [1, 2])
        self.assertAlmostEqual(result.log_rmse, 600*math.log(10))
        self.assertTrue(all(math.isfinite(v) for v in result.log_predictions))

    def test_invalid_observations_and_candidates_fail_closed(self):
        row = dict(x=1, y=2)
        for name in row:
            for bad in (None, True, 0, -1, math.inf, math.nan):
                with self.subTest(name=name, bad=bad), self.assertRaisesRegex(ValueError, "Row 2"):
                    score([row, dict(row, **{name: bad})], [0, 1])
        with self.assertRaisesRegex(ValueError, "missing"):
            score([row, dict(x=1)], [1, 2])
        for law in ({"y": 1}, {"x": 2}, {"missing": 1}, {}):
            with self.assertRaises(ValueError):
                score([row, row], [1, 2], law)
        with self.assertRaises(TypeError):
            score([row, row], [1, 2], {"x": 1.0})
