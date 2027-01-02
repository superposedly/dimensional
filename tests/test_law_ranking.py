"""Run python3 -m tests.test_law_ranking for the independent test benchmark."""

import math
import random
import unittest
from fractions import Fraction
from statistics import mean

from dimensional import Dimension
from dimensional._law_candidates import _candidate_laws
from dimensional._law_validation import _rank_laws, _score_law


M, L, T = Dimension(M=1), Dimension(L=1), Dimension(T=1)
HALF = Fraction(1, 2)
CASES = {
    "period": (dict(period=T, length=L, radius=L, g=L/T**2),
               dict(length=HALF, g=-HALF),
               lambda r: math.tau * math.sqrt(r["length"]/r["g"])),
    "drag": (dict(drag=M*L/T**2, rho=M/L**3, v=L/T, d=L, mu=M/L/T),
             dict(rho=1, v=2, d=2),
             lambda r: 0.2 * r["rho"] * r["v"]**2 * r["d"]**2),
    "energy": (dict(energy=M*L**2/T**2, m=M, v=L/T, u=L/T),
               dict(m=1, v=2),
               lambda r: 0.5 * r["m"] * r["v"]**2),
}


def benchmark(target):
    """12 trials per law. Group and row log noise have SDs 0.03 and 0.04."""
    dims, expected, formula = CASES[target]
    inputs = [k for k in dims if k != target]

    def experiment(rng, size):
        shift = rng.gauss(0, 0.03)
        for _ in range(size):
            x = {k: math.exp(rng.uniform(-1, 1)) for k in inputs}
            yield x, formula(x) * math.exp(shift + rng.gauss(0, 0.04))

    for trial in range(12):
        seed = 100 * list(CASES).index(target) + trial
        rng = random.Random(1021230 + seed)
        rows, groups = [], []
        for group in range(6):
            for x, y in experiment(rng, 4 + group):
                rows.append({**x, target: y})
                groups.append(group)
        best, second = _rank_laws(rows, dims, target=target, inputs=inputs,
                                  groups=groups, max_power=2, limit=2)

        # Generate three fresh experiments only after both models are fixed.
        test_rng = random.Random(2021230 + seed)
        test = [pair for _ in range(3) for pair in experiment(test_rng, 8)]

        def error(model):
            return math.sqrt(mean((model.predict_log(x) - math.log(y))**2 for x, y in test))

        yield best.powers == expected, error(best), error(second)


class RankingTests(unittest.TestCase):
    def test_noisy_laws_on_independent_experiments(self):
        for target in CASES:
            with self.subTest(target=target):
                hits, errors, runners = zip(*benchmark(target))
                self.assertEqual(sum(hits), 12)
                self.assertLess(mean(errors), 0.07)
                self.assertLess(mean(errors), mean(runners)/3)

    def test_group_weighting_reverses_in_sample_order(self):
        # For y = C*x the log2 ratios are (0,0,0,0,1,1), for C*z they
        # are (-1,1,-1,1,0,0). In-sample variances favor x (2/9 vs 2/3).
        rows = [dict(x=1, z=z, y=1) for z in (2, 0.5, 2, 0.5)]
        rows += [dict(x=1, z=2, y=2)] * 2
        z, x = _rank_laws(rows, dict.fromkeys("xyz", L), target="y", inputs=["x", "z"],
                          groups=[0, 0, 0, 0, 1, 2], max_terms=1)
        self.assertEqual([z.powers, x.powers], [dict(z=1), dict(x=1)])
        self.assertAlmostEqual(z.validation.log_rmse, math.log(2)/math.sqrt(3))
        self.assertAlmostEqual(x.validation.log_rmse, math.log(2)*math.sqrt(0.76))
        # New predictions use the full selection fit, never a mean of fold fits.
        self.assertAlmostEqual(x.predict({"x": 3, "y": -1}), 3*2**(1/3))

    def test_top_k_matches_exhaustive_scores_from_generators(self):
        dims = dict.fromkeys("xyab", L)
        rows = [dict(x=i, a=2+i%3, b=1+i%2, y=3*i**2*math.exp(0.01*i)/(2+i%3))
                for i in range(1, 13)]
        groups = list(range(4))*3
        laws = _candidate_laws(dims, target="y", inputs=list("xab"), max_power=2)
        reference = [(law, _score_law(rows, dims, target="y", powers=law, groups=groups))
                     for law in laws]
        reference.sort(key=lambda item: item[1].log_rmse)
        self.assertGreater(len(reference), 4)
        self.assertEqual(len({score.log_rmse for _, score in reference[:5]}), 5)
        result = _rank_laws(iter(rows), dims, target="y", inputs=iter("xab"),
                            groups=iter(groups), max_power=2, limit=4)
        self.assertEqual([(r.powers, r.validation) for r in result], reference[:4])
        self.assertEqual(result[0].powers, dict(x=2, a=-1))

    def test_buffered_rows_and_coherent_unit_changes(self):
        def stream(scale):
            row = {}
            for i in (1, 4, 9, 16):
                row.update(x=scale*i, z=scale, y=scale*3*math.sqrt(i))
                yield row

        for scale in (1, 1e-150, 1e150):
            best, = _rank_laws(stream(scale), dict.fromkeys("xyz", L), target="y",
                               inputs=["x", "z"], groups=[1, 2, 1, 2], limit=1)
            self.assertEqual(best.powers, dict(x=HALF, z=HALF))
            self.assertLess(best.validation.log_rmse, 1e-12)
            self.assertAlmostEqual(best.predict(dict(x=25*scale, z=scale))/scale, 15)

    def test_equal_predictions_prefer_sparsity_then_name(self):
        rows = [dict(x=1, z=1, y=2)]*2
        for names in (["z", "x"], ["x", "z"]):
            ranked = _rank_laws(rows, dict.fromkeys("xyz", L), target="y", inputs=names,
                                groups=[1, 2], max_power=1)
            self.assertEqual([r.powers for r in ranked],
                             [dict(x=1), dict(z=1), dict(x=HALF, z=HALF)])
            self.assertTrue(all(r.validation.log_rmse == 0 for r in ranked))

    def test_bounds_and_invalid_observations(self):
        rows = [dict(x=1, y=2, z=1), dict(x=3, y=6, z=0)]
        options = dict(target="y", inputs=["x", "z"], groups=[0, 1])
        dims = dict.fromkeys("xyz", L)
        # Even a perfect first result must not hide invalid later candidates.
        with self.assertRaisesRegex(ValueError, "Row 2"):
            _rank_laws(rows, dims, **options, limit=1)
        for bad in (True, 0, -1, 2.5):
            with self.assertRaisesRegex(ValueError, "limit"):
                _rank_laws(rows, dims, **options, limit=bad)
        with self.assertRaisesRegex(ValueError, "max_trials"):
            _rank_laws(rows, dims, **options, max_trials=1)
        self.assertEqual(_rank_laws(rows, dims, **options, max_terms=0), [])
        with self.assertRaises(TypeError):
            _rank_laws([rows[0]] * 2, dims, **{**options, "groups": {0, 1}})


if __name__ == "__main__":
    for target in CASES:
        hits, errors, runners = zip(*benchmark(target))
        print(f"{target}  recovered {sum(hits)}/{len(hits)}  "
              f"mean test log RMSE {mean(errors):.6f}  worst {max(errors):.6f}  "
              f"runner-up mean {mean(runners):.6f}")
