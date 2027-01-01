"""Bounded sparse laws checked against independent enumeration."""

import random
import unittest
from fractions import Fraction
from itertools import permutations, product
from unittest.mock import patch

from dimensional import Dimension
from dimensional._law_candidates import _candidate_laws, _verified_laws


L, T, M = Dimension(L=1), Dimension(T=1), Dimension(M=1)


def motion_oracle():
    """All half-integer powers in [-2, 2] for x = C v^a g^b t^c u^d."""
    for indices in product(range(-4, 5), repeat=4):
        a, b, c, d = indices
        if a + b + d == 2 and c == a + 2*b:
            yield {k: Fraction(n, 2) for k, n in zip("vgtu", indices) if n}


class CandidateVerificationTests(unittest.TestCase):
    def test_merge_all_motion_pivot_orders(self):
        inputs = dict(v=L/T, g=L/T**2, t=T, u=L)
        pool = [
            law for order in permutations(inputs)
            for law in _candidate_laws(dict(x=L, **inputs), target="x", inputs=order,
                                       max_power=2)
        ]
        self.assertEqual(len(pool), 24 * 37)
        unique = list(_verified_laws(L, inputs, iter(pool)))
        self.assertCountEqual(unique, list(motion_oracle()))
        self.assertEqual(unique, pool[:37])
        self.assertEqual(list(_verified_laws(L, inputs, unique)), unique)

    def test_exact_identity_and_input_order(self):
        inputs = dict(b=L, a=L, c=L)
        close = 1 + Fraction(1, 10**60)
        self.assertEqual(float(close), 1.0)
        first = dict(a=1, c=0, b=-1)
        laws = [first, dict(b=-1, a=Fraction(2, 2)), {}, dict(c=0),
                dict(a=close, b=-close), dict(a=-1, b=1), dict(a=2, b=-2),
                dict(c=1, b=-1)]
        result = list(_verified_laws(Dimension(), inputs, laws))
        self.assertEqual(result, [dict(b=-1, a=1), {}, *laws[4:]])
        self.assertEqual(list(result[0]), ["b", "a"])
        self.assertTrue(all(isinstance(p, Fraction) for p in result[0].values()))
        self.assertEqual(first, dict(a=1, c=0, b=-1))

    def test_exact_mismatch_on_each_base_dimension(self):
        for axis in ("M", "L", "T", "theta", "I", "N", "J"):
            dim = Dimension(**{axis: 1})
            bad = 1 + Fraction(1, 10**60)
            with self.subTest(axis=axis), self.assertRaisesRegex(ValueError, "target dimension"):
                list(_verified_laws(dim, {"x": dim}, [{"x": 1}, {"x": bad}]))

    def test_validate_before_removing_zeros_or_duplicates(self):
        for bad in (True, 1.0, 0.0, "1", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                list(_verified_laws(L, {"x": L}, [{"x": 1}, {"x": bad}]))
        with self.assertRaisesRegex(ValueError, "Unknown candidate input"):
            list(_verified_laws(L, {"x": L}, [{"x": 1}, {"x": 1, "y": 0}]))

    def test_generation_checks_products_independently(self):
        def search(products):
            with patch("dimensional._law_candidates._bounded_products", return_value=products):
                return _candidate_laws(dict(y=L, a=L, b=T), target="y", inputs=["a", "b"])

        self.assertEqual(search([dict(a=1, b=0), dict(a=1)]), [dict(a=1)])
        for bad in ({}, dict(b=1), dict(a=1, b=1), dict(a=-1)):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "target dimension"):
                search([dict(a=1), bad])


class CandidateLawTests(unittest.TestCase):
    def test_motion_grid_across_pivot_orders(self):
        dims = dict(x=L, v=L/T, g=L/T**2, t=T, u=L)
        expected = list(motion_oracle())
        for order in permutations("vgtu"):
            for size in range(5):
                laws = _candidate_laws(dims, target="x", inputs=iter(order),
                                       max_terms=size, max_power=2, max_denominator=2,
                                       max_trials=81)
                self.assertCountEqual(laws, [p for p in expected if len(p) <= size])
                self.assertEqual(list(map(len, laws)), sorted(map(len, laws)))
                for law in laws:
                    self.assertEqual(list(law), [k for k in order if k in law])
                    self.assertTrue(all(isinstance(p, Fraction) and p for p in law.values()))

    def test_seeded_fractional_targets(self):
        # In sixths, this is every allowed power for |p| <= 1 and
        # denominator <= 3. Use integer arithmetic for the brute-force check.
        rng = random.Random(123117)
        grid = (-6, -4, -3, -2, 0, 2, 3, 4, 6)
        for _ in range(64):
            lengths = [rng.randint(-3, 3) for _ in "abc"]
            times = [rng.randint(-3, 3) for _ in "abc"]

            def units(p):
                return tuple(sum(a*b for a, b in zip(axis, p)) for axis in (lengths, times))

            target = units([rng.choice(grid) for _ in "abc"])
            dims = {k: Dimension(L=l, T=t) for k, l, t in zip("abc", lengths, times)}
            dims["y"] = Dimension(L=Fraction(target[0], 6), T=Fraction(target[1], 6))
            laws = _candidate_laws(dims, target="y", inputs=list("abc"),
                                   max_power=1, max_denominator=3)
            actual = [tuple(6*law.get(k, 0) for k in "abc") for law in laws]
            expected = [p for p in product(grid, repeat=3) if units(p) == target]
            self.assertCountEqual(actual, expected)

    def test_drag_cancellation_changes_support(self):
        dims = dict(F=M*L/T**2, rho=M/L**3, v=L/T, L=L, mu=M/L/T)
        names = ("rho", "v", "L", "mu")
        laws = _candidate_laws(dims, target="F", inputs=names, max_terms=3)
        self.assertEqual(laws, [dict(rho=-1, mu=2), dict(rho=1, v=2, L=2),
                                dict(v=1, L=1, mu=1)])
        bounded = _candidate_laws(dims, target="F", inputs=names, max_terms=3, max_power=1)
        self.assertEqual(bounded, [dict(v=1, L=1, mu=1)])

    def test_pivot_denominator_and_magnitude_bounds(self):
        dims = dict(length=L, volume=L**3)

        def search(target, name, **bounds):
            return _candidate_laws(dims, target=target, inputs=[name], **bounds)

        self.assertEqual(search("length", "volume", max_denominator=2), [])
        self.assertEqual(search("length", "volume", max_denominator=3),
                         [{"volume": Fraction(1, 3)}])
        self.assertEqual(search("volume", "length", max_power=2), [])
        self.assertEqual(search("volume", "length", max_power=3, max_trials=1),
                         [{"length": 3}])

    def test_dimensionless_products_and_empty_support(self):
        dims = dict(r=Dimension(), a=L, b=L)
        self.assertEqual(_candidate_laws(dims, target="r", inputs=[]), [{}])
        self.assertEqual(_candidate_laws(dims, target="r", inputs=["a", "b"],
                                         max_terms=0, max_trials=1), [{}])
        laws = _candidate_laws(dims, target="r", inputs=["a", "b"],
                               max_terms=2, max_power=1, max_denominator=3)
        values = (1, Fraction(1, 2), Fraction(1, 3), Fraction(2, 3))
        expected = [dict(a=-p, b=p) for v in values for p in (v, -v)]
        self.assertEqual(laws, [{}, *expected])

    def test_work_budget_counts_assignments_before_filtering(self):
        # Three free inputs and four nonzero choices. A two-term search
        # takes 1 + 3*4 + 3*4**2 = 61 trials, even if pivots rule some out.
        for dim in (Dimension(), L):
            dims = dict.fromkeys("yabc", dim)
            if not dim.is_dimensionless():
                dims["pivot"] = L
            names = tuple(k for k in dims if k != "y")
            options = dict(target="y", inputs=names, max_terms=2, max_power=1)
            with self.assertRaisesRegex(ValueError, "max_trials"):
                _candidate_laws(dims, **options, max_trials=60)
            laws = _candidate_laws(dims, **options, max_trials=61)
            self.assertTrue(laws)
            if dim.is_dimensionless():
                self.assertEqual(len(laws), 61)
        for bounds in (dict(max_power=10**30), dict(max_denominator=10**30)):
            with self.assertRaisesRegex(ValueError, "max_trials"):
                _candidate_laws(dict(x=L, a=L, b=L), target="x", inputs=["a", "b"],
                                max_trials=8, **bounds)

    def test_invalid_bounds_and_schema(self):
        def search(**changes):
            options = dict(dimensions=dict(y=L, x=L), target="y", inputs=["x"])
            return _candidate_laws(**{**options, **changes})

        for name in ("max_terms", "max_power", "max_denominator", "max_trials"):
            for bad in (-1, True, 1.5, None):
                with self.subTest(name=name, bad=bad), self.assertRaises(ValueError):
                    search(**{name: bad})
            if name != "max_terms":
                with self.assertRaises(ValueError):
                    search(**{name: 0})
        for names in (["y"], ["x", "x"], [""], ["missing"]):
            with self.assertRaises(ValueError):
                search(inputs=names)
        for names in ("x", {"x"}):
            with self.assertRaises(TypeError):
                search(inputs=names)
        with self.assertRaisesRegex(ValueError, "No solution"):
            search(dimensions=dict(y=T, x=L))
        with self.assertRaises(TypeError):
            search(dimensions=dict(y=L, x=1))
