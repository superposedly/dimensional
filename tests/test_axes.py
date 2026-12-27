import unittest
from fractions import Fraction
from itertools import permutations

from dimensional import Dimension
from dimensional._axes import _candidate_axes, _prepare_search


class AxisTests(unittest.TestCase):
    lengths = dict.fromkeys("abc", Dimension(L=1))

    def test_ratio_outside_basis(self):
        axes = _candidate_axes(self.lengths, max_terms=2)
        self.assertEqual(len(axes), 3)
        self.assertIn({"b": 1, "c": -1}, axes)
        self.assertEqual(len(_candidate_axes(self.lengths, max_groups=1)), 2)

    def test_primitive_powers(self):
        self.assertEqual(len(_candidate_axes(self.lengths, max_power=1)), 4)
        axes = _candidate_axes(self.lengths)
        self.assertEqual(len(axes), 8)
        self.assertIn({"a": 1, "b": -2, "c": 1}, axes)
        for axis in axes:
            self.assertEqual(sum(axis.values()), 0)
            self.assertGreater(next(iter(axis.values())), 0)

    def test_mixed_dimensions(self):
        L, T = Dimension(L=1), Dimension(T=1)
        dims = dict(L=L, t=T, v=L/T, a=L/T**2)
        for axis in _candidate_axes(dims):
            result = Dimension()
            for name, exponent in axis.items():
                result *= dims[name]**exponent
            self.assertTrue(result.is_dimensionless())
        self.assertEqual(_candidate_axes(dict(L=L, t=T)), [])

    def test_bounds(self):
        for value in (0, -1, True, 1.5, 100000):
            with self.assertRaises(ValueError):
                _candidate_axes(self.lengths, max_power=value)


class SearchInputTests(unittest.TestCase):
    L, T = Dimension(L=1), Dimension(T=1)

    def setUp(self):
        self.dims = dict(y=self.L, x=self.T, v=self.L/self.T, a=self.L,
                         y_copy=self.L)
        self.runs = [[dict(x=t, y=-v*t, v=v, a=4, y_copy=-v*t)
                      for t in (0, 1)] for v in (2, 3)]

    def prepare(self, **changes):
        options = dict(runs=self.runs, dimensions=self.dims,
                       x="x", y="y", scales=["v", "a"])
        return _prepare_search(**{**options, **changes})

    def test_response_first_and_single_pass_inputs(self):
        runs, xs, ys = self.prepare(runs=(iter(run) for run in self.runs),
                                    scales=iter(["v", "a"]), max_groups=1)
        self.assertEqual(xs, [dict(x=1, v=1, a=-1)])
        self.assertEqual(ys, [dict(y=1, a=-1)])
        self.assertEqual(runs[0][0], dict(x=0, y=0, v=2, a=4))
        self.assertEqual(runs[1][1]["y"], -3)
        self.assertIn("y_copy", self.runs[0][0])
        self.runs[0][1]["y"] = 125
        self.assertEqual(runs[0][1]["y"], -2)
        self.assertEqual(self.prepare()[1], xs)

    def test_dependent_references(self):
        # All lengths, so any ratio (including x/y) would pass a units check.
        dims = dict.fromkeys("yxabcd", self.L)
        runs = [[dict(x=t, y=t+1, a=2, b=3, c=4, d=5) for t in (1, 2)]
                for _ in range(2)]
        for refs in permutations("abcd"):
            _, xs, ys = self.prepare(dimensions=dims, runs=runs, scales=refs)
            for axis, groups in (("x", xs), ("y", ys)):
                self.assertEqual(len(groups), 19)
                self.assertEqual(len({frozenset(g.items()) for g in groups}), len(groups))
                for g in groups:
                    self.assertEqual(g[axis], 1)
                    self.assertLessEqual(g.keys(), set(refs) | {axis})
                    self.assertEqual(sum(g.values()), 0)

    def test_fractional_powers_and_dimensionless_axes(self):
        dims = dict(x=self.L, y=self.L, a=self.L**2)
        _, xs, ys = self.prepare(dimensions=dims, scales=["a"])
        self.assertEqual(xs, [dict(x=1, a=Fraction(-1, 2))])
        self.assertEqual(ys, [dict(y=1, a=Fraction(-1, 2))])
        _, xs, ys = self.prepare(dimensions=dict.fromkeys("xy", Dimension()), scales=[])
        self.assertEqual((xs, ys), ([{"x": 1}], [{"y": 1}]))

    def test_invalid_search(self):
        for changes in (dict(scales=["y"]), dict(scales=["x"]), dict(y="x"),
                        dict(scales=["a", "a"]), dict(scales=["missing"]),
                        dict(x=" "), dict(y="missing"), dict(scales=["v"]),
                        dict(max_groups=0), dict(max_terms=2), dict(max_power=True),
                        dict(dimensions=dict(x=self.L, y=self.T, a=self.L), scales=["a"])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.prepare(**changes)
        for changes in (dict(scales="va"), dict(scales={"v", "a"}),
                        dict(dimensions={**self.dims, "y": 1})):
            with self.subTest(changes=changes), self.assertRaises(TypeError):
                self.prepare(**changes)

    def test_invalid_rows(self):
        for runs in ([], self.runs[:1], [self.runs[0], []], [self.runs[0], [{}]]):
            with self.assertRaises(ValueError):
                self.prepare(runs=runs)
        row = self.runs[1][1]
        for name in ("x", "y", "v", "a"):
            for bad in (None, True, "bad", float("nan"), float("inf"), 10**500):
                row[name] = bad
                with self.assertRaisesRegex(ValueError, "Run 2, row 2"):
                    self.prepare()
            del row[name]
            with self.assertRaisesRegex(ValueError, "missing"):
                self.prepare()
            row[name] = 1
        for ref in ("v", "a"):
            for bad in (0, -1):
                row[ref] = bad
                with self.assertRaisesRegex(ValueError, "positive"):
                    self.prepare()
            row[ref] = 1
        self.runs[1][1] = None
        with self.assertRaises(TypeError):
            self.prepare()
