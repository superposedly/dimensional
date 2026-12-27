import unittest

from dimensional import Dimension
from dimensional._axes import _candidate_axes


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
