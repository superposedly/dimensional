"""Exact dimensional constraints for power-law discovery."""

import unittest
from fractions import Fraction
from itertools import product

from dimensional import Dimension, scaling_law
from dimensional.scaling import _exponent_constraints


class ExponentConstraintTests(unittest.TestCase):
    mass, length, time = Dimension(M=1), Dimension(L=1), Dimension(T=1)
    speed = length / time
    force = mass * length / time**2
    drag = dict(rho=mass/length**3, v=speed, L=length, mu=mass/length/time)

    def test_drag_has_three_independent_constraints(self):
        system = _exponent_constraints(self.force, self.drag)
        self.assertEqual(system.names, ("rho", "v", "L", "mu"))
        self.assertEqual(system.pivots, (0, 1, 2))
        self.assertEqual(system.coefficients, ((1, 0, 0, 1),
                                               (0, 1, 0, 1),
                                               (0, 0, 1, 1)))
        self.assertEqual(system.rhs, (1, 2, 2))
        with self.assertRaisesRegex(ValueError, "Underdetermined"):
            scaling_law(self.force, self.drag)

    def test_drag_grid_matches_direct_si_exponents(self):
        # Independent oracle for rho**a * v**b * L**c * mu**d.
        system = _exponent_constraints(self.force, self.drag)
        accepted = 0
        for powers in product(range(-3, 4), repeat=4):
            a, b, c, d = powers
            physical = (a+d, -3*a+b+c-d, -b-d) == (1, 1, -2)
            matches = all(sum(k*p for k, p in zip(row, powers)) == rhs
                          for row, rhs in zip(system.coefficients, system.rhs))
            self.assertEqual(matches, physical, powers)
            accepted += matches
        self.assertEqual(accepted, 5)

    def test_fractional_rows_and_nonleading_pivots(self):
        inputs = dict(angle=Dimension(), area=self.length**2,
                      root=self.length**Fraction(1, 3), duration=self.time)
        system = _exponent_constraints(self.speed, inputs)
        self.assertEqual(system.names, tuple(inputs))
        self.assertEqual(system.pivots, (1, 3))
        self.assertEqual(system.coefficients, ((0, 1, Fraction(1, 6), 0),
                                               (0, 0, 0, 1)))
        self.assertEqual(system.rhs, (Fraction(1, 2), -1))
        for row in (*system.coefficients, system.rhs):
            self.assertTrue(all(isinstance(x, Fraction) for x in row))

    def test_tiny_inconsistency_with_dependent_inputs(self):
        inputs = dict(v=self.speed, vv=self.speed**2, ratio=Dimension())
        # Both target dimensions occur in the inputs, but L and T powers
        # must sum to zero. The discrepancy vanishes in float arithmetic.
        delta = Fraction(1, 10**60)
        target = Dimension(L=1, T=-1+delta)
        for check in (_exponent_constraints, scaling_law):
            with self.assertRaisesRegex(ValueError, "No solution"):
                check(target, inputs)
        tiny = _exponent_constraints(self.length, {"x": self.length**delta})
        self.assertEqual(tiny.rhs, (1/delta,))

    def test_zero_rank_and_empty_inputs(self):
        for inputs in ({}, {"angle": Dimension()}):
            system = _exponent_constraints(Dimension(), inputs)
            self.assertEqual(system.names, tuple(inputs))
            self.assertEqual((system.coefficients, system.rhs, system.pivots), ((), (), ()))
            with self.assertRaisesRegex(ValueError, "No solution"):
                _exponent_constraints(self.length, inputs)

    def test_full_si_rank_with_extra_free_input(self):
        inputs = {k: Dimension(**{k: 1}) for k in "J N I theta T L M".split()}
        inputs["ratio"] = Dimension()
        system = _exponent_constraints(Dimension(1, 2, 3, 4, 5, 6, 7), inputs)
        self.assertEqual(system.pivots, tuple(range(7)))
        self.assertEqual(system.rhs, (7, 6, 5, 4, 3, 2, 1))
        self.assertTrue(all(row[-1] == 0 for row in system.coefficients))
