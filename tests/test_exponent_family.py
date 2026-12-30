"""Exact reconstruction checks for affine power-law exponents."""

import random
import unittest
from fractions import Fraction
from itertools import permutations

from dimensional import Dimension, buckingham_pi, scaling_law
from dimensional.scaling import _solve_exponents


def reconstruct(family, known):
    """Use the known free coordinates to recover all the pivot coordinates."""
    return tuple(p + sum(known[j]*v[i] for j, v in zip(family.free, family.basis))
                 for i, p in enumerate(family.particular))


def systems():
    """Seeded systems with known rank, nullity and one feasible exponent vector."""
    rng = random.Random(1229)

    def rational():
        return Fraction(rng.randint(-7, 7), rng.randint(1, 9))

    for rank in range(8):
        for nullity in range(6):
            for _ in range(4):
                # Include the first rank SI axes to guarantee the span. Mix in
                # dependent columns before shuffling to vary pivot positions.
                columns = [Dimension(*(int(j == i) for j in range(rank)))
                           for i in range(rank)]
                columns.extend(Dimension(*(rational() for _ in range(rank)))
                               for _ in range(nullity))
                rng.shuffle(columns)
                inputs = {f"x{i}": col for i, col in enumerate(columns)}
                known = tuple(rational() for _ in columns)
                target = Dimension(*(sum(p*c.exponents[j] for p, c in zip(known, columns))
                                     for j in range(7)))
                yield rank, nullity, inputs, target, known


class ExponentFamilyTests(unittest.TestCase):
    M, L, T = Dimension(M=1), Dimension(L=1), Dimension(T=1)

    def test_drag_family_in_every_input_order(self):
        inputs = dict(rho=self.M/self.L**3, v=self.L/self.T, L=self.L,
                      mu=self.M/self.L/self.T)
        force = self.M*self.L/self.T**2
        family = _solve_exponents(force, inputs)
        self.assertEqual(family.particular, (1, 2, 2, 0))
        self.assertEqual(family.free, (3,))
        self.assertEqual(family.basis, ((-1, -1, -1, 1),))
        for order in permutations(inputs):
            family = _solve_exponents(force, {k: inputs[k] for k in order})
            self.assertEqual(family.names, order)
            for d in (0, 1, Fraction(-3, 5)):
                powers = dict(rho=1-d, v=2-d, L=2-d, mu=d)
                known = tuple(powers[k] for k in order)
                self.assertEqual(reconstruct(family, known), known)

    def test_free_coordinates_keep_unit_steps(self):
        inputs = dict(angle=Dimension(), area=self.L**2, radius=self.L, time=self.T)
        family = _solve_exponents(self.L/self.T, inputs)
        self.assertEqual(family.free, (0, 2))
        self.assertEqual(family.particular, (0, Fraction(1, 2), 0, -1))
        self.assertEqual(family.basis, ((1, 0, 0, 0), (0, Fraction(-1, 2), 1, 0)))
        # The public Buckingham API still returns primitive integer groups.
        self.assertEqual(buckingham_pi(inputs), [{"angle": 1}, {"area": 1, "radius": -2}])

    def test_unique_and_empty(self):
        inputs = dict(mass=self.M, L=self.L, g=self.L/self.T**2)
        family = _solve_exponents(self.T, inputs)
        self.assertEqual(family.basis, ())
        self.assertEqual(family.free, ())
        powers = scaling_law(self.T, inputs)
        self.assertEqual(family.particular, tuple(powers.get(k, 0) for k in inputs))
        empty = _solve_exponents(Dimension(), {})
        self.assertEqual((empty.names, empty.particular, empty.free, empty.basis),
                         ((), (), (), ()))

    def test_nearly_dependent_exact_dimensions(self):
        delta = Fraction(1, 10**60)
        inputs = dict(a=self.L*self.T, b=Dimension(L=1, T=1+delta), c=self.L**2)
        family = _solve_exponents(self.T, inputs)
        self.assertEqual(family.particular, (-1/delta, 1/delta, 0))
        self.assertEqual(family.basis, ((-2-2/delta, 2/delta, 1),))

    def test_seeded_reconstruction_and_inconsistency(self):
        solved = directions = rejected = 0
        for rank, nullity, inputs, target, known in systems():
            with self.subTest(rank=rank, nullity=nullity, trial=solved):
                family = _solve_exponents(target, inputs)
                self.assertEqual(family.names, tuple(inputs))
                self.assertEqual(len(family.basis), nullity)
                self.assertEqual(len(family.free), nullity)
                self.assertEqual(reconstruct(family, known), known)
                for row in (family.particular, *family.basis):
                    self.assertEqual(len(row), len(inputs))
                    self.assertTrue(all(isinstance(p, Fraction) for p in row))
                for i, j in enumerate(family.free):
                    self.assertEqual(family.particular[j], 0)
                    self.assertEqual([v[j] for v in family.basis],
                                     [int(k == i) for k in range(nullity)])
                solved += 1
                directions += len(family.basis)
                if rank < 7:
                    # All inputs have zero luminous intensity exponent.
                    impossible = target * Dimension(J=Fraction(1, 10**60))
                    with self.assertRaisesRegex(ValueError, "No solution"):
                        _solve_exponents(impossible, inputs)
                    rejected += 1
        self.assertEqual((solved, directions, rejected), (192, 480, 168))
