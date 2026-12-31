"""Power laws determined by dimensional constraints."""

from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping

from .buckingham import _null_vectors, _reduce, dimensional_matrix
from .dimensions import Dimension


def _law_dimensions(dimensions, target, inputs):
    """Select a target and an ordered, disjoint pool of power-law inputs."""
    if not isinstance(dimensions, Mapping):
        raise TypeError("Expected a mapping of dimensions")
    if isinstance(inputs, (str, bytes, set, frozenset)):
        raise TypeError("Provide input names in a stable order")
    names = (target, *inputs)
    if any(not isinstance(k, str) or not k.strip() for k in names):
        raise ValueError("Expected nonempty quantity names")
    if len(set(names)) != len(names):
        raise ValueError("Target and inputs must be distinct")
    for k in names:
        if k not in dimensions:
            raise ValueError(f"Missing dimension for {k!r}")
    return dimensions[target], {k: dimensions[k] for k in names[1:]}


@dataclass(frozen=True)
class _ExponentConstraints:
    """Independent rows of the reduced system A p = b for exponent vector p.

    coefficients holds A and rhs holds b. Columns follow names, including
    dimensionless inputs and dependent quantities. Each pivot is the
    column of the leading one in its row.
    """

    names: tuple[str, ...]
    coefficients: tuple[tuple[Fraction, ...], ...]
    rhs: tuple[Fraction, ...]
    pivots: tuple[int, ...]


def _exponent_constraints(
    target: Dimension, quantities: Mapping[str, Dimension]
) -> _ExponentConstraints:
    """Constrain the powers in a product with a dimensionless prefactor.

    Append the target's seven SI exponents to the dimensional matrix and
    reduce exactly. Keep all columns but omit redundant equations. A pivot
    in the augmented column means 0 = 1, even with free input exponents.

    Two interchangeable lengths constrain only the sum of their powers.

    >>> length = Dimension(L=1)
    >>> system = _exponent_constraints(length**2, {"width": length, "depth": length})
    >>> system.coefficients == ((1, 1),) and system.rhs == (2,)
    True
    """
    if not isinstance(target, Dimension):
        raise TypeError("Expected a Dimension for the target")
    rows = dimensional_matrix(quantities)
    names = tuple(quantities)
    for row, exponent in zip(rows, target.exponents):
        row.append(exponent)

    pivots = _reduce(rows)
    if len(names) in pivots:
        raise ValueError("No solution: the inputs cannot produce the target dimension")

    independent = rows[:len(pivots)]
    return _ExponentConstraints(
        names,
        tuple(tuple(row[:-1]) for row in independent),
        tuple(row[-1] for row in independent),
        tuple(pivots),
    )


@dataclass(frozen=True)
class _ExponentFamily:
    """All solutions are particular + sum(t[i] * basis[i]).

    Each vector follows names. The parameter t[i] is the exponent of
    names[free[i]]. Reordering inputs can change the chosen coordinates.
    """

    names: tuple[str, ...]
    particular: tuple[Fraction, ...]
    free: tuple[int, ...]
    basis: tuple[tuple[Fraction, ...], ...]


def _solve_exponents(
    target: Dimension, quantities: Mapping[str, Dimension]
) -> _ExponentFamily:
    """Solve the affine constraints and verify against the original SI powers.

    Set all free powers to zero for one solution. Varying each in turn
    by one gives independent dimensionless directions. The pivot powers
    are then determined, so these directions span every allowed change.

    >>> length = Dimension(L=1)
    >>> family = _solve_exponents(length, {"area": length**2, "radius": length})
    >>> family.particular == (Fraction(1, 2), 0)
    True
    >>> family.free == (1,) and family.basis == ((Fraction(-1, 2), 1),)
    True
    """
    system = _exponent_constraints(target, quantities)
    width = len(system.names)
    particular = [Fraction(0)] * width
    for pivot, value in zip(system.pivots, system.rhs):
        particular[pivot] = value

    def dimension(powers):
        result = Dimension()
        for name, power in zip(system.names, powers):
            if power:
                result *= quantities[name]**power
        return result

    if dimension(particular).exponents != target.exponents:
        raise ArithmeticError("Particular powers do not reproduce the target dimension")

    free, basis = [], []
    for column, direction in _null_vectors(system.coefficients, system.pivots, width):
        if not dimension(direction).is_dimensionless():
            raise ArithmeticError("Free direction changes the target dimension")
        free.append(column)
        basis.append(direction)
    return _ExponentFamily(system.names, tuple(particular), tuple(free), tuple(basis))


def scaling_law(
    target: Dimension, quantities: Mapping[str, Dimension]
) -> dict[str, Fraction]:
    """Return the unique powers that give the product the target dimension.

    Omit zero exponents. Raise ValueError if the target is unreachable or
    the powers are not unique. Dimensions cannot fix a numerical prefactor.
    """
    system = _exponent_constraints(target, quantities)
    if len(system.pivots) < len(system.names):
        raise ValueError("Underdetermined: the scaling exponents are not unique")

    # With full column rank the left block reduces to the identity.
    return {name: p for name, p in zip(system.names, system.rhs) if p}
