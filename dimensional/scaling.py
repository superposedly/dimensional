"""Power laws determined by dimensional constraints."""

from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping

from .buckingham import _reduce, dimensional_matrix
from .dimensions import Dimension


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
