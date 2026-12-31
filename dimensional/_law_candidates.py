"""Private, data-independent search for sparse power-law exponents."""

from collections.abc import Iterable, Mapping
from fractions import Fraction
from itertools import combinations, product
from math import comb, gcd

from .dimensions import Dimension
from .scaling import _exponent_constraints, _law_dimensions


def _power_grid(max_power, max_denominator, max_values):
    """Nonzero reduced fractions, with a budget even for grid construction."""
    values = []
    for d in range(1, max_denominator + 1):
        for n in range(1, max_power*d + 1):
            if gcd(n, d) == 1:
                if len(values) + 2 > max_values:
                    raise ValueError("Search exceeds max_trials, reduce the bounds")
                power = Fraction(n, d)
                values.extend((power, -power))
    return tuple(values)


def _candidate_laws(
    dimensions: Mapping[str, Dimension],
    *,
    target: str,
    inputs: Iterable[str],
    max_terms: int = 4,
    max_power: int = 3,
    max_denominator: int = 2,
    max_trials: int = 50_000,
) -> list[dict[str, Fraction]]:
    """Enumerate sparse products for target = C * product(x_j ** p_j).

    Bound the number of nonzero input powers, their absolute values and
    their reduced denominators. C is dimensionless and remains unfitted.
    Return sparse exponent mappings in increasing support size, including
    the empty product only for dimensionless targets.

    Each free coordinate is itself an input exponent. A product with at
    most k terms can therefore use at most k nonzero free coordinates.
    Enumerate just these choices, obtaining pivot powers by substitution
    in the reduced equations. Apply the bounds to the entire product.

    max_trials caps free assignments before filtering, including the all-zero
    assignment. Reject oversized searches and unreachable target dimensions.
    Return an empty list when the bounds alone exclude all solutions.

    >>> L, T = Dimension(L=1), Dimension(T=1)
    >>> dims = dict(period=T, length=L, g=L/T**2, mass=Dimension(M=1))
    >>> _candidate_laws(dims, target="period", inputs=["length", "g", "mass"])
    [{'length': Fraction(1, 2), 'g': Fraction(-1, 2)}]
    """
    if type(max_terms) is not int or max_terms < 0:
        raise ValueError("max_terms must be a nonnegative integer")
    for bound in (max_power, max_denominator, max_trials):
        if type(bound) is not int or bound < 1:
            raise ValueError("Power, denominator and trial bounds must be positive integers")

    target_dim, quantities = _law_dimensions(dimensions, target, inputs)
    system = _exponent_constraints(target_dim, quantities)
    free = tuple(j for j in range(len(system.names)) if j not in system.pivots)
    limit = min(len(free), max_terms)
    grid = ()
    if limit:
        # Even the singleton supports need one full grid per free input.
        grid = _power_grid(max_power, max_denominator, (max_trials - 1) // len(free))
        trials = 1
        for size in range(1, limit + 1):
            trials += comb(len(free), size) * len(grid)**size
            if trials > max_trials:
                raise ValueError("Search exceeds max_trials, reduce the bounds")

    laws = []
    for size in range(limit + 1):
        for support in combinations(free, size):
            for values in product(grid, repeat=size):
                powers = dict(zip(support, values))
                for pivot, row, rhs in zip(system.pivots, system.coefficients, system.rhs):
                    p = rhs - sum(row[j]*v for j, v in zip(support, values))
                    if not p:
                        continue
                    if (len(powers) == max_terms or abs(p) > max_power
                            or p.denominator > max_denominator):
                        break
                    powers[pivot] = p
                else:
                    laws.append({system.names[j]: powers[j] for j in sorted(powers)})
    laws.sort(key=len)
    return laws
