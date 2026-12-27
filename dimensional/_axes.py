"""Candidate dimensionless axes for data collapse."""

from itertools import combinations, product
from math import comb

from .buckingham import _primitive, buckingham_pi


def _candidate_axes(dimensions, *, max_groups=2, max_power=2, max_terms=4):
    """Return primitive products, ordered by sparsity and exponent size.

    Combine up to max_groups ordinary Buckingham basis vectors with nonzero
    integer weights of magnitude at most max_power. Keep at most max_terms
    variables per axis. These bounds depend on the basis (input order).
    Equivalent powers and reciprocals share one representative. Reject searches
    over 50,000 combinations before enumeration, never silently truncate.
    """
    for bound in (max_groups, max_power, max_terms):
        if type(bound) is not int or bound < 1:
            raise ValueError("Search bounds must be positive integers")
    basis = buckingham_pi(dimensions)
    sizes = range(1, min(len(basis), max_groups) + 1)
    count = 0
    for size in sizes:
        # Fix the first weight positive to avoid sign-reversed duplicates.
        count += comb(len(basis), size) * max_power * (2 * max_power)**(size - 1)
        if count > 50_000:
            raise ValueError("Search exceeds 50000 combinations, reduce the bounds")
    if not basis:
        return []

    positive = range(1, max_power + 1)
    signed = (*range(-max_power, 0), *positive)
    axes = set()
    for size in sizes:
        for groups in combinations(basis, size):
            for weights in product(positive, *([signed] * (size - 1))):
                powers = {}
                for group, weight in zip(groups, weights):
                    for name, exponent in group.items():
                        powers[name] = powers.get(name, 0) + weight * exponent
                if sum(bool(p) for p in powers.values()) <= max_terms:
                    axes.add(tuple(_primitive([powers.get(k, 0) for k in dimensions])))

    def cost(axis):
        return sum(map(bool, axis)), sum(map(abs, axis)), axis

    return [{k: p for k, p in zip(dimensions, axis) if p}
            for axis in sorted(axes, key=cost)]
