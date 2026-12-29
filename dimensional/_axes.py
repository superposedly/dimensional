"""Private candidate generation for data collapse.

_prepare_search validates the experiment rows and returns two independent
lists of dimensionless monomials. No scores or pairwise grid are computed.

>>> from dimensional import Dimension
>>> L, T = Dimension(L=1), Dimension(T=1)
>>> dims = dict(t=T, d=L, speed=L/T, length=L)
>>> runs = [[dict(t=t, d=v*t, speed=v, length=4) for t in (0, 1)]
...         for v in (2, 3)]
>>> rows, xs, ys = _prepare_search(runs, dims, x="t", y="d",
...                                scales=["speed", "length"])
>>> xs == [dict(t=1, speed=1, length=-1)] and ys == [dict(d=1, length=-1)]
True

_valid_axes screens each list separately, retaining row order for pairing.

>>> gx, xvals = next(_valid_axes(rows, xs, axis="t", predictor=True))
>>> gy, yvals = next(_valid_axes(rows, ys, axis="d", predictor=False))
>>> xvals == yvals
True
"""

from collections.abc import Mapping
from fractions import Fraction
from itertools import combinations, product
from math import comb, copysign, fsum, isclose, isfinite, log2
from sys import float_info

from .buckingham import _primitive, buckingham_pi, dimensional_matrix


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


def _axis_groups(axis, references, dimensions, **bounds):
    """Generate rescalings of one measurement using only allowed references."""
    # Exclude the other measurement before building the basis. Filtering
    # afterward could miss valid groups when the excluded column was a pivot.
    allowed = {name: dimensions[name] for name in (*references, axis)}
    groups = []
    for powers in _candidate_axes(allowed, **bounds):
        if axis in powers:
            # Unit exponent preserves the sign and zeros of the measurement.
            # Only positive references acquire fractional or negative powers.
            groups.append({name: Fraction(power, powers[axis])
                           for name, power in powers.items()})
    if not groups:
        raise ValueError(f"No dimensionless axis for {axis!r} within search bounds")
    return groups


def _measurements(runs, names, *, validation=False):
    """Copy only selected columns once, including for single-pass iterators."""
    references = set(names[2:])
    clean = []
    for i, run in enumerate(runs, 1):
        points = []
        for j, row in enumerate(run, 1):
            where = f"Run {i}, row {j}"
            if not isinstance(row, Mapping):
                raise TypeError(f"{where}: expected a mapping")
            point = {}
            for name in names:
                if name not in row:
                    raise ValueError(f"{where}: missing {name!r}")
                raw = row[name]
                if isinstance(raw, bool):
                    raise ValueError(f"{where}: boolean measurement {name!r}")
                try:
                    value = float(raw)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"{where}: invalid measurement {name!r}") from exc
                if not isfinite(value):
                    raise ValueError(f"{where}: nonfinite measurement {name!r}")
                if name in references and value <= 0:
                    raise ValueError(f"{where}: reference {name!r} must be positive")
                point[name] = value
            points.append(point)
        if len(points) < 2:
            raise ValueError(f"Run {i} needs at least two measurements")
        clean.append(points)
    if validation and not clean:
        raise ValueError("Provide at least one validation run")
    if not validation and len(clean) < 2:
        raise ValueError("Provide at least two runs")
    return clean


def _prepare_search(runs, dimensions, *, x, y, scales,
                    max_groups=2, max_power=2, max_terms=4):
    """Return validated runs and separate x and y group lists for automatic search.

    As in data_collapse, x and y are the measured coordinates. Here scales
    is the ordered pool of positive references, which can be dependent. Supply only
    independently measured references, never copies or functions of y. Extra
    columns are ignored. The search cannot detect leakage hidden in a reference.

    Each group contains its own coordinate to power one and no other measured
    coordinate. Keep the two lists separate to avoid allocating their product.
    """
    if not isinstance(dimensions, Mapping):
        raise TypeError("Expected a mapping of dimensions")
    if isinstance(scales, (str, bytes, set, frozenset)):
        raise TypeError("Provide reference names in a stable order")
    references = tuple(scales)
    names = (x, y, *references)
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Expected nonempty quantity names")
    if len(set(names)) != len(names):
        raise ValueError("Axes and reference quantities must be distinct")
    for name in names:
        if name not in dimensions:
            raise ValueError(f"Missing dimension for {name!r}")
    dimensional_matrix({name: dimensions[name] for name in names})
    bounds = dict(max_groups=max_groups, max_power=max_power, max_terms=max_terms)
    xs = _axis_groups(x, references, dimensions, **bounds)
    ys = _axis_groups(y, references, dimensions, **bounds)
    return _measurements(runs, names), xs, ys


def _scaled_value(row, axis, references):
    """Evaluate one signed monomial from _axis_groups on a validated row."""
    value = row[axis]
    if value == 0 or not references:
        return value
    # Combine exponents before exponentiation. A change of units can make
    # an individual power overflow even when the dimensionless result is small.
    terms = [log2(abs(value))]
    for key, power in references:
        term = power * log2(row[key])
        if not isfinite(term):
            raise OverflowError("Unrepresentable scaling exponent")
        terms.append(term)
    return copysign(2.0 ** fsum(terms), value)


class _NoValidAxis(ValueError):
    """All transformations failed on these measurements."""


def _valid_axes(runs, groups, *, axis, predictor, allow_flat=False):
    """Yield (group, values by run) for usable axes from _prepare_search.

    Predictors must have distinct locations in each run. Responses must
    vary within at least one experiment, since differences between constant
    runs alone give no curve shape. Use a relative tolerance of 1e-12 for
    roundoff, with no absolute floor on the signal size. Set allow_flat
    only for validation responses, whose scale is fixed by training.

    Discard a whole candidate on overflow, subnormal results or underflow
    of a nonzero measurement. Never drop individual rows or experiments.
    Raise ValueError if every candidate fails.
    """
    found = False
    for group in groups:
        values = []
        varying = False
        try:
            refs = [(key, float(p)) for key, p in group.items() if key != axis]
            for run in runs:
                scaled = [_scaled_value(row, axis, refs) for row in run]
                if any(not isfinite(v) or (row[axis] != 0 and abs(v) < float_info.min)
                       for row, v in zip(run, scaled)):
                    break
                lo, hi = min(scaled), max(scaled)
                if not isfinite(hi - lo):
                    break
                if predictor:
                    ordered = sorted(scaled)
                    if any(isclose(a, b, rel_tol=1e-12)
                           for a, b in zip(ordered, ordered[1:])):
                        break
                varying |= not isclose(lo, hi, rel_tol=1e-12)
                values.append(scaled)
        except OverflowError:
            continue
        if len(values) == len(runs) and (varying or allow_flat):
            found = True
            yield group, values
    if not found:
        raise _NoValidAxis(f"No nondegenerate transformations for {axis!r}")
