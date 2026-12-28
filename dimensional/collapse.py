"""Compare experimental curves after dimensional rescaling."""

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import isfinite, prod, sqrt
from statistics import mean

from .scaling import scaling_law


@dataclass
class CollapseResult:
    x_group: dict[str, Fraction]
    y_group: dict[str, Fraction]
    curves: list[list[tuple[float, float]]]
    rmse: float


def _interpolate(curve, x):
    """Interpolate a sorted curve only on its closed sample interval."""
    if not curve[0][0] <= x <= curve[-1][0]:
        return None
    i = bisect_left(curve, (x,))
    b, v = curve[i]
    if b == x:
        return v
    a, u = curve[i - 1]
    # Starting from the far endpoint can round the interpolation fraction
    # to one and erase the offset from the near endpoint.
    if b - x < x - a:
        return v + (u - v) * ((b - x) / (b - a))
    return u + (v - u) * ((x - a) / (b - a))


def _predict(curves, x):
    """Give each experiment covering x one vote, regardless of sample count."""
    votes = [v for curve in curves if (v := _interpolate(curve, x)) is not None]
    return mean(votes) if votes else None


def _leave_one_out(x_runs, y_runs):
    """Predict each experiment at its own x values from all other experiments.

    Pass the two aligned lists of transformed runs from _valid_axes. The
    returned lists retain experiment and row order. Each training curve is
    interpolated separately, so disjoint intervals leave gaps. None marks
    unsupported points, including every point of an isolated experiment.

    >>> _leave_one_out([[2, 0], [0, 1, 3]], [[4, 0], [1, 3, 7]])
    [[5.0, 1], [0, 2.0, None]]
    """
    if len(x_runs) != len(y_runs) or len(x_runs) < 2:
        raise ValueError("Provide matching axes for at least two experiments")
    curves = []
    for xs, ys in zip(x_runs, y_runs):
        if len(xs) != len(ys) or len(xs) < 2:
            raise ValueError("Each experiment needs at least two paired samples")
        if not all(map(isfinite, xs)) or not all(map(isfinite, ys)):
            raise ValueError("Expected finite transformed coordinates")
        if not isfinite(max(xs) - min(xs)) or not isfinite(max(ys) - min(ys)):
            raise ValueError("Expected finite transformed spans")
        curve = sorted(zip(xs, ys))
        if any(a[0] == b[0] for a, b in zip(curve, curve[1:])):
            raise ValueError("Expected distinct x values in each experiment")
        curves.append(curve)

    predictions = []
    for i, xs in enumerate(x_runs):
        training = curves[:i] + curves[i + 1:]
        predictions.append([_predict(training, x) for x in xs])
    return predictions


def data_collapse(runs, dimensions, *, x, y, scales):
    """Rescale runs of measurement dictionaries using independent scales.

    Compare all pairs by linear interpolation at the pooled sample locations
    inside the common x interval. RMSE is in dimensionless y units.
    """
    scales = list(scales)
    if len(set([x, y, *scales])) != len(scales) + 2:
        raise ValueError("Axes and reference quantities must be distinct")
    refs = {name: dimensions[name] for name in scales}

    def group(axis):
        powers = scaling_law(dimensions[axis], refs)
        return {axis: Fraction(1), **{k: -p for k, p in powers.items()}}

    gx, gy = group(x), group(y)

    def point(row):
        values = {k: float(row[k]) for k in [x, y, *scales]}
        if not all(map(isfinite, values.values())) or any(values[k] <= 0 for k in scales):
            raise ValueError("Measurements must be finite and scales positive")
        return tuple(prod(values[k] ** float(p) for k, p in g.items()) for g in (gx, gy))

    curves = [sorted(point(row) for row in run) for run in runs]
    if len(curves) < 2:
        raise ValueError("Provide at least two runs")
    for curve in curves:
        if len(curve) < 2 or len({a for a, _ in curve}) != len(curve):
            raise ValueError("Each run needs at least two points and unique scaled x values")
    lo = max(c[0][0] for c in curves)
    hi = min(c[-1][0] for c in curves)
    if lo >= hi:
        raise ValueError("Runs need a common scaled x interval")
    grid = sorted({a for c in curves for a, _ in c if lo <= a <= hi})
    errors = ((u - v)**2 for a in grid
              for u, v in combinations((_interpolate(c, a) for c in curves), 2))
    return CollapseResult(gx, gy, curves, sqrt(mean(errors)))
