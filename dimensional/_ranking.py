"""Private comparison of candidate collapse axes on held-out experiments.

Each experiment has the same weight. Divide each held-out RMSE by the
mean within-experiment response range, computed on all rows before masking
unsupported points. This makes the scale independent of the proposed x axis
and avoids rewarding small units or inflating the scale with vertical offsets.

Coverage is the smaller of the predicted sample fraction and the mean
fraction of this experiment's x interval covered by another experiment.
Pairwise interval fractions penalize disconnected clusters even if every
point has a prediction from a nearby run. Each run needs at least two
predictions and 50% coverage by default. Lower scores rank first.

Score = mean(normalized RMSE) + mean(1 - coverage). A missing fraction
of 0.1 costs the same as an extra error of 10% of the response scale.
The penalty and coverage threshold are heuristics. Extreme responses
can affect the range normalization.

>>> x = [[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]]
>>> result = _score_pair(x, x)
>>> result.error, result.penalty, result.score
(0.0, 0.25, 0.25)
>>> result.runs[0].predicted, result.runs[0].total
(4, 5)
"""

from dataclasses import dataclass
from fractions import Fraction
from heapq import nsmallest
from math import hypot, inf, isfinite, sqrt
from statistics import mean
from typing import Optional

from .collapse import _leave_one_out


@dataclass(frozen=True)
class RunScore:
    """One experiment. Coverage is the smaller of sample and interval support."""
    total: int
    predicted: int
    range_coverage: float
    nrmse: Optional[float]

    @property
    def coverage(self):
        return min(self.predicted / self.total, self.range_coverage)


@dataclass(frozen=True)
class CollapseScore:
    """Mean normalized RMSE plus lost coverage. Unsupported scores are infinite."""
    scale: float
    runs: tuple[RunScore, ...]
    error: Optional[float]
    penalty: float
    score: float


@dataclass(frozen=True)
class _RankedPair:
    x_group: dict[str, Fraction]
    y_group: dict[str, Fraction]
    evaluation: CollapseScore


def _range_coverage(xs, intervals):
    lo, hi = min(xs), max(xs)
    return mean(max(0.0, min(b, hi) - max(a, lo)) / (hi - lo)
                for a, b in intervals)


def _scaled_residual(actual, prediction, scale):
    delta = actual - prediction
    if isfinite(delta):
        return delta / scale
    # Opposite signs can overflow before the division reduces the magnitude.
    return actual / scale - prediction / scale


def _score_pair(x_runs, y_runs, *, min_overlap=0.5):
    """Return diagnostics in input order, including for rejected pairs.

    Require two supported points and the coverage threshold in *each* run.
    A rejected pair scores infinity. Unobserved errors remain None.
    """
    if isinstance(min_overlap, bool) or not 0 < min_overlap <= 1:
        raise ValueError("min_overlap must be in (0, 1]")
    predictions = _leave_one_out(x_runs, y_runs)
    intervals = [(min(xs), max(xs)) for xs in x_runs]
    scale = mean(max(ys) - min(ys) for ys in y_runs)
    if scale <= 0:
        raise ValueError("A positive within-run response scale is required")

    runs = [_run_score(xs, ys, estimates, scale, intervals[:i] + intervals[i+1:])
            for i, (xs, ys, estimates) in enumerate(zip(x_runs, y_runs, predictions))]
    return _summarize(runs, scale, min_overlap)


def _run_score(xs, ys, estimates, scale, intervals):
    """Use only the intervals of experiments eligible to predict this run."""
    residuals = [_scaled_residual(y, p, scale)
                 for y, p in zip(ys, estimates) if p is not None]
    n = len(residuals)
    # hypot avoids squaring large or tiny values directly.
    nrmse = hypot(*residuals) / sqrt(n) if n else None
    return RunScore(len(ys), n, _range_coverage(xs, intervals), nrmse)


def _summarize(runs, scale, min_overlap):
    penalty = mean(1 - run.coverage for run in runs)
    error = mean(run.nrmse for run in runs) if all(r.predicted for r in runs) else None
    supported = all(r.predicted >= 2 and r.coverage >= min_overlap for r in runs)
    score = error + penalty if supported else inf
    return CollapseScore(scale, tuple(runs), error, penalty, score)


def _rank_axes(x_axes, y_axes, *, min_overlap=0.5, limit=10):
    """Rank two _valid_axes iterables. Return [] if no pair is supported.

    Prefer fewer terms on exact ties, then keep candidate generation order.
    Retain only the requested best pairs, never a full grid of predictions.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")
    responses = list(y_axes)

    def eligible():
        for gx, xs in x_axes:
            for gy, ys in responses:
                result = _score_pair(xs, ys, min_overlap=min_overlap)
                if isfinite(result.score):
                    yield _RankedPair(gx, gy, result)

    return nsmallest(limit, eligible(),
                     key=lambda pair: (pair.evaluation.score,
                                       len(pair.x_group) + len(pair.y_group)))
