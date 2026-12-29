"""Select dimensionless axes on training experiments and test on fresh runs."""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from typing import Optional

from ._axes import _measurements, _prepare_search, _valid_axes
from ._ranking import CollapseScore, _run_score, _summarize
from ._stability import _assess_stability
from .collapse import _predict


@dataclass
class AutoCollapseResult:
    """Selected powers, sorted training curves and separate error diagnostics.

    Each score's runs follow input order. Stability is the fraction of
    subsets with a clear win for this pair, or None if no subset was possible.
    Unsupported subsets count against stability. Each shuffle score is the
    best training score after a within-run response shuffle, or None if
    unsupported. Read warnings before interpreting a selected pair.
    """

    x_group: dict[str, Fraction]
    y_group: dict[str, Fraction]
    curves: list[list[tuple[float, float]]]
    training: CollapseScore
    validation: CollapseScore
    stability: Optional[float]
    subsets: int
    unsupported: int
    shuffle_scores: tuple[Optional[float], ...]
    warnings: tuple[str, ...]

    @property
    def weak(self):
        return bool(self.warnings)


def _check_disjoint(training, validation):
    # Compare all selected columns in canonical order, ignoring row order.
    def signature(run):
        return tuple(sorted(tuple(row.values()) for row in run))

    seen = {signature(run) for run in training}
    if any(signature(run) in seen for run in validation):
        raise ValueError("Validation must exclude training runs")


def auto_collapse(runs, dimensions, *, x, y, scales, validation,
                  max_groups=2, max_power=2, max_terms=4, min_overlap=0.5,
                  seed=0, resamples=32, shuffles=19):
    """Search for collapse axes and evaluate them on separate experiments.

    Provide at least two training runs and one independent validation run
    as iterables of measurement dictionaries. Each needs at least two points.
    Supply an ordered pool of positive references in scales. Never include
    a proxy for y. Exact copies across splits are rejected, but only the
    caller can ensure that experiments are independent.

    Search products of up to max_groups Buckingham basis vectors with integer
    weights of magnitude up to max_power and at most max_terms variables.
    The pool order affects this bounded search. Select by leave-one-run-out
    error plus lost coverage. Each run needs two supported points and
    min_overlap coverage. Raise ValueError if no training pair qualifies.

    The integer seed controls sampling of training subsets (up to
    resamples) and response permutations (shuffles). Warnings are
    heuristic. Validation observations cannot affect selection, resampling,
    prediction of other runs or normalization. Inadequate validation support
    gives an infinite score.
    """
    rows, gx, gy = _prepare_search(runs, dimensions, x=x, y=y, scales=scales,
                                   max_groups=max_groups, max_power=max_power,
                                   max_terms=max_terms)
    # _measurements copies only x, y and the ordered references, even when
    # scales was a single-pass iterator.
    held = _measurements(validation, tuple(rows[0][0]), validation=True)
    _check_disjoint(rows, held)
    evidence = _assess_stability(rows, gx, gy, x=x, y=y, min_overlap=min_overlap,
                                 seed=seed, resamples=resamples, shuffles=shuffles)
    best = evidence.best
    if best is None:
        raise ValueError("No supported axis pair for the training runs")

    def transform(sample, *, allow_flat=False):
        _, xs = next(_valid_axes(sample, [best.x_group], axis=x, predictor=True))
        _, ys = next(_valid_axes(sample, [best.y_group], axis=y, predictor=False,
                                 allow_flat=allow_flat))
        return zip(xs, ys)

    curves = [sorted(zip(xs, ys)) for xs, ys in transform(rows)]
    intervals = [(curve[0][0], curve[-1][0]) for curve in curves]
    scale = best.evaluation.scale
    diagnostics = []
    for xs, ys in transform(held, allow_flat=True):
        estimates = [_predict(curves, t) for t in xs]
        diagnostics.append(_run_score(xs, ys, estimates, scale, intervals))
    score = _summarize(diagnostics, scale, min_overlap)

    warnings = list(evidence.warnings)
    if not isfinite(score.score):
        warnings.append("unsupported validation score")
    if any(run.nrmse is not None and run.nrmse > 0.20 for run in score.runs):
        warnings.append("large normalized validation error")
    return AutoCollapseResult(best.x_group, best.y_group, curves, best.evaluation,
                              score, evidence.stability, evidence.subsets,
                              evidence.unsupported, evidence.shuffle_scores,
                              tuple(warnings))
