"""Score and rank fixed power laws by leaving one experiment out.

Group IDs must identify independent experiments. Keep replicates together.
Choose the exponents independently of the observations (for example with
_candidate_laws). Selecting a winner on these scores would require fresh
experiments for an independent estimate of its predictive performance.
"""

from collections.abc import Iterable, Iterator, Mapping, Set
from dataclasses import dataclass
from fractions import Fraction
from heapq import nsmallest
from math import fsum, hypot, isfinite, sqrt

from ._law_candidates import _candidate_laws, _verified_laws
from ._log_fit import _log_parts, _log_product, _positive_exp
from .dimensions import Dimension
from .scaling import _law_dimensions


@dataclass(frozen=True)
class _FoldScore:
    group: str | int
    held_out: tuple[int, ...]
    log_prefactor: float
    log_rmse: float


@dataclass(frozen=True)
class _LawScore:
    """Natural log predictions follow input row order, folds follow first encounter."""

    log_predictions: tuple[float, ...]
    folds: tuple[_FoldScore, ...]
    log_rmse: float


@dataclass(frozen=True)
class _RankedLaw:
    """Cross-validation results and a separate fit on all selection rows."""

    powers: dict[str, Fraction]
    validation: _LawScore
    log_intercept: float

    def predict_log(self, row: Mapping[str, float]) -> float:
        """Predict a new observation with the full selection-set prefactor."""
        if not isinstance(row, Mapping):
            raise TypeError("Expected a mapping of predictor values")
        parts = [_log_parts(row, name, 1) for name in self.powers]
        return _log_product(parts, self.powers.values(), offset=self.log_intercept)

    def predict(self, row: Mapping[str, float]) -> float:
        return _positive_exp(self.predict_log(row), "Prediction")


def _grouped_splits(
    groups: Iterable[str | int], n_rows: int,
) -> Iterator[tuple[str | int, tuple[int, ...], tuple[int, ...]]]:
    """Yield group ID and zero-based training and held-out indices."""
    yield from _splits(_group_indices(groups, n_rows), n_rows)


def _group_indices(groups, n_rows):
    """Store each index once even when every row is a separate experiment."""
    if isinstance(groups, (str, bytes, Mapping, Set)):
        raise TypeError("Provide an ordered group ID per row")
    indices = {}
    for i, group in enumerate(groups):
        if type(group) is not int and not (isinstance(group, str) and group.strip()):
            raise ValueError(f"Row {i+1}: expected an integer or nonempty string group ID")
        indices.setdefault(group, []).append(i)
    if sum(map(len, indices.values())) != n_rows:
        raise ValueError("Provide exactly one group ID per row")
    if len(indices) < 2:
        raise ValueError("Provide at least two independent groups")

    return {group: tuple(held) for group, held in indices.items()}


def _splits(indices, n_rows):
    for group, held in indices.items():
        excluded = set(held)
        train = tuple(i for i in range(n_rows) if i not in excluded)
        yield group, train, held


def _score_law(
    rows: Iterable[Mapping[str, float]],
    dimensions: Mapping[str, Dimension],
    *,
    target: str,
    powers: Mapping[str, int | Fraction],
    groups: Iterable[str | int],
) -> _LawScore:
    """Fit only log(C) on each training set, then predict the omitted group.

    For fixed powers the log least-squares intercept is the training-row
    mean of log(y / product(x_j ** p_j)). Score the square root of the
    mean group MSE in natural log units, giving each experiment equal
    weight regardless of its sample count. Reject invalid rows in any fold.

    >>> L = Dimension(L=1)
    >>> rows = [dict(x=1, y=2), dict(x=2, y=8), dict(x=3, y=6)]
    >>> score = _score_law(rows, dict(x=L, y=L), target="y",
    ...                    powers={"x": 1}, groups=["A", "B", "A"])
    >>> round(score.log_rmse, 6)
    0.693147
    """
    if not isinstance(powers, Mapping):
        raise TypeError("Expected a mapping of input powers")
    target_dim, inputs = _law_dimensions(dimensions, target, tuple(powers))
    if not all(isinstance(d, Dimension) for d in (target_dim, *inputs.values())):
        raise TypeError("Expected Dimension objects for the target and inputs")
    law, = _verified_laws(target_dim, inputs, [powers])
    observations, indices = _prepare_validation(rows, groups, (target, *law))
    return _evaluate_fixed(observations, target, law, indices).validation


def _prepare_validation(rows, groups, names):
    """Read each selected measurement once, even for one-shot row iterators."""
    if isinstance(rows, (Mapping, Set)):
        raise TypeError("Provide ordered observations")
    observations = []
    for i, row in enumerate(rows, 1):
        if not isinstance(row, Mapping):
            raise TypeError(f"Row {i}: expected a mapping")
        observations.append({k: _log_parts(row, k, i) for k in names})
    return observations, _group_indices(groups, len(observations))


def _evaluate_fixed(rows, target, law, indices):
    """Evaluate one verified candidate on the common experiment partition."""
    # Each transformation is local to one row. Combine the binary exponents
    # before taking logs so even extreme unit changes preserve the ratio.
    offsets = (1, *(-p for p in law.values()))
    predictors, ratios = [], []
    for row in rows:
        parts = [row[name] for name in law]
        predictors.append(parts)
        ratios.append(_log_product([row[target], *parts], offsets))

    predictions = [0.0] * len(ratios)
    folds = []
    for group, train, held in _splits(indices, len(ratios)):
        intercept = fsum(ratios[i] for i in train) / len(train)
        for i in held:
            predictions[i] = _log_product(predictors[i], law.values(), offset=intercept)
        # log(y / prediction) without subtracting two potentially large logs.
        error = hypot(*(ratios[i] - intercept for i in held)) / sqrt(len(held))
        folds.append(_FoldScore(group, held, intercept, error))

    score = hypot(*(fold.log_rmse for fold in folds)) / sqrt(len(folds))
    if not isfinite(score) or not all(map(isfinite, predictions)):
        raise ArithmeticError("Nonfinite held-out prediction or score")
    validation = _LawScore(tuple(predictions), tuple(folds), score)
    # This fit is for future predictions only. Each fold above uses its own fit.
    return _RankedLaw(law, validation, fsum(ratios) / len(ratios))


def _rank_laws(
    rows: Iterable[Mapping[str, float]],
    dimensions: Mapping[str, Dimension],
    *,
    target: str,
    inputs: Iterable[str],
    groups: Iterable[str | int],
    limit: int = 10,
    **bounds: int,
) -> list[_RankedLaw]:
    """Rank the bounded candidates by group-weighted log RMSE, lowest first.

    Pass search bounds to _candidate_laws. Return [] if no product fits
    the bounds. Break exact ties by fewer terms, then sorted name-power
    pairs for reproducibility. Ties provide no evidence for either law.
    Every candidate must score on the same rows. Reserve independent
    experiments for evaluating the selected model.

    >>> L = Dimension(L=1)
    >>> rows = [dict(x=i, z=1, y=3*i) for i in (1, 2, 4, 8)]
    >>> best, = _rank_laws(rows, dict(x=L, z=L, y=L), target="y",
    ...                    inputs=["x", "z"], groups=[1, 1, 2, 2], limit=1)
    >>> best.powers
    {'x': Fraction(1, 1)}
    >>> round(best.predict({"x": 5}), 6)
    15.0
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")
    laws = _candidate_laws(dimensions, target=target, inputs=inputs, **bounds)
    names = dict.fromkeys(name for law in laws for name in law)
    observations, indices = _prepare_validation(rows, groups, (target, *names))
    # Only retain predictions for the top k.
    results = (_evaluate_fixed(observations, target, law, indices) for law in laws)
    return nsmallest(limit, results, key=lambda result: (
        result.validation.log_rmse, len(result.powers), tuple(sorted(result.powers.items()))
    ))
