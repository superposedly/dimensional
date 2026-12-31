"""Internal least squares for dimensionally constrained power laws."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import exp, frexp, fsum, isfinite, log
from statistics import mean

from ._least_squares import _LeastSquaresResult, _least_squares
from .dimensions import Dimension
from .scaling import _ExponentFamily, _solve_exponents


@dataclass(frozen=True)
class _LogFit:
    """The QR columns are an intercept followed by centered free directions."""

    family: _ExponentFamily
    log_intercept: float
    least_squares: _LeastSquaresResult

    @property
    def prefactor(self) -> float:
        """Dimensionless multiplier from the uncentered log intercept.

        This estimates a geometric scale. No correction for arithmetic
        mean prediction under multiplicative noise is applied.
        """
        return _positive_exp(self.log_intercept, "Prefactor")

    def predict_log(self, row: Mapping[str, float]) -> float:
        """Predict the natural log of the target from positive inputs only.

        Use one coherent system of multiplicative units for all inputs.
        Since the powers satisfy the dimensional constraints, a base unit
        change shifts this result by the log of the target conversion factor.
        """
        if not isinstance(row, Mapping):
            raise TypeError("Expected a mapping of predictor values")
        parts = [_log_parts(row, name, 1) for name in self.family.names]
        return _log_product(parts, self.powers.values(), offset=self.log_intercept)

    def predict(self, row: Mapping[str, float]) -> float:
        """Return the target in the units implied by the inputs.

        Exponentiate only the final sum. A prediction can be representable
        even when its prefactor or an individual power exceeds float range.
        Use predict_log if the result itself is outside that range.
        """
        return _positive_exp(self.predict_log(row), "Prediction")

    @property
    def powers(self) -> dict[str, Fraction]:
        """Lift the fitted coordinates back into the exact affine family.

        Fractions preserve the computed binary floats and the dimensional
        constraints. Their denominators have no physical interpretation.
        """
        coordinates = tuple(map(Fraction, self.least_squares.coefficients[1:]))
        return {
            name: self.family.particular[i] + sum(
                t * direction[i] for t, direction in zip(coordinates, self.family.basis)
            )
            for i, name in enumerate(self.family.names)
        }


def _positive_exp(value: float, label: str) -> float:
    """Reject overflow and underflow to zero for a strictly positive law."""
    try:
        result = exp(value)
    except OverflowError as exc:
        raise OverflowError(f"{label} exceeds float range") from exc
    if result == 0:
        raise OverflowError(f"{label} underflows to zero")
    return result


def _log_parts(row, name, index):
    """Split a positive measurement into log mantissa and binary exponent."""
    if name not in row:
        raise ValueError(f"Row {index}: missing {name!r}")
    raw = row[name]
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Row {index}: invalid measurement {name!r}") from exc
    if isinstance(raw, bool) or not isfinite(value) or value <= 0:
        raise ValueError(f"Row {index}: {name!r} must be finite and positive")
    mantissa, exponent = frexp(value)
    # Keep numbers near one in the mantissa to avoid cancellation.
    if mantissa < 2**-0.5:
        mantissa *= 2
        exponent -= 1
    return log(mantissa), exponent


def _log_product(parts, powers, *, offset=0.0):
    # Combine binary exponents exactly before multiplying by log(2). Otherwise
    # log(3*x) - log(x) can suggest spurious variation across extreme scales.
    shift = sum(e*p for (_, e), p in zip(parts, powers))
    return fsum([offset, float(shift)*log(2),
                 *(m*float(p) for (m, _), p in zip(parts, powers))])


def _fit_log_law(
    rows: Iterable[Mapping[str, float]],
    dimensions: Mapping[str, Dimension],
    *,
    target: str,
    inputs: Iterable[str],
    rcond: float | None = None,
) -> _LogFit:
    """Fit log(y) = a + sum(p[j] * log(x[j])) with dimensionless prefactor.

    With p = p0 + B t, regress log(y) - X p0 on an intercept and X B,
    where X contains natural logs. Center the free columns for QR and
    undo the shift in the reported log intercept. Every row has equal
    weight. Reject missing, nonfinite and nonpositive selected measurements
    without dropping rows. Reject nonunique fits at the QR rank cutoff.

    >>> L = Dimension(L=1)
    >>> rows = [dict(x=x, z=1, y=3*x**0.5) for x in (1, 4, 9)]
    >>> fit = _fit_log_law(rows, dict(x=L, z=L, y=L), target="y", inputs=["x", "z"])
    >>> [round(float(p), 8) for p in fit.powers.values()]
    [0.5, 0.5]
    >>> round(fit.prefactor, 8)
    3.0
    >>> round(fit.predict(dict(x=4, z=9)), 8)
    18.0
    >>> round(fit.predict(dict(x=400, z=900)), 8)  # metres to centimetres
    1800.0
    """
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
    family = _solve_exponents(dimensions[target], {k: dimensions[k] for k in names[1:]})

    offsets = (1, *(-p for p in family.particular))
    design, rhs = [], []
    for index, row in enumerate(rows, 1):
        if not isinstance(row, Mapping):
            raise TypeError(f"Row {index}: expected a mapping")
        parts = [_log_parts(row, k, index) for k in names]
        rhs.append(_log_product(parts, offsets))
        predictors = parts[1:]
        design.append([_log_product(predictors, v) for v in family.basis])
    if not design:
        raise ValueError("Provide at least one observation")

    centers = [mean(column) for column in zip(*design)]
    matrix = [[1.0, *(x-c for x, c in zip(row, centers))] for row in design]
    fit = _least_squares(matrix, rhs, rcond=rcond)
    if fit.rank_deficient:
        raise ValueError(f"Rank-deficient log design: rank {fit.rank} of {len(centers)+1}")
    a, *coordinates = fit.coefficients
    intercept = fsum([a, *(-t*c for t, c in zip(coordinates, centers))])
    if not all(map(isfinite, (intercept, *coordinates, fit.residual_norm))):
        raise ArithmeticError("Nonfinite log fit")
    return _LogFit(family, intercept, fit)
