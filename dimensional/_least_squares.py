"""Internal least squares via column-pivoted Householder QR."""

from dataclasses import dataclass
from math import copysign, frexp, fsum, hypot, isfinite, ldexp
from sys import float_info
from typing import Sequence


@dataclass(frozen=True)
class _LeastSquaresResult:
    coefficients: tuple[float, ...]
    rank: int
    permutation: tuple[int, ...]
    residual_norm: float


def _rescale(value: float, numerator: float, denominator: float) -> float:
    """Multiply by a positive ratio without overflowing intermediate factors."""
    v, ve = frexp(value)
    a, ae = frexp(numerator)
    b, be = frexp(denominator)
    return ldexp(v * a / b, ve + ae - be)


def _least_squares(
    matrix: Sequence[Sequence[float]],
    rhs: Sequence[float],
    *,
    rcond: float | None = None,
) -> _LeastSquaresResult:
    """Approximately minimize ||A x - b||_2 using column-pivoted QR.

    Rank is estimated by comparing trailing column norms to the first
    pivot norm times rcond (default max(m, n) * machine epsilon). This
    avoids squaring the condition number by forming normal equations.
    The permutation lists original column indices in pivot order. If rank
    is deficient, the unfitted pivot coordinates are set to zero: this is
    a basic solution, not necessarily the minimum-norm solution.

    >>> fit = _least_squares([[1, 0], [1, 1], [1, 2]], [2, 5, 8])
    >>> tuple(round(x, 10) for x in fit.coefficients), fit.rank
    ((2.0, 3.0), 2)
    """
    a = [list(map(float, row)) for row in matrix]
    b = list(map(float, rhs))
    m = len(a)
    if not m or len(b) != m:
        raise ValueError("Expected a nonempty matrix and one RHS value per row")
    n = len(a[0])
    if any(len(row) != n for row in a):
        raise ValueError("Expected a rectangular matrix")
    if not all(isfinite(x) for row in a for x in row) or not all(map(isfinite, b)):
        raise ValueError("Matrix and RHS must contain only finite values")
    tol = max(m, n) * float_info.epsilon if rcond is None else float(rcond)
    if not 0 <= tol < 1:
        raise ValueError("rcond must be in [0, 1)")

    # One common scale per operand preserves the relative column norms used
    # for rank decisions, and keeps the reflections away from over/underflow.
    a_scale = max((abs(x) for row in a for x in row), default=0.0) or 1.0
    b_scale = max(map(abs, b)) or 1.0
    a = [[x / a_scale for x in row] for row in a]
    b = [x / b_scale for x in b]
    r = [row[:] for row in a]
    qtb = b[:]
    permutation = list(range(n))
    rank = 0
    first = 0.0

    for k in range(min(m, n)):
        # Recompute from the trailing entries rather than downdating norms,
        # which can lose accuracy when columns are nearly dependent.
        norms = [hypot(*(r[i][j] for i in range(k, m))) for j in range(k, n)]
        pivot = max(range(k, n), key=lambda j: norms[j - k])
        norm = norms[pivot - k]
        if k == 0:
            first = norm
        if norm == 0 or norm <= tol * first:
            break
        if pivot != k:
            for row in r:
                row[k], row[pivot] = row[pivot], row[k]
            permutation[k], permutation[pivot] = permutation[pivot], permutation[k]

        # Choose the opposite sign to avoid cancellation in the reflector.
        diagonal = -copysign(norm, r[k][k])
        v = [r[i][k] for i in range(k, m)]
        v[0] -= diagonal
        v_norm = hypot(*v)
        v = [x / v_norm for x in v]
        for j in range(k + 1, n):
            projection = 2 * fsum(x * r[i][j] for i, x in enumerate(v, k))
            for i, x in enumerate(v, k):
                r[i][j] -= projection * x
        projection = 2 * fsum(x * qtb[i] for i, x in enumerate(v, k))
        for i, x in enumerate(v, k):
            qtb[i] -= projection * x
        r[k][k] = diagonal
        for i in range(k + 1, m):
            r[i][k] = 0.0
        rank += 1

    # Solve the retained triangular block, then undo the pivot permutation.
    z = [0.0] * n
    for i in range(rank - 1, -1, -1):
        z[i] = (qtb[i] - fsum(r[i][j] * z[j] for j in range(i + 1, rank))) / r[i][i]
    x = [0.0] * n
    for j, original in enumerate(permutation):
        x[original] = z[j]
    residual = hypot(*(fsum([*(aij * xj for aij, xj in zip(row, x)), -bi])
                       for row, bi in zip(a, b)))
    return _LeastSquaresResult(
        tuple(_rescale(xj, b_scale, a_scale) for xj in x),
        rank, tuple(permutation), _rescale(residual, b_scale, 1.0),
    )
