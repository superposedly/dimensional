"""Private sensitivity checks for the ranked collapse search.

Use _prepare_search once to validate rows and generate the allowed groups.
Recompute every eligible transformation and ranking on each replicate.
Require a gap above 5% of the winning score (absolute floor 1e-12)
so that tie order alone cannot produce stable selection. If only one
pair qualifies, its stability measures continued eligibility.

>>> rows = [[dict(t=i, d=i) for i in range(5)] for _ in range(4)]
>>> check = _assess_stability(rows, [{"t": 1}], [{"d": 1}], x="t", y="d")
>>> check.wins, check.subsets, check.stability
(4, 4, 1.0)
"""

from dataclasses import dataclass
from itertools import combinations
from math import comb, isclose
from random import Random
from typing import Optional

from ._axes import _NoValidAxis, _valid_axes
from ._ranking import _RankedPair, _rank_axes


@dataclass(frozen=True)
class _Evidence:
    best: Optional[_RankedPair]
    subsets: int
    wins: int
    unsupported: int
    shuffle_scores: tuple[Optional[float], ...]
    warnings: tuple[str, ...]

    @property
    def stability(self):
        """Fraction of all tested subsets selecting the original pair clearly."""
        return self.wins / self.subsets if self.subsets else None

    @property
    def weak(self):
        return bool(self.warnings)


def _subsets(n, budget, rng):
    """Sample distinct subsets, keeping whole runs without duplicate copies."""
    if n < 3:
        return
    size = max(2, 3*n // 4)
    if comb(n, size) <= budget:
        yield from combinations(range(n), size)
        return
    seen = set()
    while len(seen) < budget:
        indices = tuple(sorted(rng.sample(range(n), size)))
        if indices not in seen:
            seen.add(indices)
            yield indices


def _shuffle_response(rows, y, rng):
    """Shuffle raw responses within each run while fixing all references."""
    shuffled = []
    for run in rows:
        values = [row[y] for row in run]
        rng.shuffle(values)
        shuffled.append([{**row, y: v} for row, v in zip(run, values)])
    return shuffled


def _clear_lead(ranked):
    if len(ranked) < 2:
        return bool(ranked)
    first, second = (item.evaluation.score for item in ranked[:2])
    return second - first > max(1e-12, 0.05*first)


def _assess_stability(rows, gx, gy, *, x, y, seed=0, resamples=32,
                      shuffles=19, min_overlap=0.5):
    """Assess the winning pair using validated rows and candidate groups.

    Retain floor(75%) of experiments (at least two) per subset. The seed
    controls subset sampling and a separate stream of response permutations.
    Unsupported and ambiguous subsets count against stability. Each shuffle
    competes with the original using its own best pair, not a fixed axis pair.

    Flag fewer than four subsets, <75% clear wins, close alternatives,
    normalized error >0.20, or >5% competitive controls after adding one to
    both counts. Count unscorable controls conservatively as competitive.
    With fewer than 19 shuffles even zero competitive controls cannot
    clear the 5% threshold. These are screening heuristics. Shuffling
    assumes exchangeability within each run and can break serial dependence.
    The comparison provides neither a calibrated significance level nor
    external validation.
    """
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    for count in (resamples, shuffles):
        if type(count) is not int or count < 1:
            raise ValueError("Resample and shuffle counts must be positive integers")

    gx, gy = tuple(gx), tuple(gy)

    def rank(sample):
        xs = _valid_axes(sample, gx, axis=x, predictor=True)
        ys = _valid_axes(sample, gy, axis=y, predictor=False)
        try:
            return _rank_axes(xs, ys, limit=2, min_overlap=min_overlap)
        except _NoValidAxis:
            return []

    ranked = rank(rows)
    if not ranked:
        return _Evidence(None, 0, 0, 0, (), ("no supported axis pair",))
    best = ranked[0]
    rng = Random(seed)
    controls = Random(rng.getrandbits(128))
    subsets = wins = unsupported = 0
    for indices in _subsets(len(rows), resamples, rng):
        subsets += 1
        trial = rank([rows[i] for i in indices])
        if not trial:
            unsupported += 1
        elif (_clear_lead(trial) and trial[0].x_group == best.x_group
              and trial[0].y_group == best.y_group):
            wins += 1

    scores = []
    for _ in range(shuffles):
        trial = rank(_shuffle_response(rows, y, controls))
        scores.append(trial[0].evaluation.score if trial else None)

    score = best.evaluation.score
    competitive = sum(s is None or s <= score or isclose(s, score, abs_tol=1e-12)
                      for s in scores)
    warnings = []
    if not _clear_lead(ranked):
        warnings.append("ambiguous axis selection")
    if subsets < 4:
        warnings.append("too few distinct subsets")
    if wins < 0.75*subsets:
        warnings.append("unstable axis selection")
    if best.evaluation.error > 0.20:
        warnings.append("large normalized prediction error")
    if shuffles < 19:
        warnings.append("too few shuffled controls")
    elif (competitive + 1)/(shuffles + 1) > 0.05:
        warnings.append("insufficient separation from shuffled controls")
    return _Evidence(best, subsets, wins, unsupported, tuple(scores), tuple(warnings))
