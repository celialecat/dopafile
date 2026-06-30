"""Black-box search strategies for closed-loop optimisation.

The optimisers in :mod:`dopafile.optimization` need to find the edit
parameters that maximise an *expensive* objective (each evaluation runs
the full Tribe V2 forward pass).  We therefore use sample-efficient,
derivative-free search that treats the objective as a black box.

Two strategies are provided:

* :func:`hill_climb` -- coordinate-ascent / pattern search.  Starting
  from an initial point it probes ``+/- step`` along each coordinate,
  moves to the best improving neighbour, and shrinks the step when no
  neighbour improves.  Deterministic and very sample-efficient for the
  smooth, low-dimensional photometric edit space.

* :func:`random_search` -- uniform sampling within bounds.  A simple,
  embarrassingly-parallel baseline used as a fallback and for
  benchmarking.

Both return a :class:`SearchResult` carrying the best parameters, its
objective value, and the full evaluation history (for explainability and
for plotting optimisation traces).
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field

# An objective maps a parameter dict to a scalar score (higher is better).
Objective = Callable[[dict[str, float]], float]


@dataclass
class SearchResult:
    """Outcome of a black-box search."""

    best_params: dict[str, float]
    best_score: float
    init_score: float
    n_evaluations: int
    history: list[tuple[dict[str, float], float]] = field(default_factory=list)

    @property
    def gain(self) -> float:
        return self.best_score - self.init_score


def _clip(value: float, bounds: tuple[float, float]) -> float:
    lo, hi = bounds
    return max(lo, min(hi, value))


def hill_climb(
    objective: Objective,
    init: dict[str, float],
    bounds: dict[str, tuple[float, float]],
    step: float = 0.15,
    min_step: float = 0.02,
    max_evaluations: int = 40,
) -> SearchResult:
    """Coordinate-ascent search over a bounded continuous parameter space.

    Parameters
    ----------
    objective:
        Black-box function to *maximise*.
    init:
        Starting parameter dict (also defines which keys are searched).
    bounds:
        Per-parameter ``(low, high)`` limits.
    step:
        Initial relative step size for each coordinate probe.
    min_step:
        Search stops once the step shrinks below this.
    max_evaluations:
        Hard cap on objective evaluations (each is a Tribe V2 pass).
    """
    current = dict(init)
    cache: dict[tuple[float, ...], float] = {}
    history: list[tuple[dict[str, float], float]] = []
    keys = list(init)

    def evaluate(params: dict[str, float]) -> float:
        key = tuple(round(params[k], 4) for k in keys)
        if key in cache:
            return cache[key]
        value = objective(params)
        cache[key] = value
        history.append((dict(params), value))
        return value

    init_score = evaluate(current)
    best_score = init_score
    n_evals = 1

    cur_step = step
    while cur_step >= min_step and n_evals < max_evaluations:
        improved = False
        for key in keys:
            if key not in bounds:
                continue
            for direction in (+1.0, -1.0):
                if n_evals >= max_evaluations:
                    break
                candidate = dict(current)
                candidate[key] = _clip(
                    current[key] + direction * cur_step, bounds[key]
                )
                if abs(candidate[key] - current[key]) < 1e-6:
                    continue
                value = evaluate(candidate)
                n_evals += 1
                if value > best_score:
                    best_score = value
                    current = candidate
                    improved = True
        if not improved:
            cur_step /= 2.0

    return SearchResult(
        best_params=current,
        best_score=best_score,
        init_score=init_score,
        n_evaluations=n_evals,
        history=history,
    )


def random_search(
    objective: Objective,
    init: dict[str, float],
    bounds: dict[str, tuple[float, float]],
    n_evaluations: int = 25,
    seed: int = 0,
) -> SearchResult:
    """Uniform random search baseline over the bounded parameter space."""
    rng = random.Random(seed)
    history: list[tuple[dict[str, float], float]] = []

    init_score = objective(init)
    history.append((dict(init), init_score))
    best_params = dict(init)
    best_score = init_score

    for _ in range(max(0, n_evaluations - 1)):
        candidate = dict(init)
        for key in init:
            if key in bounds:
                lo, hi = bounds[key]
                candidate[key] = rng.uniform(lo, hi)
        value = objective(candidate)
        history.append((dict(candidate), value))
        if value > best_score:
            best_score = value
            best_params = candidate

    return SearchResult(
        best_params=best_params,
        best_score=best_score,
        init_score=init_score,
        n_evaluations=len(history),
        history=history,
    )
