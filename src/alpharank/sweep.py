"""
Finite-alpha sweeps with explicit stability and numerical reliability records.
"""

from dataclasses import asdict, dataclass
import json
import math
from operator import index
from pathlib import Path
import warnings

import numpy as np

from alpharank.fixation import _finite_real, fixation_probability
from alpharank.games import MultiPopulationGame, SymmetricGame
from alpharank.ranking import RankingResult, rank_game


@dataclass(frozen=True)
class SweepPoint:
    """
    One attempted alpha, including failures and comparisons with its predecessor.
    """

    alpha: float
    result: RankingResult | None
    warnings: tuple[str, ...]
    error: str | None
    score_change_linf: float | None
    ranks_changed: bool | None

    @property
    def reliable(self) -> bool:
        """
        Treat every numerical warning or failure as unsuitable for selection.
        """
        return self.result is not None and not self.warnings and self.error is None


@dataclass(frozen=True)
class SweepResult:
    """
    Complete sweep and stable windows, expressed as inclusive point indices.

    Selection requires a stable window ending at the final sampled alpha.
    Earlier plateaus never justify selection after later instability or failure.
    Stability is a finite-grid heuristic, not proof of the infinite-alpha limit.
    """

    points: tuple[SweepPoint, ...]
    stable_windows: tuple[tuple[int, int], ...]
    selected_index: int | None
    status: str
    m: int
    score_atol: float
    tie_atol: float
    stable_points: int
    sparse: bool = False

    @property
    def selected_alpha(self) -> float | None:
        """
        Return the selected finite alpha, if the final window is reliable and stable.
        """
        return None if self.selected_index is None else self.points[self.selected_index].alpha

    def write_json(self, path: str | Path) -> None:
        """
        Save every attempt, score, rank, marginal, and diagnostic as strict JSON.

        Nonfinite diagnostics are represented as null; warning text is retained.
        Parent directories are created if needed. An existing file is overwritten.
        """
        def clean(value):
            if isinstance(value, float) and not math.isfinite(value):
                return None
            if isinstance(value, np.ndarray):
                return clean(value.tolist())
            if isinstance(value, dict):
                return {key: clean(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [clean(item) for item in value]
            return value

        payload = clean(asdict(self))
        payload["schema_version"] = 1
        payload["selected_alpha"] = self.selected_alpha
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _positive_integer(value, name: str, minimum: int) -> int:
    """
    Validate count parameters without accepting booleans or fractional values.
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    try:
        value = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def geometric_alphas(start: float, stop: float, *, num: int = 40) -> tuple[float, ...]:
    """
    Return a strictly increasing positive geometric grid including both endpoints.
    """
    start = _finite_real(start, "start")
    stop = _finite_real(stop, "stop")
    num = _positive_integer(num, "num", 2)
    if not 0 < start < stop:
        raise ValueError("require 0 < start < stop")
    grid = tuple(float(value) for value in np.geomspace(start, stop, num=num))
    if any(a >= b for a, b in zip(grid, grid[1:])):
        raise ValueError("alpha grid is not distinguishable at float64 precision")
    return grid


def _ranks(result: RankingResult) -> tuple[int, ...]:
    """
    Compare ranks in profile order, independently of sorting noise among ties.
    """
    return tuple(entry.rank for entry in sorted(result.rankings, key=lambda entry: entry.profile))


def sweep_alpha(
    game: SymmetricGame | MultiPopulationGame,
    alphas,
    *,
    m: int,
    score_atol: float = 1e-6,
    tie_atol: float = 1e-10,
    stable_points: int = 4,
    sparse: bool = False,
) -> SweepResult:
    """
    Evaluate the entire increasing alpha grid, without stopping at an early plateau.

    Each stable window needs stable_points consecutive warning-free results,
    identical profile ranks, and a per-state score range <= score_atol across
    the whole window. This prevents small successive changes hiding drift.
    Selection uses the last alpha only when its trailing window passes.

    Invalid input fails immediately. Numerical failures at an alpha are recorded
    and the sweep continues. Status is stable, numerical_limit (an unreliable
    final window), or not_stable. No status proves asymptotic convergence.
    sparse=True uses CSR matrices and sparse LU for each point.
    """
    if not isinstance(game, (SymmetricGame, MultiPopulationGame)):
        raise TypeError("game must be a SymmetricGame or MultiPopulationGame")
    if not isinstance(sparse, bool):
        raise ValueError("sparse must be a boolean")
    fixation_probability(0, alpha=0, m=m)
    score_atol = _finite_real(score_atol, "score_atol")
    tie_atol = _finite_real(tie_atol, "tie_atol")
    if score_atol < 0 or tie_atol < 0:
        raise ValueError("tolerances must be nonnegative")
    stable_points = _positive_integer(stable_points, "stable_points", 2)
    grid = tuple(_finite_real(alpha, "alpha") for alpha in alphas)
    if len(grid) < stable_points:
        raise ValueError("alpha grid must contain at least stable_points values")
    if grid[0] < 0 or any(a >= b for a, b in zip(grid, grid[1:])):
        raise ValueError("alphas must be nonnegative and strictly increasing")

    points = []
    windows = []
    for alpha in grid:
        result = None
        error = None
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            try:
                result = rank_game(game, alpha=alpha, m=m, tie_atol=tie_atol, sparse=sparse)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                error = f"{type(exc).__name__}: {exc}"
        messages = tuple(dict.fromkeys(str(item.message) for item in captured))
        change = None
        ranks_changed = None
        if result is not None and points and points[-1].result is not None:
            previous = points[-1].result
            change = float(np.max(abs(result.stationary.probabilities - previous.stationary.probabilities)))
            ranks_changed = _ranks(result) != _ranks(previous)
        points.append(SweepPoint(alpha, result, messages, error, change, ranks_changed))
        window = points[-stable_points:]
        if len(window) == stable_points and all(point.reliable for point in window):
            scores = np.stack([point.result.stationary.probabilities for point in window])
            unchanged = all(_ranks(point.result) == _ranks(window[0].result) for point in window)
            if unchanged and np.max(np.ptp(scores, axis=0)) <= score_atol:
                windows.append((len(points) - stable_points, len(points) - 1))

    selected = len(points) - 1 if windows and windows[-1][1] == len(points) - 1 else None
    status = "stable" if selected is not None else (
        "numerical_limit" if any(not point.reliable for point in points[-stable_points:]) else "not_stable"
    )
    return SweepResult(tuple(points), tuple(windows), selected, status, int(m), score_atol, tie_atol, stable_points, sparse)
