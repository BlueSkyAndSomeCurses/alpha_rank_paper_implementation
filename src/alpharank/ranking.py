"""
Stationary distributions and labeled rankings for finite evolutionary chains.
"""

from dataclasses import dataclass
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csr_matrix, issparse
from scipy.sparse.linalg import LinearOperator, onenormest, splu

from alpharank.fixation import _finite_real
from alpharank.games import MultiPopulationGame, SymmetricGame
from alpharank.graphs import graph_components
from alpharank.transitions import transition_matrix


@dataclass(frozen=True)
class SolverDiagnostics:
    """
    Numerical checks for the normalized linear-system solution.
    """

    residual_l1: float
    normalization_error: float
    minimum_probability: float
    condition_number: float
    strongly_connected_components: int
    clipped_negative_mass: float
    solver: str = "dense"
    condition_norm: str = "2"
    factor_nnz: int | None = None


@dataclass(frozen=True, eq=False)
class StationaryResult:
    """
    State-ordered probabilities and diagnostics; probabilities are read-only.
    """

    probabilities: NDArray[np.float64]
    diagnostics: SolverDiagnostics


@dataclass(frozen=True)
class RankingEntry:
    """
    A strategy or joint profile with its score and competition rank.
    """

    rank: int
    profile: tuple[int, ...]
    labels: tuple[str, ...]
    score: float


@dataclass(frozen=True, eq=False)
class RankingResult:
    """
    Joint-state ranking and per-population marginal probability summaries.

    Marginals follow each population's original strategy order. They summarize
    the joint distribution and are not separate Alpha-Rank computations.
    """

    stationary: StationaryResult
    rankings: tuple[RankingEntry, ...]
    marginals: tuple[NDArray[np.float64], ...]
    marginal_labels: tuple[tuple[str, ...], ...]


def stationary_distribution(matrix: ArrayLike | csr_matrix) -> StationaryResult:
    """
    Solve C.T @ pi = pi with sum(pi) = 1 for a dense or sparse stochastic matrix.

    Reject invalid matrices and chains with multiple closed communicating
    classes, whose stationary distribution is not unique. A reducible chain
    with one closed class is supported with a warning. Periodicity is allowed.

    Form the balance diagonal from off-diagonal row sums to avoid subtracting
    nearly equal numbers for sticky states. Replace the last balance equation
    with normalization and solve directly. Warn if its condition number exceeds
    1e12; a small residual alone does not establish accuracy in that case.
    Clip negative roundoff only within 1e-12 and require final L1 residual <=1e-10.

    Sparse inputs use sparse LU without a dense conversion. Their diagnostics
    report an estimated 1-norm condition number (a lower bound), rather than the
    dense solver's 2-norm condition number. Sparse LU can introduce substantial
    fill-in; factor_nnz reports combined nonzeros in L and U.
    """
    sparse = issparse(matrix)
    if sparse:
        if matrix.dtype.kind not in "iuf":
            raise ValueError("matrix must contain real numbers")
        chain = csr_matrix(matrix, dtype=np.float64, copy=True)
        chain.sum_duplicates()
        chain.eliminate_zeros()
        values = chain.data
    else:
        raw = np.asarray(matrix)
        if raw.dtype.kind not in "iuf":
            raise ValueError("matrix must contain real numbers")
        chain = np.array(raw, dtype=np.float64, copy=True)
        values = chain
    if chain.ndim != 2 or chain.shape[0] != chain.shape[1] or chain.shape[0] == 0:
        raise ValueError("matrix must be nonempty and square")
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("matrix entries must be finite probabilities in [0, 1]")
    if not np.allclose(chain.sum(axis=1), 1, atol=1e-12, rtol=0):
        raise ValueError("matrix rows must sum to one")

    components = graph_components(chain)
    component_count = len(components.components)
    if len(components.sinks) != 1:
        raise ValueError("stationary distribution is not unique: multiple closed classes")
    if component_count > 1:
        warnings.warn(
            "Transition matrix is reducible with one closed class; check for numerical underflow.",
            RuntimeWarning,
            stacklevel=2,
        )

    balance = chain.copy()
    factor_nnz = None
    if sparse:
        balance.setdiag(0)
        balance.eliminate_zeros()
        balance.setdiag(-np.asarray(balance.sum(axis=1)).ravel())
        system = balance.T.tolil()
        system[-1, :] = np.ones(chain.shape[0])
        system = system.tocsc()
        system.eliminate_zeros()
        try:
            factor = splu(system)
        except RuntimeError as exc:
            raise np.linalg.LinAlgError("sparse stationary system is singular") from exc
        inverse = LinearOperator(
            system.shape, matvec=factor.solve,
            rmatvec=lambda vector: factor.solve(vector, trans="T"), dtype=np.float64,
        )
        norm = float(abs(system).sum(axis=0).max())
        condition = norm * float(onenormest(inverse, t=1))
        factor_nnz = int(factor.L.nnz + factor.U.nnz)
    else:
        np.fill_diagonal(balance, 0)
        np.fill_diagonal(balance, -balance.sum(axis=1))
        system = balance.T.copy()
        system[-1] = 1
        condition = float(np.linalg.cond(system))
    rhs = np.zeros(chain.shape[0])
    rhs[-1] = 1
    if not np.isfinite(condition) or condition > 1e12:
        warnings.warn(
            "Stationary system is ill-conditioned; small residuals do not guarantee accurate scores.",
            RuntimeWarning,
            stacklevel=2,
        )
    probabilities = factor.solve(rhs) if sparse else np.linalg.solve(system, rhs)
    if not np.isfinite(probabilities).all() or probabilities.min() < -1e-12:
        raise ArithmeticError("stationary solver returned invalid probabilities")
    clipped_mass = float(-probabilities[probabilities < 0].sum())
    probabilities = np.maximum(probabilities, 0)
    total = probabilities.sum()
    if total <= 0 or not np.isfinite(total):
        raise ArithmeticError("stationary solver returned invalid total mass")
    probabilities /= total
    residual = float(np.linalg.norm(chain.T @ probabilities - probabilities, ord=1))
    if residual > 1e-10:
        raise ArithmeticError(f"stationary residual {residual} exceeds tolerance")
    diagnostics = SolverDiagnostics(
        residual_l1=residual,
        normalization_error=float(abs(probabilities.sum() - 1)),
        minimum_probability=float(probabilities.min()),
        condition_number=condition,
        strongly_connected_components=int(component_count),
        clipped_negative_mass=clipped_mass,
        solver="sparse_lu" if sparse else "dense",
        condition_norm="1-estimate" if sparse else "2",
        factor_nnz=factor_nnz,
    )
    probabilities.setflags(write=False)
    return StationaryResult(probabilities, diagnostics)


def rank_game(
    game: SymmetricGame | MultiPopulationGame,
    *,
    alpha: float,
    m: int,
    tie_atol: float = 1e-10,
    sparse: bool = False,
) -> RankingResult:
    """
    Rank strategies or joint profiles at a specified finite selection intensity.

    Scores are sorted descending, with original profile order for exact ties.
    Scores within tie_atol of the highest score in a tie group share a
    competition rank (1, 1, 3). Compare against the group leader to avoid
    chaining approximate ties. Scores are never rounded or averaged.
    Use sweep_alpha to compare these results across selection intensities.
    sparse=True uses CSR construction and sparse LU stationary solving.
    """
    tolerance = _finite_real(tie_atol, "tie_atol")
    if tolerance < 0:
        raise ValueError("tie_atol must be nonnegative")
    stationary = stationary_distribution(transition_matrix(game, alpha=alpha, m=m, sparse=sparse))
    scores = stationary.probabilities
    labels = (
        (game.strategy_labels,) if isinstance(game, SymmetricGame) else game.strategy_labels
    )
    profiles = game.profiles
    entries = []
    leader_score = None
    rank = 0
    for position, state in enumerate(np.argsort(-scores, kind="stable"), start=1):
        score = float(scores[state])
        if leader_score is None or leader_score - score > tolerance:
            rank = position
            leader_score = score
        profile = profiles.decode(state)
        entries.append(RankingEntry(
            rank=rank,
            profile=profile,
            labels=tuple(labels[k][strategy] for k, strategy in enumerate(profile)),
            score=score,
        ))

    joint = scores.reshape(profiles.strategy_counts)
    marginals = []
    for player in range(joint.ndim):
        axes = tuple(k for k in range(joint.ndim) if k != player)
        marginal = np.array(joint.sum(axis=axes), copy=True)
        marginal.setflags(write=False)
        marginals.append(marginal)
    return RankingResult(stationary, tuple(entries), tuple(marginals), labels)
