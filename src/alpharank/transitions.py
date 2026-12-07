"""
Dense and sparse evolutionary transition matrices for both supported game modes.
"""

import math
import warnings

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from alpharank.fixation import fixation_probability
from alpharank.games import MultiPopulationGame, SymmetricGame


def _deviations(game, resident):
    """
    Yield unilateral mutant profiles and their mutant/resident payoff comparison.
    """
    for player, count in enumerate(game.profiles.strategy_counts):
        for strategy in range(count):
            if strategy == resident[player]:
                continue
            mutant = resident[:player] + (strategy,) + resident[player + 1 :]
            if isinstance(game, SymmetricGame):
                new = float(game.payoffs[strategy, resident[0]])
                old = float(game.payoffs[resident[0], strategy])
            else:
                new = float(game.payoffs[player][mutant])
                old = float(game.payoffs[player][resident])
            yield mutant, new, old


def transition_matrix(
    game: SymmetricGame | MultiPopulationGame, *, alpha: float, m: int,
    sparse: bool = False,
) -> NDArray[np.float64] | csr_matrix:
    """
    Build the row-stochastic matrix C from Eq. (10) and Appendix 5.3.

    C[i, j] is the probability of moving from resident state i to mutant
    state j. State order follows game.profiles. Symmetric mode compares
    M[mutant, resident] with M[resident, mutant]. Multi-population mode
    compares the deviating player's payoffs at the two joint profiles.

    Only one population changes per transition. Each possible unilateral
    mutation has weight eta = 1 / sum_k(n_k - 1), rather than equal weight
    per population. Diagonals contain the remaining probability. A game
    with only one state returns [[1.0]], after validating alpha and m.

    sparse=True builds CSR directly in O(N * (1 + sum_k(n_k - 1))) storage,
    without allocating a dense matrix. The default dense output requires O(N**2)
    storage for N states. Underflow warnings
    from fixation calculations propagate; scaling-induced underflow also
    emits RuntimeWarning. Overflowing payoff differences raise ValueError.
    """
    if not isinstance(game, (SymmetricGame, MultiPopulationGame)):
        raise TypeError("game must be a SymmetricGame or MultiPopulationGame")
    if not isinstance(sparse, bool):
        raise ValueError("sparse must be a boolean")
    # Validate parameters even when no mutation is possible.
    fixation_probability(0.0, alpha=alpha, m=m)
    profiles = game.profiles
    matrix = None if sparse else np.zeros((profiles.size, profiles.size), dtype=np.float64)
    data, indices, indptr = [], [], [0]
    neighbor_count = sum(n - 1 for n in profiles.strategy_counts)
    if neighbor_count == 0:
        return csr_matrix([[1.0]]) if sparse else np.ones((1, 1))
    eta = 1.0 / neighbor_count

    for source, resident in enumerate(profiles):
        outgoing = []
        for mutant, new_payoff, old_payoff in _deviations(game, resident):
            advantage = new_payoff - old_payoff
            if not math.isfinite(advantage):
                raise ValueError(
                    f"payoff difference overflowed for transition {resident} -> {mutant}"
                )
            fixation = fixation_probability(advantage, alpha=alpha, m=m)
            probability = eta * fixation
            if fixation > 0 and probability == 0:
                warnings.warn(
                    "Transition probability underflowed to zero after mutation weighting.",
                    RuntimeWarning, stacklevel=2,
                )
            target = profiles.encode(mutant)
            if sparse:
                if probability > 0:
                    indices.append(target)
                    data.append(probability)
            else:
                matrix[source, target] = probability
            outgoing.append(probability)

        diagonal = 1.0 - math.fsum(outgoing)
        if diagonal < -1e-12:
            raise ArithmeticError("outgoing transition probabilities exceed one")
        # Remove only a possible negative rounding error in the remainder.
        if sparse:
            if diagonal > 0:
                indices.append(source)
                data.append(diagonal)
            indptr.append(len(data))
        else:
            matrix[source, source] = max(0.0, diagonal)
    if sparse:
        matrix = csr_matrix((data, indices, indptr), shape=(profiles.size, profiles.size))
        matrix.sort_indices()
    return matrix
