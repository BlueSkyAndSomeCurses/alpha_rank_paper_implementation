"""
Dense evolutionary transition matrices for both supported game modes.
"""

import math
import warnings

import numpy as np
from numpy.typing import NDArray

from alpharank.fixation import fixation_probability
from alpharank.games import MultiPopulationGame, SymmetricGame


def transition_matrix(
    game: SymmetricGame | MultiPopulationGame, *, alpha: float, m: int
) -> NDArray[np.float64]:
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

    The dense output requires O(N**2) storage for N states. Underflow warnings
    from fixation calculations propagate; scaling-induced underflow also
    emits RuntimeWarning. Overflowing payoff differences raise ValueError.
    """
    if not isinstance(game, (SymmetricGame, MultiPopulationGame)):
        raise TypeError("game must be a SymmetricGame or MultiPopulationGame")
    # Validate parameters even when no mutation is possible.
    fixation_probability(0.0, alpha=alpha, m=m)
    profiles = game.profiles
    matrix = np.zeros((profiles.size, profiles.size), dtype=np.float64)
    neighbor_count = sum(n - 1 for n in profiles.strategy_counts)
    if neighbor_count == 0:
        matrix[0, 0] = 1.0
        return matrix
    eta = 1.0 / neighbor_count

    for source, resident in enumerate(profiles):
        outgoing = []
        for player, count in enumerate(profiles.strategy_counts):
            for strategy in range(count):
                if strategy == resident[player]:
                    continue
                mutant = resident[:player] + (strategy,) + resident[player + 1 :]
                if isinstance(game, SymmetricGame):
                    new_payoff = float(game.payoffs[strategy, resident[0]])
                    old_payoff = float(game.payoffs[resident[0], strategy])
                else:
                    new_payoff = float(game.payoffs[player][mutant])
                    old_payoff = float(game.payoffs[player][resident])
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
                        RuntimeWarning,
                        stacklevel=2,
                    )
                matrix[source, profiles.encode(mutant)] = probability
                outgoing.append(probability)

        diagonal = 1.0 - math.fsum(outgoing)
        if diagonal < -1e-12:
            raise ArithmeticError("outgoing transition probabilities exceed one")
        # Remove only a possible negative rounding error in the remainder.
        matrix[source, source] = max(0.0, diagonal)
    return matrix
