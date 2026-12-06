"""
Alpha-Rank: evolutionary evaluation of strategies in empirical games.
"""

from alpharank.games import MultiPopulationGame, ProfileSpace, SymmetricGame
from alpharank.fixation import fixation_probability
from alpharank.transitions import transition_matrix
from alpharank.ranking import (
    RankingEntry,
    RankingResult,
    SolverDiagnostics,
    StationaryResult,
    rank_game,
    stationary_distribution,
)

__all__ = [
    "MultiPopulationGame",
    "ProfileSpace",
    "SymmetricGame",
    "fixation_probability",
    "transition_matrix",
    "RankingEntry",
    "RankingResult",
    "SolverDiagnostics",
    "StationaryResult",
    "rank_game",
    "stationary_distribution",
]
