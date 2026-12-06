"""
Check stationary solutions, diagnostics, and labeled ranking summaries.
"""

import math

import numpy as np
import pytest

from alpharank import (
    MultiPopulationGame,
    SymmetricGame,
    rank_game,
    stationary_distribution,
    transition_matrix,
)


def test_analytic_two_state_solution():
    result = stationary_distribution([[0.8, 0.2], [0.3, 0.7]])
    np.testing.assert_allclose(result.probabilities, [0.6, 0.4])
    assert result.diagnostics.residual_l1 < 1e-12
    assert result.diagnostics.normalization_error < 1e-12
    assert result.diagnostics.minimum_probability == pytest.approx(0.4)
    assert result.diagnostics.strongly_connected_components == 1
    assert result.diagnostics.clipped_negative_mass == 0
    assert not result.probabilities.flags.writeable


@pytest.mark.parametrize("matrix, expected", [
    ([[1]], [1]),
    ([[0, 1], [1, 0]], [0.5, 0.5]),
    ([[0, 1, 0], [0, 0, 1], [1, 0, 0]], [1 / 3] * 3),
])
def test_singleton_and_periodic_chains(matrix, expected):
    np.testing.assert_allclose(stationary_distribution(matrix).probabilities, expected)


def test_unique_reducible_chain_warns_and_preserves_transient_zero_mass():
    with pytest.warns(RuntimeWarning, match="reducible"):
        result = stationary_distribution([[0.5, 0.5], [0, 1]])
    np.testing.assert_allclose(result.probabilities, [0, 1], atol=1e-15)
    assert result.diagnostics.strongly_connected_components == 2


@pytest.mark.parametrize("matrix", [np.eye(2), [[1, 0, 0], [0, 1, 0], [0.5, 0.5, 0]]])
def test_multiple_closed_classes_are_rejected(matrix):
    with pytest.raises(ValueError, match="not unique"):
        stationary_distribution(matrix)


def test_ill_conditioned_chain_is_flagged_even_with_small_residual():
    with pytest.warns(RuntimeWarning, match="ill-conditioned"):
        result = stationary_distribution([[1 - 1e-14, 1e-14], [2e-14, 1 - 2e-14]])
    np.testing.assert_allclose(result.probabilities, [2 / 3, 1 / 3])
    assert result.diagnostics.condition_number > 1e12
    assert result.diagnostics.residual_l1 < 1e-10


@pytest.mark.parametrize("seed", [1, 7, 19])
def test_agrees_with_independent_eigensolver(seed):
    rng = np.random.default_rng(seed)
    game = MultiPopulationGame(tuple(rng.normal(size=(2, 3, 2)) for _ in range(3)))
    matrix = transition_matrix(game, alpha=0.3, m=5)
    values, vectors = np.linalg.eig(matrix.T)
    reference = vectors[:, np.argmin(abs(values - 1))].real
    reference /= reference.sum()
    result = stationary_distribution(matrix)
    np.testing.assert_allclose(result.probabilities, reference, atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("matrix", [
    [], [1], [[1, 0]], [[0.5, 0.2], [0.3, 0.7]],
    [[1.1, -0.1], [0.2, 0.8]], [[np.nan]], [[np.inf]], [[1j]], [["1"]],
])
def test_invalid_transition_matrices(matrix):
    with pytest.raises(ValueError):
        stationary_distribution(matrix)


def test_symmetric_ranking_labels_and_scores():
    game = SymmetricGame([[0, 0], [1, 0]], ("resident", "mutant"))
    result = rank_game(game, alpha=math.log(2), m=2)
    assert [entry.labels for entry in result.rankings] == [("mutant",), ("resident",)]
    assert [entry.profile for entry in result.rankings] == [(1,), (0,)]
    assert [entry.rank for entry in result.rankings] == [1, 2]
    np.testing.assert_allclose([entry.score for entry in result.rankings], [2 / 3, 1 / 3])
    np.testing.assert_allclose(result.marginals[0], [1 / 3, 2 / 3])
    assert result.marginal_labels == (("resident", "mutant"),)


def test_rps_tied_ranking():
    game = SymmetricGame([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], ("R", "P", "S"))
    result = rank_game(game, alpha=0.5, m=10)
    assert [entry.rank for entry in result.rankings] == [1, 1, 1]
    np.testing.assert_allclose(result.stationary.probabilities, [1 / 3] * 3)


def test_multiplayer_marginals_with_unequal_strategy_counts():
    # Player 0 independently prefers strategy 1; player 1 is indifferent.
    game = MultiPopulationGame(
        (np.array([[0, 0, 0], [1, 1, 1]]), np.zeros((2, 3))),
        (("A", "B"), ("X", "Y", "Z")),
    )
    result = rank_game(game, alpha=math.log(2), m=2)
    np.testing.assert_allclose(result.stationary.probabilities, [1 / 9] * 3 + [2 / 9] * 3)
    np.testing.assert_allclose(result.marginals[0], [1 / 3, 2 / 3])
    np.testing.assert_allclose(result.marginals[1], [1 / 3] * 3)
    assert [entry.rank for entry in result.rankings] == [1, 1, 1, 4, 4, 4]
    assert {entry.labels for entry in result.rankings[:3]} == {("B", "X"), ("B", "Y"), ("B", "Z")}
    assert result.marginal_labels == game.strategy_labels
    assert all(not marginal.flags.writeable for marginal in result.marginals)


def test_approximate_ties_compare_with_group_leader(monkeypatch):
    scores = np.array([0.4, 0.35, 0.25])
    monkeypatch.setattr("alpharank.ranking.transition_matrix", lambda *a, **kw: np.tile(scores, (3, 1)))
    result = rank_game(SymmetricGame(np.zeros((3, 3))), alpha=1, m=2, tie_atol=0.11)
    assert [entry.rank for entry in result.rankings] == [1, 1, 3]
    np.testing.assert_allclose([entry.score for entry in result.rankings], scores)


def test_single_strategy_ranking():
    result = rank_game(SymmetricGame([[0]], ("only",)), alpha=1, m=2)
    assert result.rankings[0].rank == 1
    assert result.rankings[0].score == 1
    np.testing.assert_array_equal(result.marginals[0], [1])


@pytest.mark.parametrize("tolerance", [-1, math.nan, math.inf, True])
def test_invalid_tie_tolerance(tolerance):
    with pytest.raises(ValueError):
        rank_game(SymmetricGame([[0]]), alpha=1, m=2, tie_atol=tolerance)
