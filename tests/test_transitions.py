"""
Verify transition probabilities, payoff conventions, and mutation topology.
"""

import math

import numpy as np
import pytest

from alpharank import MultiPopulationGame, SymmetricGame, transition_matrix


def test_symmetric_hand_calculated_matrix():
    # Diagonal payoffs do not enter the local pairwise comparison.
    game = SymmetricGame([[100, 0], [1, -100]])
    actual = transition_matrix(game, alpha=math.log(2), m=2)
    np.testing.assert_allclose(actual, [[1 / 3, 2 / 3], [1 / 3, 2 / 3]])


def test_asymmetric_hand_calculated_matrix():
    game = MultiPopulationGame(([[0, 2], [1, 0]], [[0, 1], [2, 0]]))
    actual = transition_matrix(game, alpha=math.log(2), m=2)
    expected = [
        [1 / 3, 1 / 3, 1 / 3, 0],
        [1 / 6, 11 / 15, 0, 1 / 10],
        [1 / 6, 0, 11 / 15, 1 / 10],
        [0, 2 / 5, 2 / 5, 1 / 5],
    ]
    np.testing.assert_allclose(actual, expected, atol=1e-15, rtol=1e-14)


@pytest.mark.parametrize("shape", [(2, 3), (2, 1, 3), (1, 4)])
def test_neutral_mutation_weights_with_unequal_strategy_counts(shape):
    game = MultiPopulationGame(tuple(np.zeros(shape) for _ in shape))
    actual = transition_matrix(game, alpha=5, m=10)
    degree = sum(n - 1 for n in shape)
    for i, resident in enumerate(game.profiles):
        for j, mutant in enumerate(game.profiles):
            changes = sum(a != b for a, b in zip(resident, mutant))
            expected = 0.9 if changes == 0 else 1 / (10 * degree) if changes == 1 else 0
            assert actual[i, j] == pytest.approx(expected)


def test_zero_alpha_ignores_payoffs():
    game = SymmetricGame([[0, 10, -2], [-4, 3, 8], [5, -7, 1]])
    actual = transition_matrix(game, alpha=0, m=5)
    np.testing.assert_allclose(actual, [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])


@pytest.mark.parametrize("shape", [(3,), (2, 3), (2, 3, 2)])
def test_random_games_are_stochastic_with_only_unilateral_transitions(shape):
    rng = np.random.default_rng(17)
    game = MultiPopulationGame(tuple(rng.normal(size=shape) for _ in shape))
    matrix = transition_matrix(game, alpha=0.7, m=10)
    assert matrix.dtype == np.float64
    assert np.isfinite(matrix).all()
    assert (matrix >= 0).all()
    np.testing.assert_allclose(matrix.sum(axis=1), 1, atol=1e-12, rtol=0)
    for i, source in enumerate(game.profiles):
        for j, target in enumerate(game.profiles):
            changes = sum(a != b for a, b in zip(source, target))
            if changes > 1:
                assert matrix[i, j] == 0
            elif changes == 1:
                assert matrix[i, j] > 0


@pytest.mark.parametrize("game", [SymmetricGame([[4]]), MultiPopulationGame(([[4]], [[2]]))])
def test_single_state_and_parameter_validation(game):
    np.testing.assert_array_equal(transition_matrix(game, alpha=1, m=2), [[1]])
    with pytest.raises(ValueError):
        transition_matrix(game, alpha=-1, m=2)
    with pytest.raises(ValueError):
        transition_matrix(game, alpha=1, m=1)


def test_underflow_warning_propagates():
    game = SymmetricGame([[0, 0], [1000, 0]])
    with pytest.warns(RuntimeWarning, match="Fixation probability underflowed"):
        matrix = transition_matrix(game, alpha=1, m=50)
    np.testing.assert_array_equal(matrix, [[0, 1], [0, 1]])


def test_weighting_underflow_is_reported():
    game = SymmetricGame([[0, 745, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    with pytest.warns(RuntimeWarning, match="after mutation weighting"):
        matrix = transition_matrix(game, alpha=1, m=2)
    assert matrix[0, 1] == 0


def test_overflowing_payoff_difference_is_rejected():
    game = SymmetricGame([[0, -1e308], [1e308, 0]])
    with pytest.raises(ValueError, match="payoff difference overflowed"):
        transition_matrix(game, alpha=1, m=2)


def test_reject_raw_matrix():
    with pytest.raises(TypeError, match="game must be"):
        transition_matrix([[0, 1], [1, 0]], alpha=1, m=2)
