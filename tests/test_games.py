"""
Check payoff conventions, malformed inputs, and profile indexing.
"""

import numpy as np
import pytest

from alpharank import MultiPopulationGame, ProfileSpace, SymmetricGame


@pytest.mark.parametrize("shape", [(1,), (3,), (2, 3), (2, 1, 3), (2, 3, 4)])
def test_profile_order_and_round_trips(shape):
    space = ProfileSpace(shape)
    expected = list(np.ndindex(shape))
    assert list(space) == expected
    assert space.size == len(expected)
    for state, profile in enumerate(expected):
        assert space.encode(profile) == state
        assert space.decode(state) == profile


@pytest.mark.parametrize("counts", [(), (0,), (-1, 2), (2.0,), (True,)])
def test_invalid_strategy_counts(counts):
    with pytest.raises(ValueError):
        ProfileSpace(counts)


@pytest.mark.parametrize("profile", [(), (0,), (0, 0, 0), (-1, 0), (2, 0), (0, 3), (0.0, 1), (False, 1)])
def test_invalid_profiles(profile):
    with pytest.raises(ValueError):
        ProfileSpace((2, 3)).encode(profile)


@pytest.mark.parametrize("state", [-1, 6, 1.0, True])
def test_invalid_state_indices(state):
    with pytest.raises(ValueError):
        ProfileSpace((2, 3)).decode(state)


def test_numpy_integer_indices():
    space = ProfileSpace((np.int64(2), 3))
    assert space.encode((np.int64(1), 2)) == 5
    assert space.decode(np.int64(5)) == (1, 2)


def test_symmetric_payoffs_need_not_be_symmetric_matrix():
    source = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
    game = SymmetricGame(source, ("R", "P", "S"))
    assert game.profiles.size == 3
    assert game.payoffs[0, 1] == -1
    assert game.payoffs[1, 0] == 1
    assert game.payoffs.dtype == np.float64
    source[0, 1] = 99
    assert game.payoffs[0, 1] == -1
    with pytest.raises(ValueError):
        game.payoffs[0, 1] = 0


def test_unequal_strategy_counts_and_axis_convention():
    row = np.arange(6).reshape(2, 3)
    column = row + 10
    game = MultiPopulationGame((row, column), (("A", "B"), ("X", "Y", "Z")))
    assert game.profiles.strategy_counts == (2, 3)
    assert game.profiles.size == 6
    assert game.payoffs[0][1, 2] == 5
    assert game.payoffs[1][1, 2] == 15
    column[1, 2] = 99
    assert game.payoffs[1][1, 2] == 15
    assert not game.payoffs[1].flags.writeable


def test_three_players_and_default_labels():
    game = MultiPopulationGame(tuple(np.zeros((2, 1, 3)) for _ in range(3)))
    assert game.profiles.size == 6
    assert game.strategy_labels == (("0", "1"), ("0",), ("0", "1", "2"))
    assert SymmetricGame([[0]]).strategy_labels == ("0",)


@pytest.mark.parametrize("payoffs", [[], [1, 2], [[1, 2]], [[np.nan]], [[np.inf]], [[1j]], [["1"]], [[True]]])
def test_invalid_symmetric_payoffs(payoffs):
    with pytest.raises(ValueError):
        SymmetricGame(payoffs)


@pytest.mark.parametrize("payoffs", [(), (np.zeros((2, 2)),), (np.zeros((2, 3)), np.zeros((3, 2))), (np.zeros((0, 2)), np.zeros((0, 2))), (np.zeros((2, 2)), np.full((2, 2), np.nan))])
def test_invalid_multiplayer_payoffs(payoffs):
    with pytest.raises(ValueError):
        MultiPopulationGame(payoffs)


@pytest.mark.parametrize("labels", [("A",), ("A", "A"), ("A", " "), ("A", 1)])
def test_invalid_labels(labels):
    with pytest.raises(ValueError):
        SymmetricGame(np.zeros((2, 2)), labels)
    with pytest.raises(ValueError):
        MultiPopulationGame((np.zeros((2, 2)),) * 2, (labels, ("X", "Y")))


def test_missing_population_labels():
    with pytest.raises(ValueError):
        MultiPopulationGame((np.zeros((2, 2)),) * 2, (("A", "B"),))
