"""
Validate sparse equivalence, graph semantics, and sparse solver edge cases.
"""

import numpy as np
import pytest
from scipy.sparse import csr_array, csr_matrix, csc_matrix

from alpharank import (
    MultiPopulationGame, SymmetricGame, graph_components, rank_game,
    response_graph, stationary_distribution, sweep_alpha, transition_matrix,
)
from experiments.canonical import load_case


@pytest.mark.parametrize("name", ["rock_paper_scissors", "biased_rps", "battle_of_the_sexes"])
@pytest.mark.parametrize("alpha", [0, 0.01, 0.1])
def test_canonical_dense_sparse_equivalence(name, alpha):
    _, game = load_case(name)
    dense = transition_matrix(game, alpha=alpha, m=50)
    sparse = transition_matrix(game, alpha=alpha, m=50, sparse=True)
    assert isinstance(sparse, csr_matrix)
    np.testing.assert_array_equal(dense, sparse.toarray())
    result = stationary_distribution(sparse)
    np.testing.assert_allclose(result.probabilities, stationary_distribution(dense).probabilities,
                               atol=1e-10, rtol=1e-8)
    assert result.diagnostics.solver == "sparse_lu"
    assert result.diagnostics.condition_norm == "1-estimate"
    assert result.diagnostics.factor_nnz > 0


def test_multiplayer_sparse_ranking_and_sweep():
    rng = np.random.default_rng(18)
    shape = (2, 1, 3, 2)
    game = MultiPopulationGame(tuple(rng.normal(size=shape) for _ in shape))
    dense = rank_game(game, alpha=0.2, m=5)
    sparse = rank_game(game, alpha=0.2, m=5, sparse=True)
    np.testing.assert_allclose(sparse.stationary.probabilities, dense.stationary.probabilities)
    assert [(entry.profile, entry.rank) for entry in dense.rankings] == [
        (entry.profile, entry.rank) for entry in sparse.rankings
    ]
    for a, b in zip(dense.marginals, sparse.marginals):
        np.testing.assert_allclose(a, b)
    sweep = sweep_alpha(game, [0, 0.1, 0.2, 0.3], m=5, sparse=True)
    assert sweep.sparse
    assert all(point.result.stationary.diagnostics.solver == "sparse_lu" for point in sweep.points)


def test_sparse_path_never_densifies(monkeypatch):
    game = MultiPopulationGame((np.zeros((3, 4)),) * 2)
    original_zeros = np.zeros

    def guarded_zeros(shape, *args, **kwargs):
        if isinstance(shape, tuple) and shape == (12, 12):
            raise AssertionError("dense state matrix allocation")
        return original_zeros(shape, *args, **kwargs)

    def no_toarray(*args, **kwargs):
        raise AssertionError("sparse matrix densified")

    monkeypatch.setattr(np, "zeros", guarded_zeros)
    monkeypatch.setattr(csr_matrix, "toarray", no_toarray)
    monkeypatch.setattr(csc_matrix, "toarray", no_toarray)
    result = rank_game(game, alpha=0.2, m=5, sparse=True)
    np.testing.assert_allclose(result.stationary.probabilities, np.full(12, 1 / 12))


@pytest.mark.parametrize("matrix, expected", [
    ([[1]], [1]), ([[0, 1], [1, 0]], [0.5, 0.5]),
    ([[0, 1, 0], [0, 0, 1], [1, 0, 0]], [1 / 3] * 3),
])
def test_sparse_periodic_and_singleton(matrix, expected):
    result = stationary_distribution(csr_array(matrix, dtype=float))
    np.testing.assert_allclose(result.probabilities, expected)


def test_sparse_single_state_game():
    matrix = transition_matrix(SymmetricGame([[0]]), alpha=1, m=2, sparse=True)
    np.testing.assert_array_equal(matrix.toarray(), [[1]])


def test_sparse_reducibility_and_uniqueness():
    with pytest.warns(RuntimeWarning, match="reducible"):
        result = stationary_distribution(csr_matrix([[0.5, 0.5], [0, 1]]))
    np.testing.assert_allclose(result.probabilities, [0, 1])
    with pytest.raises(ValueError, match="not unique"):
        stationary_distribution(csr_matrix(np.eye(3)))


def test_sparse_condition_warning():
    with pytest.warns(RuntimeWarning, match="ill-conditioned"):
        result = stationary_distribution(csr_matrix([[1 - 1e-14, 1e-14], [2e-14, 1 - 2e-14]]))
    assert result.diagnostics.condition_number > 1e12
    np.testing.assert_allclose(result.probabilities, [2 / 3, 1 / 3])


@pytest.mark.parametrize("matrix", [
    [[0.5, 0.2], [0.3, 0.7]], [[1.1, -0.1], [0, 1]], [[np.nan]], [[np.inf]], [[1j]],
])
def test_sparse_invalid_inputs(matrix):
    with pytest.raises(ValueError):
        stationary_distribution(csr_matrix(matrix))


def test_sparse_underflow_is_preserved():
    with pytest.warns(RuntimeWarning, match="underflowed"):
        matrix = transition_matrix(SymmetricGame([[0, 0], [1000, 0]]), alpha=1, m=50, sparse=True)
    np.testing.assert_array_equal(matrix.toarray(), [[0, 1], [0, 1]])
    assert matrix.nnz == 2


@pytest.mark.parametrize("name", ["rock_paper_scissors", "biased_rps"])
def test_response_cycle_is_one_sink(name):
    _, game = load_case(name)
    adjacency = response_graph(game)
    assert set(zip(*adjacency.nonzero())) == {(0, 1), (1, 2), (2, 0)}
    assert graph_components(adjacency).sinks == ((0, 1, 2),)


def test_coordination_has_two_sinks_but_finite_chain_is_connected():
    _, game = load_case("battle_of_the_sexes")
    graph = response_graph(game)
    assert set(zip(*graph.nonzero())) == {(1, 0), (1, 3), (2, 0), (2, 3)}
    components = graph_components(graph)
    assert components.components == ((0,), (1,), (2,), (3,))
    assert components.sinks == ((0,), (3,))
    chain = transition_matrix(game, alpha=0.1, m=50, sparse=True)
    assert graph_components(chain).sinks == ((0, 1, 2, 3),)


def test_neutral_edges_and_isolated_vertex():
    game = MultiPopulationGame((np.zeros((2, 3)),) * 2)
    graph = response_graph(game)
    assert graph.nnz == 6 * 3
    np.testing.assert_array_equal(graph.toarray(), graph.T.toarray())
    assert graph_components(graph).sinks == (tuple(range(6)),)
    isolated = response_graph(SymmetricGame([[0]]))
    assert isolated.nnz == 0
    assert graph_components(isolated).sinks == ((0,),)


def test_explicit_zero_is_not_an_edge():
    adjacency = csr_matrix(([0.0], ([0], [1])), shape=(2, 2))
    assert graph_components(adjacency).sinks == ((0,), (1,))


@pytest.mark.parametrize("adjacency", [[], [[1, 0]], [[-1]], [[np.nan]], [[1j]]])
def test_invalid_adjacency(adjacency):
    with pytest.raises(ValueError):
        graph_components(adjacency)


def test_near_ties_are_not_rounded_into_edges():
    graph = response_graph(SymmetricGame([[0, 0], [1e-15, 0]]))
    assert set(zip(*graph.nonzero())) == {(0, 1)}
