"""
Checks for the empirical metagames, the paper-curve comparison, and Kuhn sampling noise.
"""

import json
import math
import warnings

import numpy as np
import pytest

from alpharank import (
    MultiPopulationGame, SymmetricGame, fixation_probability, graph_components,
    rank_game, response_graph,
)
from experiments.canonical import load_case as load_canonical, tree_reference
from experiments.empirical import (
    CASES, CURVES_PATH, PAPER_CURVE_ATOL, gth_reference, kuhn_exact_scores, kuhn_game,
    kuhn_seed_study, load_case, run_case, state_names, top_profile_counts,
)


@pytest.fixture(scope="module", params=CASES)
def empirical_run(request):
    return run_case(request.param)


def test_matches_paper_curves_and_table(empirical_run):
    summary = empirical_run.summary
    assert summary["max_labelled_curve_error"] < PAPER_CURVE_ATOL
    assert summary["max_sorted_curve_error"] < PAPER_CURVE_ATOL
    assert summary["paper_table_matches"]


def test_endpoint_matches_decimal_reference(empirical_run):
    np.testing.assert_allclose(empirical_run.scores[-1], empirical_run.endpoint_reference,
                               atol=1e-10, rtol=0)
    # Underflow warnings at large alpha must stay visible and block automatic selection.
    assert empirical_run.sweep.status == "numerical_limit"
    assert empirical_run.sweep.selected_alpha is None


def test_sparse_endpoint_matches_dense(empirical_run):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sparse = rank_game(empirical_run.game, alpha=empirical_run.summary["alpha_stop"], m=50, sparse=True)
    np.testing.assert_allclose(sparse.stationary.probabilities, empirical_run.scores[-1],
                               atol=1e-10, rtol=0)


def test_paper_curves_are_distributions():
    for name, case in json.loads(CURVES_PATH.read_text())["cases"].items():
        _, game = load_case(name)
        scores = np.array(case["scores"])
        assert scores.shape == (game.profiles.size, case["num"])
        np.testing.assert_allclose(scores.sum(axis=0), 1, atol=5e-6)


@pytest.mark.parametrize("name", ["biased_rps", "battle_of_the_sexes"])
@pytest.mark.parametrize("alpha", [0, 0.1, 1, 100])
def test_gth_agrees_with_spanning_trees(name, alpha):
    _, game = load_canonical(name)
    np.testing.assert_allclose(gth_reference(game, alpha, 50), tree_reference(game, alpha, 50),
                               atol=1e-15, rtol=1e-12)


def test_gth_analytic_two_state_chain():
    result = gth_reference(SymmetricGame([[0, 0], [1, 0]]), math.log(2), 2)
    np.testing.assert_allclose(result, [1 / 3, 2 / 3], atol=1e-15, rtol=0)


def test_alphago_orientation():
    config, game = load_case("alphago")
    np.testing.assert_allclose(game.payoffs + game.payoffs.T, 1)
    labels = config["labels"]
    # Tuyls et al. 2018 derive the same three entries from Extended Data Table 9.
    for winner, loser, rate in (("AG(rvp)", "AG(vp)", 0.99), ("AG(rvp)", "AG(rp)", 0.95),
                                ("AG(vp)", "AG(rp)", 0.39)):
        assert game.payoffs[labels.index(winner), labels.index(loser)] == rate
    assert graph_components(response_graph(game)).sinks == ((labels.index("AG(rvp)"),),)


def test_soccer_needs_zero_sum_scaling():
    config, game = load_case("mujoco_soccer")
    np.testing.assert_allclose(game.payoffs, -game.payoffs.T, atol=1e-15)
    raw = rank_game(SymmetricGame(config["table"], tuple(config["labels"])), alpha=1, m=50)
    scaled = rank_game(game, alpha=1, m=50)
    assert np.max(abs(raw.stationary.probabilities - scaled.stationary.probabilities)) > 0.01


def test_soccer_cycles_and_survivors():
    config, game = load_case("mujoco_soccer")
    labels, graph = config["labels"], response_graph(game)
    for cycle in config["paper_cycles"]:
        for source, target in zip(cycle, cycle[1:] + cycle[0]):
            assert graph[labels.index(source), labels.index(target)]
    (sink,) = graph_components(graph).sinks
    assert {labels[state] for state in sink} == set("CABGJF")
    # Figure 12a annotates F to G with 49.98 rho_m and draws an arrow from I to H.
    advantage = 2 * game.payoffs[labels.index("G"), labels.index("F")]
    assert round(50 * fixation_probability(advantage, alpha=500, m=50), 2) == 49.98
    assert graph[labels.index("I"), labels.index("H")]


@pytest.mark.parametrize("players", [3, 4])
def test_kuhn_metagames(players):
    for exact in (False, True):
        game = kuhn_game(players, exact=exact)
        assert isinstance(game, MultiPopulationGame)
        assert game.profiles.strategy_counts == (4,) * players
        np.testing.assert_allclose(sum(game.payoffs), 0, atol=1e-12)
    # 100-episode means of payoffs bounded by the pot should sit near their expectations.
    noise = np.array(kuhn_game(players).payoffs) - np.array(kuhn_game(players, exact=True).payoffs)
    assert 0.1 < np.sqrt(np.mean(noise ** 2)) < 0.3


@pytest.mark.parametrize("players", [3, 4])
def test_exact_kuhn_payoffs_tie_two_profiles(players):
    scores = kuhn_exact_scores(players)
    tied = {f"({first}{',3' * (players - 1)})" for first in (2, 3)}
    for name in tied:
        assert scores[name] == pytest.approx(0.5, abs=1e-9)
    game = kuhn_game(players, exact=True)
    (sink,) = graph_components(response_graph(game)).sinks
    assert {state_names(game)[state] for state in sink} == tied


def test_kuhn_ranking_depends_on_sampling_seed():
    rows = kuhn_seed_study()
    assert len(rows) == 20
    paper = next(row for row in rows if row["seed"] == 5)
    assert paper["top_profile"] == "(2,3,3)" and round(paper["top_score"], 2) == 0.22
    assert len(top_profile_counts(rows)) == 9


def test_drawing_a_state_subset():
    pytest.importorskip("plotly")
    from experiments.graph_figures import response_figure

    _, game = load_case("kuhn_poker_4p")
    with pytest.raises(ValueError, match="50 states"):
        response_figure(game)
    figure = response_figure(game, states=[255, 191, 0])
    assert sum(len(trace.x) for trace in figure.data) == 3
