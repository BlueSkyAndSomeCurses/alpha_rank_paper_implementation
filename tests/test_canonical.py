"""
Regression checks for the canonical paper examples and independent reference.
"""

import math

import numpy as np
import pytest

from alpharank import SymmetricGame, sweep_alpha
from experiments.canonical import load_case, run_case, tree_reference


@pytest.fixture(scope="module", params=["rock_paper_scissors", "biased_rps", "battle_of_the_sexes"])
def canonical_run(request):
    return run_case(request.param)


def test_payoff_transcription_and_population():
    config, rps = load_case("rock_paper_scissors")
    assert config["m"] == 50
    np.testing.assert_array_equal(rps.payoffs, [[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
    _, biased = load_case("biased_rps")
    np.testing.assert_array_equal(biased.payoffs, [[0, -0.5, 1], [0.5, 0, -0.1], [-1, 0.1, 0]])
    _, battle = load_case("battle_of_the_sexes")
    np.testing.assert_array_equal(battle.payoffs[0], [[3, 0], [0, 2]])
    np.testing.assert_array_equal(battle.payoffs[1], [[2, 0], [0, 3]])
    assert tuple(battle.profiles) == ((0, 0), (0, 1), (1, 0), (1, 1))


def test_tree_reference_matches_analytic_two_state_chain():
    result = tree_reference(SymmetricGame([[0, 0], [1, 0]]), math.log(2), 2)
    np.testing.assert_allclose(result, [1 / 3, 2 / 3], atol=1e-15, rtol=0)


def test_neutral_reference():
    _, game = load_case("battle_of_the_sexes")
    np.testing.assert_array_equal(tree_reference(game, 0, 50), [0.25] * 4)


def test_all_samples_match_independent_reference(canonical_run):
    run = canonical_run
    assert run.summary["failed_points"] == 0
    assert run.summary["max_float64_reference_error"] < 1e-10
    assert run.summary["paper_table_matches"]
    for point, reference in zip(run.sweep.points, run.reference):
        np.testing.assert_allclose(point.result.stationary.probabilities, reference, atol=1e-10, rtol=1e-8)


def test_reference_precision_crosscheck(canonical_run):
    run = canonical_run
    for i in (0, len(run.sweep.points) // 2, len(run.sweep.points) - 1):
        higher_precision = tree_reference(run.game, run.sweep.points[i].alpha, 50, precision=160)
        np.testing.assert_allclose(higher_precision, run.reference[i], atol=1e-15, rtol=0)


def test_sparse_canonical_sweep_matches_reference(canonical_run):
    run = canonical_run
    sparse = sweep_alpha(run.game, [point.alpha for point in run.sweep.points], m=50, sparse=True)
    assert sparse.status == run.sweep.status
    assert all(point.error is None for point in sparse.points)
    for point, reference in zip(sparse.points, run.reference):
        np.testing.assert_allclose(point.result.stationary.probabilities, reference, atol=1e-10, rtol=1e-8)


def test_paper_behaviors_and_honest_sweep_status(canonical_run):
    run = canonical_run
    assert run.sweep.selected_alpha is None
    if run.name == "rock_paper_scissors":
        np.testing.assert_allclose(run.reference, 1 / 3, atol=1e-15, rtol=0)
        assert run.sweep.status == "numerical_limit"
        assert run.summary["warning_points"] > 0
    elif run.name == "biased_rps":
        peak = int(np.argmax(run.reference[:, 1]))
        assert 0.1 < run.sweep.points[peak].alpha < 1
        assert 0.7 < run.reference[peak, 1] < 0.8
        np.testing.assert_allclose(run.reference[0], 1 / 3, atol=0.002, rtol=0)
        np.testing.assert_allclose(run.reference[-1], 1 / 3, atol=1e-9, rtol=0)
        assert run.sweep.status == "numerical_limit"
    else:
        assert run.sweep.status == "not_stable"
        assert run.summary["warning_points"] == 0
        np.testing.assert_allclose(run.reference[:, 0], run.reference[:, 3], atol=1e-15, rtol=0)
        assert np.all(run.reference[:, 2] < run.reference[:, 1])
        np.testing.assert_allclose(run.reference[-1], [0.5, 0, 0, 0.5], atol=3e-5, rtol=0)


def test_reference_guard():
    with pytest.raises(ValueError, match="four states"):
        tree_reference(SymmetricGame(np.zeros((5, 5))), 1, 50)
