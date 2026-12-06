"""
Check sweep stability decisions, numerical limits, and complete result export.
"""

import json

import numpy as np
import pytest

from alpharank import SymmetricGame, geometric_alphas, sweep_alpha


def test_geometric_grid():
    np.testing.assert_allclose(geometric_alphas(0.01, 100, num=5), [0.01, 0.1, 1, 10, 100])


def test_uniform_game_has_stable_tied_ranks():
    result = sweep_alpha(SymmetricGame(np.zeros((3, 3))), geometric_alphas(0.01, 100), m=50)
    assert result.status == "stable"
    assert result.selected_alpha == 100
    assert len(result.points) == 40
    assert result.stable_windows[-1] == (36, 39)
    assert result.points[0].score_change_linf is None
    assert result.points[-1].ranks_changed is False
    assert all(point.reliable for point in result.points)


def test_dominant_strategy_reaches_stable_tail():
    result = sweep_alpha(SymmetricGame([[0, 0], [1, 0]]), geometric_alphas(0.001, 10), m=10)
    assert result.status == "stable"
    assert result.selected_alpha == 10
    assert result.points[-1].result.stationary.probabilities[1] > 0.999999


def test_early_weak_selection_plateau_does_not_stop_sweep():
    result = sweep_alpha(
        SymmetricGame([[0, 0], [1, 0]]), [0, 1e-12, 2e-12, 3e-12, 0.1, 0.2], m=10
    )
    assert (0, 3) in result.stable_windows
    assert len(result.points) == 6
    assert result.status == "not_stable"
    assert result.selected_alpha is None


def test_cumulative_drift_is_not_hidden_by_small_neighbor_changes():
    result = sweep_alpha(
        SymmetricGame([[0, 0], [1, 0]]), [1, 1.01, 1.02, 1.03],
        m=2, score_atol=0.003,
    )
    assert all(point.score_change_linf < 0.003 for point in result.points[1:])
    assert result.stable_windows == ()
    assert result.status == "not_stable"


def test_changing_ranks_prevent_selection_despite_loose_score_tolerance():
    result = sweep_alpha(
        SymmetricGame([[0, 0], [1, 0]]), [0, 0.1, 0.2, 0.3],
        m=2, score_atol=1,
    )
    assert result.points[1].ranks_changed is True
    assert result.status == "not_stable"
    assert result.selected_alpha is None


def test_warning_tail_invalidates_earlier_stable_region():
    result = sweep_alpha(
        SymmetricGame([[0, 0], [1, 0]]), [3, 4, 5, 6, 1000], m=10
    )
    assert result.stable_windows == ((0, 3),)
    assert result.points[-1].warnings
    assert result.points[-1].result is not None
    assert result.status == "numerical_limit"
    assert result.selected_index is None


def test_failed_points_are_recorded_and_sweep_continues(tmp_path):
    game = SymmetricGame([[0, -1e308], [1e308, 0]])
    result = sweep_alpha(game, [1, 2, 3, 4], m=2)
    assert len(result.points) == 4
    assert all("overflowed" in point.error for point in result.points)
    assert result.status == "numerical_limit"
    result.write_json(tmp_path / "failed.json")
    payload = json.loads((tmp_path / "failed.json").read_text())
    assert payload["points"][0]["result"] is None
    assert payload["selected_alpha"] is None


def test_complete_export_contains_scores_labels_diagnostics_and_config(tmp_path):
    result = sweep_alpha(SymmetricGame([[0]], ("only",)), [0, 1, 2, 3], m=2)
    path = tmp_path / "nested" / "sweep.json"
    result.write_json(path)
    payload = json.loads(path.read_text())
    assert payload["schema_version"] == 1
    assert payload["m"] == 2
    assert payload["stable_points"] == 4
    assert payload["selected_alpha"] == 3
    record = payload["points"][0]["result"]
    assert record["stationary"]["probabilities"] == [1]
    assert record["rankings"][0]["labels"] == ["only"]
    assert "residual_l1" in record["stationary"]["diagnostics"]
    assert record["marginals"] == [[1]]


@pytest.mark.parametrize("grid", [[], [1], [1, 1, 2, 3], [4, 3, 2, 1], [-1, 0, 1, 2], [0, 1, 2, np.inf]])
def test_invalid_grids(grid):
    with pytest.raises(ValueError):
        sweep_alpha(SymmetricGame([[0]]), grid, m=2)


@pytest.mark.parametrize("kwargs", [
    {"m": 1}, {"score_atol": -1}, {"tie_atol": np.nan},
    {"stable_points": 1}, {"stable_points": True}, {"stable_points": 2.0},
])
def test_invalid_configuration(kwargs):
    config = {"m": 2, **kwargs}
    with pytest.raises(ValueError):
        sweep_alpha(SymmetricGame([[0]]), [0, 1, 2, 3], **config)


@pytest.mark.parametrize("start, stop, num", [(0, 1, 4), (2, 1, 4), (1, np.inf, 4), (1, 2, 1), (1, 2, True)])
def test_invalid_geometric_grid(start, stop, num):
    with pytest.raises(ValueError):
        geometric_alphas(start, stop, num=num)
