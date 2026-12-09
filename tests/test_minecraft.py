"""
Checks for Minecraft payoff construction, rewards, resampling, and recorded matches.
"""

import numpy as np
import pytest

from alpharank import MultiPopulationGame, SymmetricGame
from experiments.minecraft import (
    Rewards, evaluate, fairness, hunt_rewards, load_matches, make_game, pair_scores, payoff_matrix, samples,
    sink_shares, without,
)


def duel(a, b, score, swap=False, flip=False):
    return {"strategies": [a, b], "score": score, "swap": swap, "flip": flip}


def hunt(a, b, pigs=(0, 0), damage=(0, 0), killed=False, deaths=(None, None)):
    return {"strategies": [a, b], "pigs": list(pigs), "golemDamage": list(damage),
            "golemKilled": killed, "deaths": list(deaths)}


def test_payoffs_do_not_depend_on_recorded_order():
    matches = [duel("b", "a", 1), duel("a", "b", 0.5), duel("a", "a", 1), duel("b", "b", 0)]
    table = payoff_matrix(samples(matches, lambda m: (m["score"], 1 - m["score"])), 2)
    np.testing.assert_allclose(table, [[0.5, 0.25], [0.75, 0.5]])


def test_missing_pairs_are_rejected():
    matches = [duel("a", "a", 0.5), duel("b", "b", 0.5)]
    with pytest.raises(ValueError, match="every strategy pair"):
        payoff_matrix(samples(matches, lambda m: (m["score"], 1 - m["score"])), 2)


def test_hunt_rewards():
    match = hunt("a", "b", pigs=(2, 1), damage=(90, 9.9), killed=True, deaths=(100, None))
    assert hunt_rewards(match) == (2 + 6 - 3, 1)
    assert hunt_rewards(match, Rewards(golem=4, death=0, min_damage=5)) == (6, 5)
    assert hunt_rewards(hunt("a", "b", damage=(99, 0))) == (0, 0)


def test_hunt_uses_two_populations_to_select_the_stag_hunt_equilibrium():
    # Hunting together pays 4, foraging pays 3, and hunting alone pays 0.
    table = np.array([[3.0, 3.0], [0.0, 4.0]])
    names = ("forage", "hunt")
    assert isinstance(make_game("pvp", table, names), SymmetricGame)
    assert isinstance(make_game("hunt", table, names), MultiPopulationGame)
    matches = [hunt("forage", "forage", pigs=(3, 3)), hunt("forage", "hunt", pigs=(3, 0)),
               hunt("hunt", "hunt", pigs=(4, 4))]
    result = evaluate("hunt", matches=matches, resamples=2)
    assert set(result.sinks) == {("forage + forage",), ("hunt + hunt",)}
    assert result.rows()[0]["label"] == "forage + forage"


def test_pair_scores_merge_mirrored_profiles():
    merged = pair_scores(np.array([0.1, 0.2, 0.3, 0.4]), ("a", "b"))
    assert merged == pytest.approx({"a + a": 0.1, "a + b": 0.5, "b + b": 0.4})


def test_ties_for_first_share_credit():
    matches = [duel("a", "a", 0.5), duel("a", "b", 0.5), duel("b", "b", 0.5)]
    result = evaluate("pvp", matches=matches, resamples=3)
    np.testing.assert_allclose(result.top_share, [0.5, 0.5])


def test_negligible_scores_are_ordered_by_bootstrap_wins():
    result = evaluate("hunt", resamples=0)
    size = len(result.labels)
    result.scores = np.zeros(size)
    result.scores[[0, 1]] = 1, 1e-9
    result.bootstrap = np.eye(size)[[0, 0, size - 1]]
    assert [row["label"] for row in result.rows()[:2]] == [result.labels[0], result.labels[-1]]


def test_follower_is_what_can_unsettle_foraging():
    matches = load_matches("hunt")
    assert sink_shares(without(matches, "follower"), 50) == {"with_careful": 1, "without_careful": 1}
    shares = sink_shares(matches, 50)
    assert shares["with_careful"] == 1
    assert 0.2 < shares["without_careful"] < 0.8


def test_fairness_uses_connection_and_side():
    # Connection 0 always wins.
    matches = [duel("a", "b", 1.0 if not swap else 0.0, swap, flip)
               for swap in (False, True) for flip in (False, True)]
    result = fairness(matches)
    assert result["connection"][0] == 1
    assert result["side"][0] == 0.5


@pytest.mark.parametrize("mode", ["pvp", "hunt"])
def test_recorded_matches_are_complete_and_balanced(mode):
    matches = load_matches(mode)
    assert len({match["id"] for match in matches}) == len(matches)
    result = evaluate(mode, matches=matches, resamples=0)
    assert (result.counts == 40).all()
    assert sum(match["swap"] for match in matches) == len(matches) / 2
    assert sum(match["flip"] for match in matches) == len(matches) / 2
    # Surviving bots must have kept close to 20 ticks per second.
    for match in matches:
        for ticks, death in zip(match.get("botTicks", [match["ticks"]] * 2), match["deaths"]):
            assert death is not None or 19 < ticks / match["seconds"] < 21
    if mode == "pvp":
        assert {match["score"] for match in matches} <= {0, 0.5, 1}
        np.testing.assert_allclose(result.table + result.table.T, 1)
    else:
        assert {match["golemAttack"] for match in matches} == {12}
        assert all(sum(match["pigs"]) <= 6 and sum(match["golemDamage"]) <= 100.01 for match in matches)
