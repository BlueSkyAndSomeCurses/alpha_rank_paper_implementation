"""
Checks for our poker games, solvers, and PSRO agents against rules and published values.
"""

from fractions import Fraction
import json

import numpy as np
import pytest

from experiments.empirical import KUHN_PATH, kuhn_game, load_case
from experiments.leduc_study import illegal_moves, load_study, metagame, rank, summarize, train
from experiments.poker import CHANCE, TERMINAL, Kuhn, Leduc, fictitious_play, kuhn_tree, leduc_tree, sample_metagame
from experiments.psro import PENALTY, LeducTable, Network, Settings, project, projected_replicator, psro


@pytest.fixture(scope="module")
def table():
    return LeducTable()


def follow(state, *actions):
    for action in actions:
        assert action in state.actions
        state = state.child(action)
    return state


@pytest.mark.parametrize("cards, bets, returns", [
    ((0, 1, 3), (0, 0, 0), (-1, -1, 2)),  # everyone passes
    ((3, 1, 0), (0, 1, 0, 0), (-1, 2, -1)),  # a bet wins when the others fold
    ((3, 1, 0), (0, 1, 0, 1), (3, -2, -1)),  # the first player calls last and wins
    ((0, 2, 1), (1, 0, 1), (-2, -1, 3)),  # the folded best card cannot win
])
def test_kuhn_rules(cards, bets, returns):
    state = follow(Kuhn(3), *cards, *bets)
    assert state.player == TERMINAL and state.returns == returns


def test_leduc_rules():
    jack, jack2, queen, king = 0, 1, 2, 4
    dealt = follow(Leduc(), jack, king)
    assert dealt.player == 0 and dealt.actions == (1, 2)  # nothing to fold to
    raised = follow(dealt, 2, 2)
    assert raised.player == 0 and raised.actions == (0, 1)  # at most two raises
    assert follow(raised, 0).returns == (-3, 3)
    second = follow(raised, 1)
    assert second.player == CHANCE and set(second.actions) == {jack2, queen, 3, 5}
    # Player 0 starts again. A pair of jacks beats a king for the largest pot.
    assert follow(second, jack2).player == 0
    assert follow(second, jack2, 1, 2, 2, 1).returns == (13, -13)
    assert follow(second, queen, 1, 1).returns == (-5, 5)
    assert follow(Leduc(), jack, jack2, 1, 1, king, 2, 1).returns == (0, 0)


def test_leduc_matches_published_size_and_value():
    tree = leduc_tree()
    # The paper reports 936 information states; Lanctot et al. 2017 report the value.
    assert sum(map(len, tree.infosets)) == 936
    assert tree.returns.min() == -13 == PENALTY + 1
    assert tree.value == pytest.approx(-0.085606424078, abs=1e-11)


def test_two_player_kuhn_value():
    assert kuhn_tree(2).value == pytest.approx(-1 / 18, abs=1e-12)


@pytest.mark.parametrize("players", [3, 4])
def test_kuhn_matches_openspiel(players):
    reference = json.loads(KUHN_PATH.read_text())["games"][str(players)]
    exact = [[float(Fraction(value)) for value in row] for row in reference["exact_payoffs"]]
    np.testing.assert_allclose(np.reshape(kuhn_game(players, exact=True).payoffs, (players, -1)), exact, atol=1e-14)
    tree = kuhn_tree(players)
    oracles = fictitious_play(tree, 3)
    # Every total of the paper's 100-episode samples matches, not just the averages.
    samples = {reference["seed"]: reference["episode_totals"]}
    samples |= {int(seed): totals for seed, totals in reference.get("seed_study_totals", {}).items()}
    for seed, totals in samples.items():
        assert np.array_equal(sample_metagame(tree, oracles, 100, seed).reshape(players, -1), totals)


def test_best_response_beats_every_pure_policy():
    # Two-player Kuhn is small enough to try all of the first player's pure policies.
    tree = kuhn_tree(2)
    weights = tree.chance * tree.reach(1, tree.uniform(1))
    _, value = tree.best_response(0, weights)
    count = len(tree.legal[0])
    best = -np.inf
    for code in range(2 ** count):
        policy = np.zeros(tree.sequences[0])
        policy[0] = 1
        policy[[start + (code >> i & 1) for i, start in enumerate(tree.first[0])]] = 1
        best = max(best, weights * tree.reach(0, policy) @ tree.returns[0])
    assert value == pytest.approx(best, abs=1e-12)


def test_exact_payoffs_include_penalties(table):
    rng = np.random.default_rng(0)
    policies = [rng.dirichlet(np.ones(3), size=468) for _ in range(2)]
    count = 200_000
    nodes, totals = np.zeros(count, dtype=int), np.zeros((count, 2))
    while (active := np.flatnonzero(table.player[nodes] != TERMINAL)).size:
        for k in (CHANCE, 0, 1):
            moving = active[table.player[nodes[active]] == k]
            here = nodes[moving]
            if k == CHANCE:
                nodes[moving] = table.deal[here, rng.integers(table.width[here])]
                continue
            chances = policies[k][table.infoset[here]].cumsum(axis=1)
            actions = (rng.random((moving.size, 1)) >= chances[:, :2]).sum(axis=1)
            nodes[moving], cost = table.play(here, actions, rng)
            totals[moving, k] += cost
            active = np.setdiff1d(active, moving)
    totals += table.returns[nodes]
    exact = table.metagame([[policies[0]], [policies[1]]])[:, 0, 0]
    assert np.all(abs(totals.mean(axis=0) - exact) < 4 * totals.std(axis=0) / np.sqrt(count))


def test_network_gradients():
    rng = np.random.default_rng(1)
    network = Network(5, 8, 3, rng)
    network.weights[2] *= 100
    x, actions, targets = rng.normal(size=(6, 5)), rng.integers(3, size=6), rng.normal(size=6)

    def loss():
        error = abs(network.forward(x)[-1][np.arange(6), actions] - targets)
        return np.where(error < 1, error ** 2 / 2, error - 0.5).mean()

    for weights, gradient in zip(network.weights, network.gradients(x, actions, targets)):
        spot = tuple(rng.integers(size) for size in weights.shape)
        weights[spot] += 1e-6
        above = loss()
        weights[spot] -= 2e-6
        below = loss()
        weights[spot] += 1e-6
        assert gradient[spot] == pytest.approx((above - below) / 2e-6, abs=1e-6)


def test_projected_replicator():
    np.testing.assert_allclose(project(np.array([1.2, -0.1, -0.1]), 0.1), [0.8, 0.1, 0.1])
    np.testing.assert_allclose(project(np.array([0.5, 0.3, 0.2]), 0.1), [0.5, 0.3, 0.2])
    # A dominated strategy keeps only the exploration weight.
    dominant = np.array([[[1.0, 1.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]])
    np.testing.assert_allclose(projected_replicator(dominant, 0.4)[0], [0.8, 0.2], atol=0.02)
    pennies = np.array([[1.0, -1.0], [-1.0, 1.0]])
    for mixture in projected_replicator(np.stack([pennies, -pennies]), 0.1):
        np.testing.assert_allclose(mixture, [0.5, 0.5], atol=0.01)


def test_trained_oracles(table):
    run = psro(Settings(episodes=5000, epochs=1), seed=3, table=table)
    for row in run.quality:
        assert row["uniform"] < 0 < row["oracle"] <= row["best_response"] + 1e-9
    repeat = psro(Settings(episodes=5000, epochs=1), seed=3, table=table)
    np.testing.assert_array_equal(run.payoffs, repeat.payoffs)


def test_study_is_reproducible_from_code():
    saved = next(run for run in load_study()["runs"] if (run["episodes"], run["seed"]) == (500, 0))
    # Network training can differ slightly between linear-algebra libraries, so check only its start.
    np.testing.assert_allclose(np.array(saved["payoffs"])[:, 0, 0], np.array(train((500, 0))["payoffs"])[:, 0, 0])
    np.testing.assert_allclose(load_study()["exact"]["payoffs"], psro(exact=True).payoffs, atol=1e-8)


def test_well_trained_agents_disagree_with_the_paper():
    rows = {row["agents"]: row for row in summarize(load_study())}
    for agents in ("25,000 games", "100,000 games"):
        assert rows[agents]["(2,2)_first"] >= 15 and rows[agents]["(0,0)_first"] == 0
        assert rows[agents]["illegal_moves"] == 0
    assert rank(metagame(load_study()["exact"]))["top_profiles"] == ["(2,2)"]
    _, published = load_case("leduc_poker")
    assert rank(published)["top_profiles"] == ["(0,0)"]
    # The published agents break the rules least in the winning profile.
    moves = illegal_moves(published)
    assert moves.min() > 0.15 and moves[0, 0] == moves.min()
