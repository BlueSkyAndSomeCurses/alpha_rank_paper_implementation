"""
Build reference Kuhn poker metagames with OpenSpiel, to check our own implementation.

Experiments use experiments/poker.py instead. Tests compare it with this fixture.
OpenSpiel is needed only to rebuild the fixture:

    uv run --with open-spiel==2.0.2 python -m experiments.generate_kuhn
"""

from fractions import Fraction
from importlib.metadata import version
from itertools import product
import json
import re

import numpy as np

from experiments.empirical import (
    KUHN_EPISODES as EPISODES, KUHN_PATH, KUHN_ROUNDS as ITERATIONS, KUHN_SEEDS as PAPER_SEEDS,
)


STUDY_SEEDS = range(20)


def expected_returns(state, policies) -> list[Fraction]:
    """
    Evaluate a joint policy exactly over the game tree, including chance nodes.
    """
    if state.is_terminal():
        return [Fraction(int(value)) for value in state.returns()]
    outcomes = (state.chance_outcomes() if state.is_chance_node()
                else policies[state.current_player()](state))
    # Deals and policies use small denominators, so this undoes float rounding.
    outcomes = [(action, Fraction(p).limit_denominator(100)) for action, p in outcomes]
    if sum(p for _, p in outcomes) != 1:
        raise ArithmeticError("outcome probabilities were not recovered exactly")
    total = [Fraction(0)] * state.num_players()
    for action, p in outcomes:
        if p:
            for k, value in enumerate(expected_returns(state.child(action), policies)):
                total[k] += p * value
    return total


def generate(players: int) -> dict:
    """
    Sample the published metagame and compute its noise-free counterpart.
    """
    import pyspiel
    from open_spiel.python.algorithms.fictitious_play import XFPSolver

    game = pyspiel.load_game("kuhn_poker", {"players": players})
    solver = XFPSolver(game, save_oracles=True)
    for _ in range(ITERATIONS):
        solver.iteration()

    def totals(seed):
        sampled = np.array(solver.get_empirical_metagame(EPISODES, seed=seed), dtype=float) * EPISODES
        # Kuhn returns are integers, so each episode total must be one too.
        np.testing.assert_allclose(sampled, sampled.round(), atol=1e-3)
        return sampled.round().astype(int).reshape(players, -1).tolist()

    exact = []
    for profile in product(range(ITERATIONS + 1), repeat=players):
        policies = [solver._oracles[k][strategy] for k, strategy in enumerate(profile)]
        exact.append(expected_returns(game.new_initial_state(), policies))
    result = {
        "shape": [ITERATIONS + 1] * players, "seed": PAPER_SEEDS[players],
        "episode_totals": totals(PAPER_SEEDS[players]),
        "exact_payoffs": [[str(row[k]) for row in exact] for k in range(players)],
    }
    if players == 3:
        result["seed_study_totals"] = {str(seed): totals(seed) for seed in STUDY_SEEDS}
    return result


def main():
    """
    Write sampled totals, exact rational payoffs, and generation provenance.
    """
    payload = {
        "source": "https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/python/algorithms/response_graph_ucb_utils.py",
        "generator": f"open-spiel {version('open-spiel')}, XFPSolver", "numpy": version("numpy"),
        "iterations": ITERATIONS, "episodes_per_entry": EPISODES,
        "layout": "one row per player; columns are joint profiles, last player varying fastest",
        "games": {str(players): generate(players) for players in PAPER_SEEDS},
    }
    text = json.dumps(payload, indent=1)
    text = re.sub(r"\[\s+([-\d,\s/\"]+?)\s+\]", lambda m: "[" + " ".join(m[1].split()) + "]", text)
    KUHN_PATH.write_text(text + "\n")
    print(f"wrote {KUHN_PATH}")


if __name__ == "__main__":
    main()
