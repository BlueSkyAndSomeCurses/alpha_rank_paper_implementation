"""
Empirical metagames from section 3.4, compared with the paper's plotted scores.
"""

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, localcontext
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from alpharank import (
    MultiPopulationGame, SymmetricGame, geometric_alphas, graph_components,
    response_graph, sweep_alpha,
)
from alpharank.sweep import SweepResult
from experiments.poker import fictitious_play, kuhn_tree, sample_metagame


FIXTURES = Path(__file__).parent / "fixtures"
EMPIRICAL_PATH = FIXTURES / "empirical.json"
# OpenSpiel's version of the Kuhn metagames, used only to check ours.
KUHN_PATH = FIXTURES / "kuhn_metagames.json"
CURVES_PATH = FIXTURES / "paper_curves.json"
KUHN_ROUNDS = 3
KUHN_EPISODES = 100
# Seeds in OpenSpiel's response_graph_ucb_utils.get_kuhn_poker_data, which the paper's figures match.
KUHN_SEEDS = {3: 5, 4: 2}
CASES = ("alphago", "mujoco_soccer", "kuhn_poker_3p", "kuhn_poker_4p", "leduc_poker")
# PDF coordinates resolve scores to roughly 1e-7.
PAPER_CURVE_ATOL = 1e-6


@lru_cache
def kuhn_oracles(players: int):
    """
    Run three rounds of fictitious play on our own Kuhn poker game tree.
    """
    return fictitious_play(kuhn_tree(players), KUHN_ROUNDS)


@lru_cache
def kuhn_game(players: int, *, exact: bool = False, seed: int | None = None) -> MultiPopulationGame:
    """
    Play the paper's sampled metagame, its exact counterpart, or a sample with another seed.

    Strategy k is the fictitious-play oracle from round k; 0 is uniform random.
    """
    tree, oracles = kuhn_tree(players), kuhn_oracles(players)
    if exact:
        return MultiPopulationGame(tuple(tree.metagame(oracles)))
    seed = KUHN_SEEDS[players] if seed is None else seed
    totals = sample_metagame(tree, oracles, KUHN_EPISODES, seed)
    return MultiPopulationGame(tuple(totals / KUHN_EPISODES))


def load_case(name: str):
    """
    Load one empirical game, applying only the transform recorded in its fixture.
    """
    fixture = json.loads(EMPIRICAL_PATH.read_text())
    config = {"paper": fixture["paper"], "m": fixture["m"], "m_note": fixture["m_note"],
              **fixture["cases"][name]}
    if name == "alphago":
        table = np.array(config["table"], dtype=float)
        np.fill_diagonal(table, 50)
        game = SymmetricGame(table.T / 100, tuple(config["labels"]))
    elif name == "mujoco_soccer":
        game = SymmetricGame(2 * np.array(config["table"]) - 1, tuple(config["labels"]))
    elif config["mode"] == "kuhn":
        game = kuhn_game(config["players"])
    else:
        game = MultiPopulationGame(tuple(config["payoffs"]))
    return config, game


def state_names(game) -> tuple[str, ...]:
    """
    Name states as the paper does: agent names, or joint profiles such as (2,3,3).
    """
    if isinstance(game, SymmetricGame):
        return game.strategy_labels
    return tuple(f"({','.join(map(str, profile))})" for profile in game.profiles)


def gth_reference(game, alpha: float, m: int, *, precision: int = 50) -> np.ndarray:
    """
    Compute stationary scores independently by subtraction-free GTH elimination.

    Rebuild rates in Decimal from the payoffs without calling the production
    fixation, transition, or stationary code. Decimal exponents avoid float64
    underflow, and eliminating states without subtraction preserves accuracy in
    nearly decomposable chains. The common mutation weight cancels.
    """
    profiles = tuple(game.profiles)
    with localcontext() as context:
        context.prec = precision
        intensity = Decimal(repr(float(alpha)))

        def payoff(values, profile):
            return Decimal(repr(float(values[profile])))

        rates = []
        for resident in profiles:
            row = {}
            for player, count in enumerate(game.profiles.strategy_counts):
                for strategy in range(count):
                    if strategy == resident[player]:
                        continue
                    mutant = resident[:player] + (strategy,) + resident[player + 1:]
                    if isinstance(game, SymmetricGame):
                        advantage = (payoff(game.payoffs, mutant + resident)
                                     - payoff(game.payoffs, resident + mutant))
                    else:
                        advantage = (payoff(game.payoffs[player], mutant)
                                     - payoff(game.payoffs[player], resident))
                    x = intensity * advantage
                    row[game.profiles.encode(mutant)] = Decimal(1) / m if x == 0 else (
                        (1 - (-x).exp()) / (1 - (-m * x).exp())
                    )
            rates.append(row)

        exits = [Decimal(0)] * len(profiles)
        for last in range(len(profiles) - 1, 0, -1):
            onward = {j: rate for j, rate in rates[last].items() if j < last}
            exits[last] = sum(onward.values())
            for row_index in range(last):
                row = rates[row_index]
                if last not in row:
                    continue
                factor = row[last] / exits[last]
                for j, rate in onward.items():
                    if j != row_index:
                        row[j] = row.get(j, Decimal(0)) + factor * rate
        weights = [Decimal(1)]
        for state in range(1, len(profiles)):
            weights.append(sum(weights[i] * rates[i].get(state, Decimal(0))
                               for i in range(state)) / exits[state])
        total = sum(weights)
        return np.array([float(weight / total) for weight in weights])


@dataclass
class EmpiricalRun:
    """
    Production sweep on the paper's alpha grid with both comparisons.

    paper_scores maps legend names to digitized curves. endpoint_reference is
    the independent Decimal result at the largest alpha.
    """

    name: str
    config: dict
    game: SymmetricGame | MultiPopulationGame
    sweep: SweepResult
    scores: np.ndarray
    paper_scores: dict[str, np.ndarray]
    endpoint_reference: np.ndarray
    comparison: list[dict]
    summary: dict


def run_case(name: str) -> EmpiricalRun:
    """
    Evaluate the 20 alphas plotted in the paper and compare scores and rankings.
    """
    config, game = load_case(name)
    curves = json.loads(CURVES_PATH.read_text())["cases"][name]
    alphas = geometric_alphas(curves["alpha_start"], curves["alpha_stop"], num=curves["num"])
    sweep = sweep_alpha(game, alphas, m=config["m"])
    failed = sum(point.error is not None for point in sweep.points)
    if failed:
        raise ArithmeticError(f"{name}: {failed} sweep points failed")
    scores = np.stack([point.result.stationary.probabilities for point in sweep.points])
    names = state_names(game)
    plotted = np.array(curves["scores"])
    paper_scores = {label: row for label, row in zip(curves["labels"], plotted) if label}
    labelled_error = max(float(np.max(abs(scores[:, names.index(label)] - row)))
                         for label, row in paper_scores.items())
    # Unlabeled curves have no identity, so compare the sorted scores of all states.
    sorted_error = float(np.max(abs(np.sort(scores, axis=1) - np.sort(plotted.T, axis=1))))

    reference = gth_reference(game, alphas[-1], config["m"])
    final = {names[game.profiles.encode(entry.profile)]: entry
             for entry in sweep.points[-1].result.rankings}
    comparison = [{
        "label": label, "score": final[label].score, "rank": final[label].rank,
        "plotted_score": float(paper_scores[label][-1]),
        "paper_score": paper_score, "paper_rank": paper_rank,
    } for label, paper_rank, paper_score in config["paper_table"]]
    sinks = graph_components(response_graph(game)).sinks
    summary = {
        "case": name, "states": len(names), "alpha_stop": alphas[-1], "status": sweep.status,
        "selected_alpha": sweep.selected_alpha,
        "warning_points": sum(bool(point.warnings) for point in sweep.points),
        "max_labelled_curve_error": labelled_error, "max_sorted_curve_error": sorted_error,
        "endpoint_reference_error": float(np.max(abs(scores[-1] - reference))),
        "reference_method": "50-digit Decimal GTH elimination at the largest alpha",
        "paper_table_matches": all(
            round(row["score"], 2) == row["paper_score"] and row["rank"] == row["paper_rank"]
            for row in comparison
        ),
        "sink_component_sizes": [len(sink) for sink in sinks],
    }
    return EmpiricalRun(name, config, game, sweep, scores, paper_scores, reference, comparison, summary)


def kuhn_exact_scores(players: int, alpha: float = 300, m: int = 50) -> dict[str, float]:
    """
    Score all profiles using exact expected payoffs instead of sampled averages.
    """
    game = kuhn_game(players, exact=True)
    return dict(zip(state_names(game), gth_reference(game, alpha, m).tolist()))


def kuhn_seed_study(alpha: float = 300, m: int = 50) -> list[dict]:
    """
    Repeat the 3-player metagame estimate with 20 seeds and rank each sample.

    All samples use the same oracles and 100 episodes per entry, so differences
    are entirely payoff-estimation noise. Use the Decimal reference because the
    float64 solver rejects some of these nearly decomposable chains.
    """
    rows = []
    for seed in range(20):
        game = kuhn_game(3, seed=seed)
        scores = gth_reference(game, alpha, m)
        names = state_names(game)
        order = np.argsort(-scores, kind="stable")
        rows.append({
            "seed": seed, "top_profile": names[order[0]], "top_score": float(scores[order[0]]),
            "score_of_(3,3,3)": float(scores[names.index("(3,3,3)")]),
            "profiles_above_1pct": int((scores > 0.01).sum()),
        })
    return rows


def top_profile_counts(rows: list[dict]) -> dict[str, int]:
    """
    Count how often each profile ranks first in the seed study.
    """
    return dict(Counter(row["top_profile"] for row in rows).most_common())
