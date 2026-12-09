"""
Alpha-Rank evaluation of scripted Minecraft bots in PvP duels and a cooperative hunt.

Matches come from the real game server; see minecraft/README.md. This module turns
match records into payoff tables and measures how sampling noise affects rankings.
"""

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from alpharank import MultiPopulationGame, SymmetricGame, graph_components, response_graph
from experiments.empirical import gth_reference


RESULTS = Path(__file__).resolve().parents[1] / "minecraft" / "results"
M = 50
ALPHA = 100
ALPHAS = np.geomspace(1e-2, ALPHA, 25)


@dataclass(frozen=True)
class Rewards:
    """
    Hunt reward weights, applied to recorded events after the matches are played.

    Each pig is worth 1 to the player who kills it. If the golem dies, every player
    who dealt at least min_damage to it receives golem. Dying costs death.
    """

    golem: float = 6
    death: float = 3
    min_damage: float = 10


def load_matches(mode: str) -> list[dict]:
    """
    Read the committed match records for "pvp" or "hunt".
    """
    with (RESULTS / f"{mode}.jsonl").open() as stream:
        return [json.loads(line) for line in stream]


def strategies(matches: list[dict]) -> tuple[str, ...]:
    """
    List strategy names alphabetically, independent of match completion order.
    """
    return tuple(sorted({name for match in matches for name in match["strategies"]}))


def hunt_rewards(match: dict, rewards: Rewards = Rewards()) -> tuple[float, float]:
    """
    Score both hunters from one match's recorded kills, damage, and deaths.
    """
    return tuple(
        match["pigs"][i]
        + rewards.golem * (match["golemKilled"] and match["golemDamage"][i] >= rewards.min_damage)
        - rewards.death * (match["deaths"][i] is not None)
        for i in range(2)
    )


def samples(matches: list[dict], outcome) -> dict[tuple[int, int], np.ndarray]:
    """
    Group outcome(match) -> (first, second) payoffs by ordered strategy indices.

    Each unordered pair keeps both players' payoffs in one row, so resampling
    preserves the dependence between them.
    """
    index = {name: i for i, name in enumerate(strategies(matches))}
    groups = defaultdict(list)
    for match in matches:
        a, b = (index[name] for name in match["strategies"])
        payoffs = tuple(map(float, outcome(match)))
        groups[(a, b) if a <= b else (b, a)].append(payoffs if a <= b else payoffs[::-1])
    return {pair: np.array(rows) for pair, rows in groups.items()}


def payoff_matrix(groups: dict, size: int, rng=None) -> np.ndarray:
    """
    Average payoffs into a row-player table; with rng, bootstrap matches within pairs.
    """
    table = np.full((size, size), np.nan)
    for (a, b), rows in groups.items():
        if rng is not None:
            rows = rows[rng.integers(len(rows), size=len(rows))]
        first, second = rows.mean(axis=0)
        if a == b:
            # The two copies are interchangeable.
            table[a, a] = (first + second) / 2
        else:
            table[a, b], table[b, a] = first, second
    if np.isnan(table).any():
        raise ValueError("every strategy pair needs at least one match")
    return table


def make_game(mode: str, table: np.ndarray, names: tuple[str, ...]):
    """
    Use one population for PvP and two for the hunt.

    Single-population Alpha-Rank compares a mutant and a resident in their match
    against each other. That suits duels, but ignores how well residents do
    together, which is the point of cooperation. With two populations, a player
    changes strategy while the partner's stays fixed.
    """
    if mode == "pvp":
        return SymmetricGame(table, names)
    return MultiPopulationGame((table, table.T), (names, names))


def profile_names(game) -> tuple[str, ...]:
    """
    Name strategies or joint profiles in state order.
    """
    if isinstance(game, SymmetricGame):
        return game.strategy_labels
    return tuple(" + ".join(labels[i] for labels, i in zip(game.strategy_labels, profile))
                 for profile in game.profiles)


def pair_scores(scores: np.ndarray, names: tuple[str, ...]) -> dict[str, float]:
    """
    Add the scores of mirrored hunt profiles, since the two roles are identical.
    """
    table = scores.reshape(len(names), len(names))
    return {f"{names[a]} + {names[b]}": float(table[a, b] + (table[b, a] if a != b else 0))
            for a in range(len(names)) for b in range(a, len(names))}


@dataclass
class Evaluation:
    """
    Rankings from all matches plus bootstrap uncertainty.

    labels and scores describe strategies in PvP and unordered pairs in the hunt.
    bootstrap has one row of scores per resample. top_share is the fraction of
    resamples in which each label ranks first.
    """

    mode: str
    names: tuple[str, ...]
    table: np.ndarray
    counts: np.ndarray
    game: SymmetricGame | MultiPopulationGame
    labels: tuple[str, ...]
    scores: np.ndarray
    sweep: np.ndarray
    sinks: tuple[tuple[str, ...], ...]
    bootstrap: np.ndarray

    @property
    def top_share(self) -> np.ndarray:
        """
        Split the credit equally when several labels tie for first.
        """
        first = self.bootstrap >= self.bootstrap.max(axis=1, keepdims=True) - 1e-9
        return (first / first.sum(axis=1, keepdims=True)).mean(axis=0)

    def rows(self) -> list[dict]:
        """
        Return the ranking with 95% bootstrap intervals, best first.

        Scores that agree to six decimals are ordered by ranked_first. Otherwise,
        contenders that score near zero on the full data would be lost among the rest.
        """
        low, high = np.percentile(self.bootstrap, [2.5, 97.5], axis=0)
        share = self.top_share
        return [{"label": self.labels[i], "score": float(self.scores[i]), "low": float(low[i]),
                 "high": float(high[i]), "ranked_first": float(share[i])}
                for i in np.lexsort((-share, -self.scores.round(6)))]


def evaluate(mode: str, *, rewards: Rewards = Rewards(), resamples: int = 300, seed: int = 0,
             matches: list[dict] | None = None) -> Evaluation:
    """
    Rank strategies at alpha=100 and repeat the ranking on resampled matches.

    Use the Decimal solver throughout, because resampled tables often give nearly
    decomposable chains that the float64 solver rejects.
    """
    matches = load_matches(mode) if matches is None else matches
    names = strategies(matches)
    outcome = (lambda match: (match["score"], 1 - match["score"])) if mode == "pvp" else (
        lambda match: hunt_rewards(match, rewards))
    groups = samples(matches, outcome)

    def score(table, alpha=ALPHA):
        scores = gth_reference(make_game(mode, table, names), alpha, M)
        return scores if mode == "pvp" else np.array(list(pair_scores(scores, names).values()))

    table = payoff_matrix(groups, len(names))
    game = make_game(mode, table, names)
    labels = names if mode == "pvp" else tuple(pair_scores(np.zeros(len(names) ** 2), names))
    rng = np.random.default_rng(seed)
    states = profile_names(game)
    counts = np.zeros_like(table, dtype=int)
    for (a, b), rows in groups.items():
        counts[a, b] = counts[b, a] = len(rows)
    return Evaluation(
        mode, names, table, counts, game, labels, score(table),
        np.stack([score(table, alpha) for alpha in ALPHAS]),
        tuple(tuple(states[i] for i in sink) for sink in graph_components(response_graph(game)).sinks),
        np.stack([score(payoff_matrix(groups, len(names), rng)) for _ in range(resamples)])
        if resamples else np.empty((0, len(labels))),
    )


def fairness(matches: list[dict]) -> dict[str, tuple[float, float]]:
    """
    Estimate PvP advantages from connection order and starting side, with standard errors.

    Both should be 0.5. The schedule balances them, so a bias adds noise but does
    not favor a strategy.
    """
    score = np.array([match["score"] for match in matches])
    swap = np.array([match["swap"] for match in matches])
    flip = np.array([match["flip"] for match in matches])
    result = {}
    for name, first in (("connection", ~swap), ("side", swap == flip)):
        values = np.where(first, score, 1 - score)
        result[name] = (float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values))))
    return result


def reward_sensitivity(matches: list[dict] | None = None) -> list[dict]:
    """
    Report the top-ranked hunt pair under different golem rewards and death costs.
    """
    matches = load_matches("hunt") if matches is None else matches
    rows = []
    for golem in (1, 2, 4, 6, 8, 10):
        for death in (0, 3, 6):
            result = evaluate("hunt", rewards=Rewards(golem, death), resamples=0, matches=matches)
            best = int(np.argmax(result.scores))
            rows.append({"golem_reward": golem, "death_cost": death,
                         "top_pair": result.labels[best], "score": float(result.scores[best])})
    return rows


def without(matches: list[dict], name: str) -> list[dict]:
    """
    Drop every match that involves one strategy.
    """
    return [match for match in matches if name not in match["strategies"]]


def sink_shares(matches: list[dict], resamples: int = 1000, seed: int = 1) -> dict[str, float]:
    """
    Report how often resampled hunts have a sink component with, and without, "careful".

    A sink without "careful" means that a pair can get stuck not hunting together.
    """
    names = strategies(matches)
    groups = samples(matches, hunt_rewards)
    rng = np.random.default_rng(seed)
    found = np.zeros(2)
    for _ in range(resamples):
        game = make_game("hunt", payoff_matrix(groups, len(names), rng), names)
        states = profile_names(game)
        careful = {any("careful" in states[i] for i in sink)
                   for sink in graph_components(response_graph(game)).sinks}
        found += [True in careful, False in careful]
    return dict(zip(("with_careful", "without_careful"), (found / resamples).tolist()))
