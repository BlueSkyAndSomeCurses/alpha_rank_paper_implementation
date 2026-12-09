"""
Train Leduc poker agents with PSRO and rank them, instead of using the published table.

Regenerate the committed results from the repository root (a few minutes on 16 cores):

    uv run python -m experiments.leduc_study
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import os

import numpy as np

from alpharank import MultiPopulationGame, graph_components, response_graph
from experiments.empirical import FIXTURES, gth_reference, load_case, state_names
from experiments.psro import PENALTY, Settings, psro


STUDY_PATH = FIXTURES / "leduc_psro.json"
BUDGETS = (500, 2000, 5000, 25_000, 100_000)
SEEDS = range(20)
ALPHA = 100
M = 50


def record(run, **extra) -> dict:
    """
    Keep the payoffs and oracle quality of one PSRO run.
    """
    return {**extra, "payoffs": run.payoffs.round(9).tolist(),
            "quality": [{key: round(value, 6) for key, value in row.items()} for row in run.quality]}


def train(job: tuple[int, int]) -> dict:
    """
    Run PSRO for one training budget and seed.
    """
    episodes, seed = job
    return record(psro(Settings(episodes=episodes), seed), episodes=episodes, seed=seed)


def metagame(run: dict) -> MultiPopulationGame:
    """
    Keep the three trained policies per player, as in the paper.

    The uniform starting policy is left out. Tuyls et al. 2018 describe all three
    published strategies as approximate best responses.
    """
    return MultiPopulationGame(tuple(np.array(run["payoffs"])[:, 1:, 1:]))


def rank(game: MultiPopulationGame) -> dict:
    """
    Score the joint profiles at the paper's largest alpha.

    Two training rounds can give equally good policies, so several profiles may tie.
    """
    scores = gth_reference(game, ALPHA, M)
    names = state_names(game)
    top = [names[i] for i in np.flatnonzero(scores > scores.max() - 1e-6)]
    return {"top_profiles": top, "top_score": float(scores.max()), "scores": dict(zip(names, scores.tolist())),
            "sinks": [[names[i] for i in sink] for sink in graph_components(response_graph(game)).sinks]}


def count_winners(games: list[MultiPopulationGame]) -> dict[str, float]:
    """
    Count how often each profile ranks first, splitting the credit for ties.
    """
    counts = Counter()
    for game in games:
        top = rank(game)["top_profiles"]
        for profile in top:
            counts[profile] += 1 / len(top)
    return dict(counts.most_common())


def illegal_moves(game: MultiPopulationGame) -> np.ndarray:
    """
    Return both players' expected number of illegal moves per game, for every profile.

    Poker itself is zero-sum, so the sum of payoffs contains only penalties.
    """
    return sum(game.payoffs) / PENALTY


def quality(run: dict) -> float:
    """
    Average how much of the gain from uniform play to a best response the oracles achieve.
    """
    return float(np.mean([(row["oracle"] - row["uniform"]) / (row["best_response"] - row["uniform"])
                          for row in run["quality"]]))


def load_study() -> dict:
    """
    Read the committed training results.
    """
    return json.loads(STUDY_PATH.read_text())


def summarize(study: dict) -> list[dict]:
    """
    Summarize each training budget, then exact best responses and the published table.
    """
    rows = []
    for episodes in study["budgets"]:
        runs = [run for run in study["runs"] if run["episodes"] == episodes]
        games = [metagame(run) for run in runs]
        winners = count_winners(games)
        rows.append({
            "agents": f"{episodes:,} games", "runs": len(runs), "oracle_quality": float(np.mean(list(map(quality, runs)))),
            "illegal_moves": float(np.mean(list(map(illegal_moves, games)))),
            "(0,0)_first": winners.get("(0,0)", 0), "(2,2)_first": winners.get("(2,2)", 0), "winners": winners,
        })
    for name, game, value in (("exact best responses", metagame(study["exact"]), 1.0),
                              ("paper's table", load_case("leduc_poker")[1], None)):
        winners = count_winners([game])
        rows.append({"agents": name, "runs": 1, "oracle_quality": value, "illegal_moves": float(illegal_moves(game).mean()),
                     "(0,0)_first": winners.get("(0,0)", 0), "(2,2)_first": winners.get("(2,2)", 0), "winners": winners})
    return rows


def winners_figure(study: dict):
    """
    Show how often each profile ranks first at each training budget.
    """
    import plotly.graph_objects as go

    rows = summarize(study)[:len(study["budgets"])]
    profiles = [f"({a},{b})" for a, b in product(range(3), repeat=2)]
    counts = [[row["winners"].get(profile, 0) for row in rows] for profile in profiles]
    figure = go.Figure(go.Heatmap(
        z=counts, x=[row["agents"] for row in rows], y=profiles, texttemplate="%{z}", xgap=2, ygap=2,
        zmin=0, zmax=len(SEEDS), colorscale=[[0, "#f4f7fb"], [1, "#257de0"]], colorbar={"title": "Runs"},
        hovertemplate="%{y} ranks first in %{z} runs<br>%{x}<extra></extra>",
    ))
    figure.update_layout(
        title={"text": "Leduc poker · top-ranked profile in 20 PSRO runs<br><sup>(0,0) pairs the first trained "
                       "agents and (2,2) the last. The paper's table ranks (0,0) first.</sup>"},
        xaxis={"title": "Training games per agent", "type": "category"},
        yaxis={"title": "Profile", "type": "category", "autorange": "reversed"}, template="plotly_white", height=520,
    )
    return figure


def main():
    """
    Train all agents, save their payoffs, and print the summary.
    """
    # One thread per process; this must be set before the workers import NumPy.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(name, "1")
    with ProcessPoolExecutor() as pool:
        runs = list(pool.map(train, product(BUDGETS, SEEDS)))
    study = {"source": "Trained by experiments/leduc_study.py; policy 0 of each player is uniform random",
             "budgets": list(BUDGETS), "exact": record(psro(exact=True)), "runs": runs}
    STUDY_PATH.write_text(json.dumps(study) + "\n")
    for row in summarize(study):
        print(row)


if __name__ == "__main__":
    main()
