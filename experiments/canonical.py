"""
Canonical fixtures and independent high-precision checks for Figures 6–8.
"""

from dataclasses import dataclass
from decimal import Decimal, localcontext
from itertools import product
import json
from pathlib import Path

import numpy as np

from alpharank import MultiPopulationGame, SymmetricGame, geometric_alphas, sweep_alpha
from alpharank.sweep import SweepResult


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "canonical.json"


def load_case(name: str):
    """
    Load the exact transcribed payoffs and explicit reproduction configuration.
    """
    fixture = json.loads(FIXTURE_PATH.read_text())
    config = {"paper": fixture["paper"], "m": fixture["m"],
              "grid_policy": fixture["grid_policy"], **fixture["cases"][name]}
    if config["mode"] == "symmetric":
        game = SymmetricGame(config["payoffs"], tuple(config["labels"]))
    else:
        game = MultiPopulationGame(tuple(config["payoffs"]), tuple(map(tuple, config["labels"])))
    return config, game


def tree_reference(game, alpha: float, m: int, *, precision: int = 100) -> np.ndarray:
    """
    Independently compute tiny-chain stationary weights using directed spanning trees.

    Rebuild rates in Decimal from the payoff tables, without calling the production
    fixation, transition, or stationary solvers. Enumerate trees pointing toward
    each root and sum products of their edge rates (Markov chain tree theorem).
    This avoids cancellation in nearly decomposable chains. Exponential runtime
    limits this experiment-only reference to at most four states.
    """
    profiles = tuple(game.profiles)
    size = len(profiles)
    if size > 4:
        raise ValueError("tree reference is limited to four states")
    if size == 1:
        return np.ones(1)
    with localcontext() as context:
        context.prec = precision
        intensity = Decimal(str(alpha))
        degree = sum(n - 1 for n in game.profiles.strategy_counts)
        rates = [[Decimal(0) for _ in profiles] for _ in profiles]
        for i, resident in enumerate(profiles):
            for j, mutant in enumerate(profiles):
                changed = [k for k, (a, b) in enumerate(zip(resident, mutant)) if a != b]
                if len(changed) != 1:
                    continue
                if isinstance(game, SymmetricGame):
                    new = game.payoffs[mutant[0], resident[0]]
                    old = game.payoffs[resident[0], mutant[0]]
                else:
                    player = changed[0]
                    new = game.payoffs[player][mutant]
                    old = game.payoffs[player][resident]
                strength = intensity * (Decimal(str(new)) - Decimal(str(old)))
                rho = Decimal(1) / m if strength == 0 else (
                    (1 - (-strength).exp()) / (1 - (-m * strength).exp())
                )
                rates[i][j] = rho / degree

        weights = []
        for root in range(size):
            others = [i for i in range(size) if i != root]
            options = [[j for j in range(size) if rates[i][j] > 0] for i in others]
            weight = Decimal(0)
            for targets in product(*options):
                edges = dict(zip(others, targets))
                valid = True
                for start in others:
                    visited = set()
                    node = start
                    while node != root:
                        if node in visited:
                            valid = False
                            break
                        visited.add(node)
                        node = edges[node]
                    if not valid:
                        break
                if valid:
                    term = Decimal(1)
                    for source, target in edges.items():
                        term *= rates[source][target]
                    weight += term
            weights.append(weight)
        total = sum(weights)
        return np.array([float(weight / total) for weight in weights])


@dataclass
class CanonicalRun:
    """
    Production sweep, independent reference, and paper-table comparison.
    """

    name: str
    config: dict
    game: SymmetricGame | MultiPopulationGame
    sweep: SweepResult
    reference: np.ndarray
    comparison: list[dict]
    summary: dict


def run_case(name: str) -> CanonicalRun:
    """
    Evaluate the paper's plotted range without suppressing numerical limitations.
    """
    config, game = load_case(name)
    alphas = geometric_alphas(config["alpha_start"], config["alpha_stop"], num=config["num"])
    sweep = sweep_alpha(game, alphas, m=config["m"])
    reference = np.stack([tree_reference(game, alpha, config["m"]) for alpha in alphas])
    labels = [entry.labels for entry in sorted(
        next(point.result for point in sweep.points if point.result is not None).rankings,
        key=lambda entry: entry.profile,
    )]
    final = sweep.points[-1].result
    final_entries = {} if final is None else {entry.profile: entry for entry in final.rankings}
    rounded = [round(float(score), 2) for score in reference[-1]]
    dense_ranks = {score: rank for rank, score in enumerate(sorted(set(rounded), reverse=True), 1)}
    comparison = []
    for state, profile in enumerate(game.profiles):
        entry = final_entries.get(profile)
        comparison.append({
            "profile": list(profile), "labels": list(labels[state]),
            "float64_score": None if entry is None else entry.score,
            "float64_competition_rank": None if entry is None else entry.rank,
            "reference_score": float(reference[-1, state]),
            "rounded_reference_score": rounded[state],
            "rounded_dense_rank": dense_ranks[rounded[state]],
            "paper_score": config["paper_display_scores"][state],
            "paper_rank": config["paper_display_ranks"][state],
        })
    errors = [(point.alpha, float(np.max(abs(point.result.stationary.probabilities - reference[i]))))
              for i, point in enumerate(sweep.points) if point.result is not None]
    reliable_errors = [error for alpha, error in errors
                       if next(point for point in sweep.points if point.alpha == alpha).reliable]
    summary = {
        "case": name, "status": sweep.status, "selected_alpha": sweep.selected_alpha,
        "comparison_alpha": alphas[-1],
        "comparison_alpha_policy": "plotted endpoint, not an automatically selected alpha",
        "warning_points": sum(bool(point.warnings) for point in sweep.points),
        "failed_points": sum(point.error is not None for point in sweep.points),
        "max_float64_reference_error": max(error for _, error in errors),
        "max_reliable_reference_error": max(reliable_errors, default=None),
        "paper_table_matches": all(
            row["rounded_reference_score"] == row["paper_score"]
            and row["rounded_dense_rank"] == row["paper_rank"] for row in comparison
        ),
        "reference_method": "100-digit Decimal directed spanning-tree enumeration",
    }
    return CanonicalRun(name, config, game, sweep, reference, comparison, summary)
