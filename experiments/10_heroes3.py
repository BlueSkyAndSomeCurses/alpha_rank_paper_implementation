"""
Rank Heroes of Might and Magic III town armies and battle tactics in simulated battles.
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import sys as _sys

    # Marimo puts the notebook directory, rather than the repository, on sys.path.
    _root = str(Path(__file__).resolve().parents[1])
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    import marimo as mo
    from experiments.heroes3 import TOWNS
    from experiments.heroes3_study import (
        describe, evaluate_tournament, load, overview, side_balance, tactics_by_town)
    from experiments.minecraft_figures import payoff_figure, ranking_figure, sweep_figure
    data = load()["tournaments"]
    return (TOWNS, data, describe, evaluate_tournament, mo, overview, payoff_figure, ranking_figure,
            side_balance, sweep_figure, tactics_by_town)


@app.cell
def _(mo):
    mo.md("""
    # Alpha-Rank on Heroes of Might and Magic III

    Battles come from our own simulator of Heroes III combat (`experiments/heroes3.py`),
    with creature statistics from the Shadow of Death expansion. There are no heroes,
    spells, war machines or obstacles. See `docs/heroes3-results.md` for the rules and
    limitations. Each battle scores 1 for a win, 0.5 for a draw and 0 for a loss.

    ## Town armies
    """)
    return


@app.cell
def _(data, describe, mo):
    tournament = mo.ui.dropdown(
        {describe(name, setting): name for name, setting in data.items() if setting["kind"] == "towns"},
        value=describe("towns-2w", data["towns-2w"]), label="Tournament")
    tournament
    return (tournament,)


@app.cell
def _(data, evaluate_tournament, mo, payoff_figure, ranking_figure, side_balance, sweep_figure, tournament):
    _result = evaluate_tournament(tournament.value, resamples=200, data=data)
    _balance = side_balance(data[tournament.value]["records"])
    mo.vstack([
        payoff_figure(_result, title="Heroes III towns"),
        ranking_figure(_result, title="Heroes III towns"),
        sweep_figure(_result, title="Heroes III towns"),
        mo.md(f"**Sink components:** {'; '.join(', '.join(s) for s in _result.sinks)}. "
              f"**Attacker's score in mirror battles:** {_balance['attacker_score']:.2f}."),
    ])
    return


@app.cell
def _(data, mo, overview):
    mo.vstack([mo.md("### Every tournament"), mo.ui.table(overview(resamples=100, data=data))])
    return


@app.cell
def _(mo):
    mo.md("""
    ## Battle tactics

    Both sides field the same town's army, with two weeks of growth, and differ only
    in how they play. Every town is played.
    """)
    return


@app.cell
def _(TOWNS, mo):
    town = mo.ui.dropdown(["All towns", *TOWNS], value="All towns", label="Army")
    town
    return (town,)


@app.cell
def _(data, evaluate_tournament, mo, payoff_figure, ranking_figure, sweep_figure, town):
    _result = evaluate_tournament("tactics", None if town.value == "All towns" else town.value,
                                  resamples=200, data=data)
    mo.vstack([
        payoff_figure(_result, title=f"Heroes III tactics ({town.value})"),
        ranking_figure(_result, title=f"Heroes III tactics ({town.value})"),
        sweep_figure(_result, title=f"Heroes III tactics ({town.value})"),
        mo.md("**Sink components:** " + "; ".join(", ".join(s) for s in _result.sinks)),
    ])
    return


@app.cell
def _(data, mo, tactics_by_town):
    mo.vstack([mo.md("### Best tactic for each town"), mo.ui.table(tactics_by_town(resamples=100, data=data))])
    return


if __name__ == "__main__":
    app.run()
