"""
Rank scripted Minecraft bots in PvP duels and a cooperative hunt.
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
    from experiments.minecraft import Rewards, evaluate, fairness, load_matches, reward_sensitivity
    from experiments.minecraft_figures import payoff_figure, ranking_figure, sweep_figure
    return (Rewards, evaluate, fairness, load_matches, mo, payoff_figure, ranking_figure,
            reward_sensitivity, sweep_figure)


@app.cell
def _(mo):
    mo.md("""
    # Alpha-Rank on Minecraft

    Scripted bots played these matches on a real Minecraft 1.21.4 server. All bots
    in a game carry the same kit and differ only in tactics. See
    `docs/minecraft-results.md` for the rules and limitations.

    ## PvP duels
    """)
    return


@app.cell
def _(evaluate, fairness, load_matches, mo, payoff_figure, ranking_figure, sweep_figure):
    _matches = load_matches("pvp")
    _result = evaluate("pvp", matches=_matches)
    mo.vstack([
        payoff_figure(_result), ranking_figure(_result), sweep_figure(_result),
        mo.ui.table(_result.rows()),
        mo.md("**Schedule checks** (mean score of the first connection or side, standard error): "
              + "; ".join(f"{name} {mean:.3f} ± {error:.3f}" for name, (mean, error) in fairness(_matches).items())),
    ])
    return


@app.cell
def _(mo):
    golem = mo.ui.slider(0, 12, value=6, step=1, label="Golem reward", show_value=True)
    death = mo.ui.slider(0, 10, value=3, step=1, label="Death cost", show_value=True)
    mo.vstack([mo.md("## Cooperative hunt\n\nA pig is worth 1. Rewards apply to recorded events, "
                     "so changing them needs no new matches."), golem, death])
    return death, golem


@app.cell
def _(Rewards, death, evaluate, golem, mo, payoff_figure, ranking_figure, sweep_figure):
    _result = evaluate("hunt", rewards=Rewards(golem.value, death.value), resamples=100)
    mo.vstack([
        payoff_figure(_result), ranking_figure(_result), sweep_figure(_result),
        mo.md("**Sink components:** " + "; ".join(", ".join(sink) for sink in _result.sinks)),
    ])
    return


@app.cell
def _(mo, reward_sensitivity):
    mo.vstack([mo.md("### Top pair under other rewards"), mo.ui.table(reward_sensitivity())])
    return


if __name__ == "__main__":
    app.run()
