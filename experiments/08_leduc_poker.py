"""
Reproduce the published Leduc poker ranking, then train and rank our own agents.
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
    from experiments.empirical import run_case
    from experiments.empirical_artifacts import (
        diagnostics_rows, dynamics_figure, sweep_figure, write_artifacts,
    )
    return Path, diagnostics_rows, dynamics_figure, mo, run_case, sweep_figure, write_artifacts


@app.cell
def _(run_case):
    run = run_case("leduc_poker")
    return (run,)


@app.cell
def _(mo, run):
    mo.md(f"""
    # {run.config['title']}
    Results: [{run.config['result_source']}]({run.config['paper']}).

    **Payoff data:** {run.config['data_source']}  
    **Transform:** {run.config['transform']}

    The payoffs are not zero-sum because illegal moves are penalized.
    """)
    return


@app.cell
def _(mo, run):
    mo.md(f"""
    **Paper scores and ranks match:** {run.summary['paper_table_matches']}.  
    **Maximum difference from the plotted curves:** {run.summary['max_labelled_curve_error']:.2g}.  
    **Endpoint difference from the Decimal reference:** {run.summary['endpoint_reference_error']:.2g}.  
    **Sweep status:** {run.sweep.status}; {run.summary['warning_points']} of
    {len(run.sweep.points)} points have float64 warnings.  
    **Sink component sizes:** {run.summary['sink_component_sizes']} of {run.summary['states']} states.
    """)
    return


@app.cell
def _(run, sweep_figure):
    sweep_figure(run)
    return


@app.cell
def _(mo, run):
    mo.ui.table(run.comparison)
    return


@app.cell
def _(dynamics_figure, run):
    dynamics_figure(run)
    return


@app.cell
def _(mo):
    from experiments.leduc_study import load_study as _load_study, summarize as _summarize, winners_figure as _winners_figure

    _study = _load_study()
    mo.vstack([
        mo.md("""
        ## Our own agents

        The results above use the published payoff table. Here we implement the game
        and train the agents ourselves with PSRO. Well-trained agents give a different
        winner: the last pair `(2,2)`, not the first pair `(0,0)`.
        """),
        _winners_figure(_study), mo.ui.table(_summarize(_study)),
    ])
    return


@app.cell
def _(mo):
    episodes = mo.ui.slider(steps=[500, 2000, 5000, 25_000], value=5000, label="Training games per agent", show_value=True)
    seed = mo.ui.number(start=0, stop=10_000, value=100, label="Seed")
    start = mo.ui.run_button(label="Train new agents")
    mo.vstack([mo.md("### Train a new set (up to about 10 seconds)"), episodes, seed, start])
    return episodes, seed, start


@app.cell
def _(episodes, mo, seed, start):
    from experiments.leduc_study import metagame as _metagame, rank as _rank, train as _train

    mo.stop(not start.value)
    _run = _train((episodes.value, int(seed.value)))
    _result = _rank(_metagame(_run))
    mo.vstack([
        mo.md(f"**Ranked first:** {', '.join(_result['top_profiles'])} with score {_result['top_score']:.2f}."),
        mo.ui.table([{"profile": name, "score": score} for name, score in _result["scores"].items()]),
        mo.md("Each agent's payoff against the opponents it trained on:"), mo.ui.table(_run["quality"]),
    ])
    return


@app.cell
def _(diagnostics_rows, mo, run):
    mo.accordion({"Full sweep diagnostics": mo.ui.table(diagnostics_rows(run))})
    return


@app.cell
def _(mo):
    save = mo.ui.run_button(label="Save reproduction artifacts")
    save
    return (save,)


@app.cell
def _(Path, mo, run, save, write_artifacts):
    mo.stop(not save.value)
    _output = write_artifacts(run, Path(__file__).resolve().parent / "outputs" / "empirical")
    mo.md(f"Saved sweep, comparison, response graph, manifest, and Plotly HTML to `{_output}`.")
    return


if __name__ == "__main__":
    app.run()
