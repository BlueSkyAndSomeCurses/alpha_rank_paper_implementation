"""
Reproduce the Kuhn poker rankings and measure their payoff-sampling noise.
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
def _(mo):
    players = mo.ui.radio({"3 players": "kuhn_poker_3p", "4 players": "kuhn_poker_4p"}, value="3 players")
    players
    return (players,)


@app.cell
def _(players, run_case):
    run = run_case(players.value)
    return (run,)


@app.cell
def _(mo, run):
    mo.md(f"""
    # {run.config['title']}
    Results: [{run.config['result_source']}]({run.config['paper']}).

    **Payoff data:** {run.config['data_source']}  
    **Transform:** {run.config['transform']}

    Profile `(2,3,3)` means player 1 uses the oracle from fictitious-play round 2
    and players 2 and 3 use round 3. Strategy 0 is uniform random.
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
def _(mo, run):
    from experiments.empirical import kuhn_exact_scores as _kuhn_exact_scores

    _exact = _kuhn_exact_scores(run.config["players"])
    _rows = [{"profile": name, "exact-payoff score": score}
             for name, score in sorted(_exact.items(), key=lambda item: -item[1])[:5]]
    mo.vstack([
        mo.md("""
        ## Effect of payoff sampling

        The paper estimates each payoff from 100 episodes. Computing the same
        oracles' expected payoffs exactly changes the scores: all mass goes to
        two profiles that differ only in player 1's strategy and tie.
        """),
        mo.ui.table(_rows),
    ])
    return


@app.cell
def _(mo):
    from experiments.empirical import kuhn_seed_study as _kuhn_seed_study
    from experiments.empirical_artifacts import seed_figure as _seed_figure

    _rows = _kuhn_seed_study()
    mo.vstack([_seed_figure(_rows), mo.accordion({"Seed study": mo.ui.table(_rows)})])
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
