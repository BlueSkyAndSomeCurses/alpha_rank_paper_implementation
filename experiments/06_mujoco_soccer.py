"""
Reproduce the MuJoCo soccer ranking and the cycles in Figure 13.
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
    run = run_case("mujoco_soccer")
    return (run,)


@app.cell
def _(mo, run):
    mo.md(f"""
    # {run.config['title']}
    Results: [{run.config['result_source']}]({run.config['paper']}).

    **Payoff data:** {run.config['data_source']}  
    **Transform:** {run.config['transform']}

    **Labels:** {run.config['label_note']}.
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
    from alpharank import response_graph as _response_graph

    _graph = _response_graph(run.game)
    _labels = run.config["labels"]
    _rows = []
    for _cycle in run.config["paper_cycles"]:
        _steps = list(zip(_cycle, _cycle[1:] + _cycle[0]))
        _rows.append({
            "paper cycle": " → ".join(_cycle + _cycle[0]),
            "all edges present": all(_graph[_labels.index(a), _labels.index(b)] for a, b in _steps),
        })
    mo.vstack([mo.md("## Cycles in Figure 13"), mo.ui.table(_rows)])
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
