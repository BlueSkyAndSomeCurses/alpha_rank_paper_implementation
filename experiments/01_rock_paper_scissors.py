"""
Reproduce the canonical rock_paper_scissors score sweep and ranking table.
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
    from experiments.canonical import run_case
    from experiments.canonical_artifacts import diagnostics_rows, score_figure, write_artifacts
    from experiments.graph_figures import response_figure
    return Path, diagnostics_rows, mo, response_figure, run_case, score_figure, write_artifacts


@app.cell
def _(run_case):
    run = run_case("rock_paper_scissors")
    return (run,)


@app.cell
def _(mo, run):
    mo.md(f"""
    # {run.config['title']}
    Source: [{run.config['source']}]({run.config['paper']}).
    Population size: **{run.config['m']}**. {run.config['grid_policy']}.

    Float64 samples are checked against an independent 100-digit spanning-tree
    reference. Cross markers flag numerical warnings; the full record is retained.
    Endpoint comparisons use the paper's displayed precision and dense ranking.
    Exact finite-alpha scores and API competition ranks are shown separately.
    """)
    return


@app.cell
def _(mo, run):
    mo.md(f"""
    **Payoffs:** `{run.config['payoffs']}`  
    **Strategy order:** `{run.config['labels']}`  
    **Sweep status:** {run.sweep.status}; **selected alpha:** {run.sweep.selected_alpha}.  
    **Comparison alpha:** {run.summary['comparison_alpha']} (plotted endpoint,
    not an automatically selected alpha).  
    **Paper table matches at displayed precision:** {run.summary['paper_table_matches']}.  
    **Maximum float64/reference error:** {run.summary['max_float64_reference_error']:.3g}.
    """)
    return


@app.cell
def _(run, score_figure):
    score_figure(run)
    return


@app.cell
def _(mo, run):
    mo.ui.table(run.comparison)
    return


@app.cell
def _(response_figure, run):
    response_figure(run.game, title="Weak-response graph · sink components highlighted")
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
    _output = write_artifacts(run, Path(__file__).resolve().parent / "outputs" / "canonical")
    mo.md(f"Saved sweep, reference, comparison, manifest, and Plotly HTML to `{_output}`.")
    return


if __name__ == "__main__":
    app.run()

