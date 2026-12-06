"""
Explore finite-alpha stability on a synthetic game with marimo and Plotly.
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import platform
    from importlib.metadata import version
    from pathlib import Path

    import marimo as mo
    import plotly.graph_objects as go

    from alpharank import SymmetricGame, geometric_alphas, sweep_alpha
    return Path, SymmetricGame, geometric_alphas, go, json, mo, platform, sweep_alpha, version


@app.cell
def _(mo):
    mo.md("""
    # Alpha sweep: synthetic validation example

    Strategy B has a pairwise payoff advantage over A. These are illustrative
    parameters, not a reproduction of a paper figure. Selection requires a stable,
    warning-free final window; it does not prove convergence as alpha tends to infinity.
    Increasing the endpoint to 1000 demonstrates numerical limits.
    """)
    return


@app.cell
def _(mo):
    endpoint = mo.ui.dropdown(options={"10": 10.0, "100": 100.0, "1000": 1000.0}, value="10", label="Maximum alpha")
    mo.hstack([endpoint])
    return (endpoint,)


@app.cell
def _(SymmetricGame, endpoint, geometric_alphas, sweep_alpha):
    game = SymmetricGame([[0, 0], [1, 0]], ("A", "B"))
    sweep = sweep_alpha(game, geometric_alphas(0.001, endpoint.value, num=40), m=10)
    return game, sweep


@app.cell
def _(game, go, sweep):
    figure = go.Figure()
    for _state, _label in enumerate(game.strategy_labels):
        figure.add_scatter(
            x=[point.alpha for point in sweep.points],
            y=[None if point.result is None else float(point.result.stationary.probabilities[_state]) for point in sweep.points],
            mode="lines+markers",
            name=_label,
            connectgaps=False,
            text=["; ".join(point.warnings) or point.error or "No numerical warnings" for point in sweep.points],
            hovertemplate="alpha=%{x}<br>score=%{y}<br>%{text}<extra>%{fullData.name}</extra>",
        )
    for _point in sweep.points:
        if not _point.reliable:
            figure.add_vline(x=_point.alpha, line_color="red", line_dash="dot", opacity=0.3)
    if sweep.selected_alpha is not None:
        figure.add_vline(x=sweep.selected_alpha, line_color="green", line_dash="dash")
    figure.update_layout(
        title="Scores across alpha (red: numerical issue; green: selected alpha)",
        xaxis_title="Selection intensity alpha", xaxis_type="log",
        yaxis_title="Stationary probability", yaxis_range=[0, 1],
    )
    figure
    return (figure,)


@app.cell
def _(mo, sweep):
    mo.vstack([
        mo.md(f"**Status:** {sweep.status}. **Selected alpha:** {sweep.selected_alpha}. "
              f"**Stable windows:** {sweep.stable_windows}. "
              "Window selection compares all scores and ranks across four consecutive points."),
        mo.ui.table([
            {"alpha": point.alpha, "score change (max)": point.score_change_linf,
             "ranks changed": point.ranks_changed,
             "residual": None if point.result is None else point.result.stationary.diagnostics.residual_l1,
             "warnings": "; ".join(point.warnings), "error": point.error}
            for point in sweep.points
        ]),
    ])
    return


@app.cell
def _(mo):
    save = mo.ui.run_button(label="Save sweep JSON and Plotly HTML")
    save
    return (save,)


@app.cell
def _(Path, figure, game, json, mo, platform, save, sweep, version):
    mo.stop(not save.value)
    _output = Path(__file__).resolve().parent / "outputs" / "alpha_sweep"
    sweep.write_json(_output / "sweep.json")
    (_output / "game.json").write_text(json.dumps({
        "description": "Synthetic two-strategy dominance game",
        "payoffs": game.payoffs.tolist(), "labels": game.strategy_labels,
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("numpy", "scipy", "marimo", "plotly")},
    }, indent=2) + "\n")
    figure.write_html(_output / "scores.html", include_plotlyjs=True)
    mo.md(f"Saved complete sweep, game fixture, and interactive plot to `{_output}`.")
    return


if __name__ == "__main__":
    app.run()
