"""
Inspect reproducible dense/sparse timing and memory measurements.
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path
    import subprocess
    import sys

    import marimo as mo
    import plotly.graph_objects as go
    return Path, go, json, mo, subprocess, sys


@app.cell
def _(mo):
    mo.md("""
    # Sparse scaling measurements

    Each backend runs in a fresh process on the same seeded binary-player game.
    Matrix storage is measured exactly; peak RSS includes the interpreter, inputs,
    and native solver allocations. Timings are single-run observations, not a
    general speed guarantee. Dense cases stop at 256 states; sparse cases reach 1024.
    """)
    return


@app.cell
def _(mo):
    rerun = mo.ui.run_button(label="Run scaling benchmark")
    rerun
    return (rerun,)


@app.cell
def _(Path, json, mo, rerun, subprocess, sys):
    _root = Path(__file__).resolve().parents[1]
    if rerun.value:
        subprocess.run([sys.executable, "-m", "experiments.benchmark_scaling"], cwd=_root, check=True)
    _path = _root / "experiments" / "outputs" / "scaling" / "benchmark.json"
    mo.stop(not _path.exists(), mo.md("Click **Run scaling benchmark** to generate measurements."))
    measurements = json.loads(_path.read_text())
    return (measurements,)


@app.cell
def _(go, measurements):
    figure = go.Figure()
    for _backend in ("dense", "sparse"):
        _rows = [row for row in measurements["measurements"] if row["backend"] == _backend]
        figure.add_scatter(
            x=[row["states"] for row in _rows],
            y=[row["matrix_bytes"] for row in _rows], mode="lines+markers", name=_backend,
        )
    figure.update_layout(title="Exact transition-matrix storage", template="plotly_white",
                         xaxis_type="log", xaxis_title="Profiles",
                         yaxis_type="log", yaxis_title="Bytes")
    figure
    return


@app.cell
def _(measurements, mo):
    mo.vstack([mo.ui.table(measurements["measurements"]),
               mo.accordion({"Benchmark provenance": mo.json(measurements["metadata"])})])
    return


if __name__ == "__main__":
    app.run()
