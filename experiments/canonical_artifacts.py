"""
Plotly figures and portable artifacts shared by canonical notebooks and runner.
"""

import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

import plotly.graph_objects as go

from experiments.canonical import CanonicalRun, FIXTURE_PATH
from experiments.graph_figures import response_figure
from alpharank import graph_components, response_graph


def score_figure(run: CanonicalRun) -> go.Figure:
    """
    Show reference curves, reliable float64 samples, and flagged numerical samples.
    """
    figure = go.Figure()
    colors = ("#2563eb", "#dc2626", "#ea580c", "#16a34a")
    alphas = [point.alpha for point in run.sweep.points]
    for state, row in enumerate(run.comparison):
        label = ",".join(row["labels"])
        color = colors[state]
        figure.add_scatter(
            x=alphas, y=run.reference[:, state], name=f"{label} · reference",
            mode="lines", line={"color": color}, legendgroup=label,
        )
        reliable = [point for point in run.sweep.points if point.reliable]
        figure.add_scatter(
            x=[point.alpha for point in reliable],
            y=[point.result.stationary.probabilities[state] for point in reliable],
            mode="markers", marker={"color": color, "size": 4, "symbol": "circle-open"},
            name=f"{label} · float64", legendgroup=label,
        )
        flagged = [point for point in run.sweep.points if not point.reliable and point.result is not None]
        if flagged:
            figure.add_scatter(
                x=[point.alpha for point in flagged],
                y=[point.result.stationary.probabilities[state] for point in flagged],
                mode="markers", marker={"color": color, "size": 6, "symbol": "x"},
                text=["; ".join(point.warnings) for point in flagged],
                hovertemplate="alpha=%{x}<br>score=%{y}<br>%{text}<extra>%{fullData.name}</extra>",
                name=f"{label} · numerical warning", legendgroup=label,
            )
    figure.update_layout(
        title=f"{run.config['title']} · m={run.config['m']}",
        xaxis_title="Selection intensity alpha", xaxis_type="log",
        xaxis_range=[-4, -1 if run.name == "battle_of_the_sexes" else 2],
        yaxis_title="Stationary probability", template="plotly_white",
        yaxis_range=[0, 0.8 if run.name == "biased_rps" else 0.55],
    )
    return figure


def diagnostics_rows(run: CanonicalRun) -> list[dict]:
    """
    Produce one readable diagnostic row per attempted alpha.
    """
    rows = []
    for i, point in enumerate(run.sweep.points):
        diagnostics = None if point.result is None else point.result.stationary.diagnostics
        rows.append({
            "alpha": point.alpha, "reliable": point.reliable,
            "residual_l1": None if diagnostics is None else diagnostics.residual_l1,
            "condition_number": None if diagnostics is None else diagnostics.condition_number,
            "reference_error": None if point.result is None else float(
                max(abs(point.result.stationary.probabilities - run.reference[i]))
            ),
            "warnings": "; ".join(point.warnings), "error": point.error,
        })
    return rows


def write_artifacts(run: CanonicalRun, output_root: str | Path) -> Path:
    """
    Save every score and diagnostic, exact input provenance, and standalone plot.
    """
    output = Path(output_root) / run.name
    run.sweep.write_json(output / "sweep.json")
    manifest = {
        "configuration": run.config,
        "fixture_sha256": sha256(FIXTURE_PATH.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("numpy", "scipy", "marimo", "plotly")},
        "random_seed": None,
        "randomness": "none; deterministic payoff fixtures and solvers",
        "reference_precision_digits": 100,
        "score_atol": run.sweep.score_atol, "tie_atol": run.sweep.tie_atol,
        "stable_points": run.sweep.stable_points,
    }
    for filename, data in (
        ("manifest.json", manifest), ("summary.json", run.summary),
        ("comparison.json", run.comparison), ("diagnostics.json", diagnostics_rows(run)),
    ):
        (output / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    with (output / "reference.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["alpha", *(",".join(row["labels"]) for row in run.comparison)])
        for point, scores in zip(run.sweep.points, run.reference):
            writer.writerow([point.alpha, *scores])
    score_figure(run).write_html(output / "scores.html", include_plotlyjs=True)
    adjacency = response_graph(run.game)
    components = graph_components(adjacency)
    (output / "response_graph.json").write_text(json.dumps({
        "edges": list(zip(*(axis.tolist() for axis in adjacency.nonzero()))),
        "components": components.components, "sink_components": components.sinks,
        "semantics": "weak payoff improvements, not finite-alpha transition probabilities",
    }, indent=2) + "\n")
    response_figure(run.game, title=f"{run.config['title']} · weak-response graph").write_html(
        output / "response_graph.html", include_plotlyjs=True,
    )
    return output
