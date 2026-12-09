"""
Plotly figures and portable artifacts for the empirical metagame notebooks and runner.
"""

from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
import plotly.graph_objects as go

from alpharank import graph_components, response_graph
from experiments import poker
from experiments.empirical import (
    CURVES_PATH, EMPIRICAL_PATH, PAPER_CURVE_ATOL, EmpiricalRun, state_names,
)
from experiments.graph_figures import response_figure


# Fixed categorical order; further paper-labelled states share the neutral color.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
NEUTRAL = "#9c9c9c"


def sweep_figure(run: EmpiricalRun) -> go.Figure:
    """
    Draw the paper's curves as lines and this implementation's scores as markers.

    Color the first eight strategies in the paper's table. Crosses mark float64
    warnings; hover text shows the score and any warning.
    """
    figure = go.Figure()
    names = state_names(run.game)
    alphas = [point.alpha for point in run.sweep.points]
    symbols = ["circle-open" if point.reliable else "x-thin-open" for point in run.sweep.points]
    notes = ["; ".join(point.warnings) or "no warnings" for point in run.sweep.points]
    for i, row in enumerate(run.comparison):
        label = row["label"]
        color = COLORS[i] if i < len(COLORS) else NEUTRAL
        figure.add_scatter(
            x=alphas, y=run.paper_scores[label], mode="lines", name=label, legendgroup=label,
            line={"color": color, "width": 2},
            hovertemplate="alpha=%{x:.4g}<br>paper=%{y:.6f}<extra>%{fullData.name}</extra>",
        )
        figure.add_scatter(
            x=alphas, y=run.scores[:, names.index(label)], mode="markers", name=label,
            legendgroup=label, showlegend=False, text=notes,
            marker={"color": color, "size": 8, "symbol": symbols, "line": {"width": 2, "color": color}},
            hovertemplate="alpha=%{x:.4g}<br>computed=%{y:.6f}<br>%{text}<extra>%{fullData.name}</extra>",
        )
    figure.update_layout(
        title={"text": f"{run.config['title']} · m={run.config['m']}<br>"
                       "<sup>Lines: paper. Circles: this implementation. Crosses: float64 warning.</sup>"},
        xaxis={"title": "Selection intensity alpha", "type": "log", "dtick": 1, "exponentformat": "power"},
        yaxis={"title": "Stationary probability", "rangemode": "tozero"},
        template="plotly_white", height=520,
    )
    return figure


def dynamics_figure(run: EmpiricalRun) -> go.Figure:
    """
    Draw weak responses among all states of small games, or the paper's listed profiles.
    """
    names = state_names(run.game)
    states = None
    title = f"{run.config['title']} · weak-response graph"
    if len(names) > 12:
        states = [names.index(row["label"]) for row in run.comparison]
        title += f" ({len(states)} of {len(names)} profiles)"
    return response_figure(run.game, title=title, states=states)


def seed_figure(rows: list[dict]) -> go.Figure:
    """
    Show the winning profile's score for each payoff-sampling seed.
    """
    figure = go.Figure(go.Bar(
        x=[row["top_score"] for row in rows], y=[str(row["seed"]) for row in rows], orientation="h",
        text=[row["top_profile"] for row in rows], textposition="outside",
        marker={"color": [COLORS[0] if row["seed"] == 5 else NEUTRAL for row in rows]},
        hovertemplate="seed=%{y}<br>winner=%{text}<br>score=%{x:.4f}<extra></extra>",
    ))
    figure.update_layout(
        title={"text": "Top-ranked 3-player Kuhn profile by sampling seed<br>"
                       "<sup>Identical oracles, 100 episodes per entry. Blue: the paper's sample.</sup>"},
        xaxis={"title": "Score of the top profile", "range": [0, 1.12]},
        yaxis={"title": "Sampling seed", "type": "category", "autorange": "reversed", "dtick": 1},
        template="plotly_white", height=600, bargap=0.35,
    )
    return figure


def diagnostics_rows(run: EmpiricalRun) -> list[dict]:
    """
    Report solver diagnostics and labelled-curve error at each paper alpha.
    """
    names = state_names(run.game)
    rows = []
    for i, point in enumerate(run.sweep.points):
        diagnostics = point.result.stationary.diagnostics
        condition = diagnostics.condition_number
        rows.append({
            "alpha": point.alpha, "reliable": point.reliable,
            "paper_curve_error": max(float(abs(run.scores[i, names.index(label)] - curve[i]))
                                     for label, curve in run.paper_scores.items()),
            "residual_l1": diagnostics.residual_l1,
            "condition_number": condition if np.isfinite(condition) else None,
            "warnings": "; ".join(point.warnings),
        })
    return rows


def write_artifacts(run: EmpiricalRun, output_root: str | Path) -> Path:
    """
    Save the sweep, comparisons, response graph, input provenance, and figures.
    """
    output = Path(output_root) / run.name
    run.sweep.write_json(output / "sweep.json")
    adjacency = response_graph(run.game)
    components = graph_components(adjacency)
    inputs = [EMPIRICAL_PATH, CURVES_PATH] + ([Path(poker.__file__)] if run.config["mode"] == "kuhn" else [])
    manifest = {
        "configuration": run.config,
        "fixture_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in inputs},
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("numpy", "scipy", "marimo", "plotly")},
        "paper_curve_atol": PAPER_CURVE_ATOL,
        "score_atol": run.sweep.score_atol, "tie_atol": run.sweep.tie_atol,
        "stable_points": run.sweep.stable_points,
    }
    graph = {
        "states": state_names(run.game),
        "edges": list(zip(*(axis.tolist() for axis in adjacency.nonzero()))),
        "components": components.components, "sink_components": components.sinks,
        "semantics": "weak payoff improvements, not finite-alpha transition probabilities",
    }
    for filename, data in (
        ("manifest.json", manifest), ("summary.json", run.summary),
        ("comparison.json", run.comparison), ("diagnostics.json", diagnostics_rows(run)),
        ("response_graph.json", graph),
    ):
        (output / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    sweep_figure(run).write_html(output / "scores.html", include_plotlyjs=True)
    dynamics_figure(run).write_html(output / "response_graph.html", include_plotlyjs=True)
    return output
