"""
Plotly figures for the Minecraft PvP and cooperative-hunt evaluations.

Each figure takes an optional title, so other duel tournaments can reuse them.
"""

import numpy as np
import plotly.graph_objects as go

from experiments.empirical_artifacts import COLORS, NEUTRAL
from experiments.minecraft import ALPHA, ALPHAS, M, Evaluation


TITLES = {"pvp": "Minecraft PvP", "hunt": "Minecraft hunt"}


def payoff_figure(result: Evaluation, title: str | None = None) -> go.Figure:
    """
    Show each row strategy's mean payoff against, or alongside, each column strategy.
    """
    pvp = result.mode == "pvp"
    order = np.argsort(-result.table.mean(axis=1), kind="stable")
    names = [result.names[i] for i in order]
    table = result.table[np.ix_(order, order)]
    figure = go.Figure(go.Heatmap(
        z=table, x=names, y=names, texttemplate="%{z:.2f}", xgap=2, ygap=2,
        colorscale=[[0, "#ec4647"], [0.5, "#efefef"], [1, "#257de0"]] if pvp
        else [[0, "#ffffff"], [1, "#257de0"]],
        zmin=0 if pvp else None, zmax=1 if pvp else None,
        colorbar={"title": "Score" if pvp else "Reward"},
        hovertemplate=("%{y} vs %{x}" if pvp else "%{y} with %{x}") + ": %{z:.3f}<extra></extra>",
    ))
    figure.update_layout(
        title=f"{title or TITLES[result.mode]} · mean payoff of the row strategy",
        xaxis={"title": "Opponent" if pvp else "Partner", "side": "bottom"},
        yaxis={"autorange": "reversed"}, template="plotly_white", height=520,
    )
    return figure


def ranking_figure(result: Evaluation, limit: int = 10, title: str | None = None) -> go.Figure:
    """
    Show scores with 95% bootstrap intervals, best first.

    If there are more than limit labels, also drop those that stay below 0.001.
    """
    rows, note = result.rows(), ""
    if len(rows) > limit:
        rows = [row for row in rows if max(row["score"], row["high"]) >= 1e-3][:limit]
        note = f" Top {len(rows)} of {len(result.labels)} pairs."
    figure = go.Figure(go.Bar(
        x=[row["score"] for row in rows], y=[row["label"] for row in rows], orientation="h",
        marker={"color": COLORS[0]},
        error_x={"type": "data", "symmetric": False, "color": "#191919", "thickness": 1.5,
                 "array": [max(0, row["high"] - row["score"]) for row in rows],
                 "arrayminus": [max(0, row["score"] - row["low"]) for row in rows]},
        customdata=[[row["low"], row["high"], row["ranked_first"]] for row in rows],
        hovertemplate="%{y}: %{x:.3f}<br>95% interval %{customdata[0]:.3f} to %{customdata[1]:.3f}"
                      "<br>first in %{customdata[2]:.0%} of resamples<extra></extra>",
    ))
    figure.update_layout(
        title={"text": f"{title or TITLES[result.mode]} · Alpha-Rank scores<br><sup>alpha={ALPHA}, m={M}. "
                       f"Bars: all matches. Whiskers: 95% bootstrap interval over matches.{note}</sup>"},
        xaxis={"title": "Stationary probability", "range": [0, 1.02]},
        yaxis={"autorange": "reversed"}, template="plotly_white", height=200 + 34 * len(rows), bargap=0.4,
    )
    return figure


def sweep_figure(result: Evaluation, limit: int = 8, title: str | None = None) -> go.Figure:
    """
    Show the highest-scoring labels across selection intensities.
    """
    figure = go.Figure()
    top = np.argsort(-result.sweep.max(axis=0), kind="stable")[:limit]
    for color, i in zip((*COLORS, NEUTRAL), top):
        figure.add_scatter(x=ALPHAS, y=result.sweep[:, i], mode="lines", name=result.labels[i],
                           line={"color": color, "width": 2},
                           hovertemplate="alpha=%{x:.3g}<br>score=%{y:.3f}<extra>%{fullData.name}</extra>")
    figure.update_layout(
        title=f"{title or TITLES[result.mode]} · scores by selection intensity",
        xaxis={"title": "Selection intensity alpha", "type": "log", "dtick": 1, "exponentformat": "power"},
        yaxis={"title": "Stationary probability", "rangemode": "tozero"},
        template="plotly_white", height=460,
    )
    return figure
