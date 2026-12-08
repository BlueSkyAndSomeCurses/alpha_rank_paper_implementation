"""
Small-game Plotly response graphs with sink components highlighted.
"""

import math

import plotly.graph_objects as go

from alpharank import SymmetricGame, graph_components, response_graph


def _label_side(x: float, y: float) -> str:
    """
    Place a label on the outer side of its node, away from the edges.
    """
    vertical = "top" if y > 0.3 else "bottom" if y < -0.3 else "middle"
    horizontal = "right" if x > 0.3 else "left" if x < -0.3 else "center"
    return "top center" if vertical == "middle" and horizontal == "center" else f"{vertical} {horizontal}"


def response_figure(game, *, title="Weak-response graph", states=None):
    """
    Draw directed weak-improvement edges on a circle, coloring each sink SCC.

    These edges are payoff comparisons, not finite-alpha transition weights.
    Use the component API directly for larger graphs; drawing is capped at 50 nodes.
    states selects the state indices to draw, in circular order. Sink components
    are always computed on the full graph, so a subset may hide parts of them.
    """
    adjacency = response_graph(game)
    drawn = tuple(range(adjacency.shape[0])) if states is None else tuple(map(int, states))
    size = len(drawn)
    if size > 50:
        raise ValueError("response visualization is limited to 50 states")
    components = graph_components(adjacency)
    labels = (game.strategy_labels,) if isinstance(game, SymmetricGame) else game.strategy_labels
    names = [", ".join(labels[k][strategy] for k, strategy in enumerate(profile)) for profile in game.profiles]
    positions = {state: (math.cos(2 * math.pi * i / size), math.sin(2 * math.pi * i / size))
                 for i, state in enumerate(drawn)}
    figure = go.Figure()
    for source, target in zip(*adjacency.nonzero()):
        if source not in positions or target not in positions:
            continue
        x0, y0 = positions[source]
        x1, y1 = positions[target]
        # Offset reciprocal arrows to make both directions visible.
        length = math.hypot(x1 - x0, y1 - y0)
        ox, oy = (0.035 * (y1 - y0) / length, -0.035 * (x1 - x0) / length)
        # Stop arrows a fixed distance from node centers, or sooner for short edges.
        gap = min(0.16 / length, 0.25)
        figure.add_annotation(
            ax=x0 + gap * (x1 - x0) + ox, ay=y0 + gap * (y1 - y0) + oy,
            x=x1 - gap * (x1 - x0) + ox, y=y1 - gap * (y1 - y0) + oy,
            xref="x", yref="y", axref="x", ayref="y", text="",
            showarrow=True, arrowhead=3, arrowwidth=2, arrowcolor="#64748b",
        )
    palette = ("#2563eb", "#16a34a", "#9333ea", "#ea580c")
    sink_id = {state: k for k, sink in enumerate(components.sinks) for state in sink}
    for k, group in enumerate((*components.sinks, tuple(i for i in drawn if i not in sink_id))):
        members = [i for i in group if i in positions]
        if not members:
            continue
        sink = k < len(components.sinks)
        figure.add_scatter(
            x=[positions[i][0] for i in members], y=[positions[i][1] for i in members],
            mode="markers+text", text=[names[i] for i in members],
            textposition=[_label_side(*positions[i]) for i in members],
            customdata=[list(game.profiles.decode(i)) for i in members],
            marker={"size": 30, "color": palette[k % len(palette)] if sink else "#cbd5e1"},
            name=f"Sink component {k + 1}" if sink else "Outside sink components",
            hovertemplate="%{text}<br>profile=%{customdata}<extra>%{fullData.name}</extra>",
        )
    figure.update_layout(
        title=title, template="plotly_white", height=550,
        xaxis={"visible": False, "range": [-1.4, 1.4]},
        yaxis={"visible": False, "range": [-1.4, 1.4], "scaleanchor": "x"},
    )
    return figure
