"""
Small-game Plotly response graphs with sink components highlighted.
"""

import math

import plotly.graph_objects as go

from alpharank import SymmetricGame, graph_components, response_graph


def response_figure(game, *, title="Weak-response graph"):
    """
    Draw directed weak-improvement edges on a circle, coloring each sink SCC.

    These edges are payoff comparisons, not finite-alpha transition weights.
    Use the component API directly for larger graphs; drawing is capped at 50 nodes.
    """
    adjacency = response_graph(game)
    size = adjacency.shape[0]
    if size > 50:
        raise ValueError("response visualization is limited to 50 states")
    components = graph_components(adjacency)
    labels = (game.strategy_labels,) if isinstance(game, SymmetricGame) else game.strategy_labels
    names = [", ".join(labels[k][strategy] for k, strategy in enumerate(profile)) for profile in game.profiles]
    positions = [(math.cos(2 * math.pi * i / size), math.sin(2 * math.pi * i / size)) for i in range(size)]
    figure = go.Figure()
    for source, target in zip(*adjacency.nonzero()):
        x0, y0 = positions[source]
        x1, y1 = positions[target]
        # Offset reciprocal arrows to make both directions visible.
        length = math.hypot(x1 - x0, y1 - y0)
        ox, oy = (0.035 * (y1 - y0) / length, -0.035 * (x1 - x0) / length)
        figure.add_annotation(
            ax=x0 + 0.12 * (x1 - x0) + ox, ay=y0 + 0.12 * (y1 - y0) + oy,
            x=x1 - 0.12 * (x1 - x0) + ox, y=y1 - 0.12 * (y1 - y0) + oy,
            xref="x", yref="y", axref="x", ayref="y", text="",
            showarrow=True, arrowhead=3, arrowwidth=2, arrowcolor="#64748b",
        )
    palette = ("#2563eb", "#16a34a", "#9333ea", "#ea580c")
    sink_id = {state: k for k, sink in enumerate(components.sinks) for state in sink}
    for k, states in enumerate((*components.sinks, tuple(i for i in range(size) if i not in sink_id))):
        if not states:
            continue
        sink = k < len(components.sinks)
        figure.add_scatter(
            x=[positions[i][0] for i in states], y=[positions[i][1] for i in states],
            mode="markers+text", text=[names[i] for i in states], textposition="top center",
            customdata=[list(game.profiles.decode(i)) for i in states],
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
