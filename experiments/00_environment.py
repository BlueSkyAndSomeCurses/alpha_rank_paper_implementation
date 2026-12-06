"""
Check the experiment environment with a simple Plotly figure.
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import plotly.graph_objects as go
    import alpharank
    return go, mo


@app.cell
def _(mo):
    mo.md("""
    # Alpha-Rank experiment environment

    This notebook checks package imports and Plotly rendering.
    The values below are illustrative, not Alpha-Rank results.
    """)
    return


@app.cell
def _(go):
    go.Figure(
        data=[go.Bar(x=["A", "B", "C"], y=[1 / 3, 1 / 3, 1 / 3])],
        layout=go.Layout(
            title="Illustrative uniform distribution",
            xaxis_title="Strategy",
            yaxis_title="Probability",
            yaxis_range=[0, 1],
        ),
    )
    return


if __name__ == "__main__":
    app.run()
