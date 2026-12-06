# Alpha-Rank paper implementation

Reimplementation of [Alpha-Rank: Multi-Agent Evaluation by Evolution](https://arxiv.org/abs/1903.01373v4)
(Omidshafiei et al., 2019). The implementation is being built incrementally;
the ranking algorithm is not implemented yet.

## Setup

Use Python 3.13 and [uv](https://docs.astral.sh/uv/):

```sh
uv sync --all-groups --locked
uv run pytest
uv run python -c "import alpharank"
```

NumPy and SciPy power the core package. Experiments use marimo notebooks and
Plotly; pytest is in the development dependency group.

## Experiments

```sh
uv run --group experiments marimo edit experiments/00_environment.py
```

Notebooks are stored as Python files in `experiments/`. Reusable algorithm code
belongs in `src/alpharank/`; notebooks should import it rather than duplicate it.
Generated artifacts belong in the ignored `experiments/outputs/` directory.

Use multiline docstrings, with opening and closing triple quotes on separate
lines, even for short descriptions.

## Reproduction plan

See [the reproduction specification](docs/reproduction.md) for scope,
notation, numerical conventions, and the implementation checklist.
