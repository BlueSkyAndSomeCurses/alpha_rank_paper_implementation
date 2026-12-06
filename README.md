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

## Game inputs

```python
import numpy as np
from alpharank import MultiPopulationGame, SymmetricGame

rps = SymmetricGame(
    [[0, -1, 1], [1, 0, -1], [-1, 1, 0]],
    strategy_labels=("rock", "paper", "scissors"),
)
assert rps.profiles.size == 3

# Both player tensors use (row strategy, column strategy) axis order.
game = MultiPopulationGame(
    payoffs=(np.zeros((2, 3)), np.zeros((2, 3))),
    strategy_labels=(("A", "B"), ("X", "Y", "Z")),
)
assert game.profiles.encode((1, 2)) == 5
assert game.profiles.decode(5) == (1, 2)
```

Payoffs are copied to read-only float64 arrays and must be finite real numbers.
Labels default to zero-based numeric strings and must be unique within each
population. Profiles use lexicographic order, with the last player axis varying
fastest. A symmetric game's matrix need not equal its transpose: entry `(i, j)`
is the payoff to strategy `i` against `j`.

## Fixation probabilities

```python
from alpharank import fixation_probability

# Payoff advantage means mutant fitness minus resident fitness.
neutral = fixation_probability(0.0, alpha=1.0, m=50)
favored = fixation_probability(0.2, alpha=1.0, m=50)
assert neutral == 1 / 50
assert favored > neutral
```

This scalar function implements Eq. (9). Selection intensity `alpha` must be
finite and nonnegative; population size `m` must be an integer between 2 and
`sys.maxsize`. Zero intensity or zero advantage gives `1/m`. The example's
parameters are illustrative, not verified paper experiment settings.

Stable exponential calculations handle small and large payoff advantages.
Probabilities too small to represent return zero with a `RuntimeWarning`;
callers must account for this before relying on positive transition probabilities.

## Transition matrices

```python
import numpy as np
from alpharank import SymmetricGame, transition_matrix

game = SymmetricGame([[0, 0], [1, 0]])
C = transition_matrix(game, alpha=np.log(2), m=2)
np.testing.assert_allclose(C, [[1 / 3, 2 / 3], [1 / 3, 2 / 3]])
```

Rows are source states and columns are destination states, ordered by
`game.profiles`. The same function accepts `MultiPopulationGame`; transitions
then change exactly one player's strategy, using that player's payoff change.
Each possible unilateral mutation receives equal weight, including when players
have different numbers of strategies. Diagonal entries contain the remaining
probability, and a single-state game returns `[[1.0]]`.

Matrices are dense float64 arrays and require quadratic storage in the number
of states. Underflow warnings propagate, including underflow caused by mutation
weighting. Payoff differences outside the finite float64 range raise an error.
Stationary distributions and rankings will be implemented in step 5.
