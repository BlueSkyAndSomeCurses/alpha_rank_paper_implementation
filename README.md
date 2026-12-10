# Alpha-Rank paper implementation

Reimplementation of [Alpha-Rank: Multi-Agent Evaluation by Evolution](https://arxiv.org/abs/1903.01373v4)
(Omidshafiei et al., 2019). It ranks strategies in symmetric and multi-population
games, and reproduces the paper's canonical examples and five of its six empirical
metagames.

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

## Stationary distributions and rankings

```python
import numpy as np
from alpharank import SymmetricGame, rank_game, stationary_distribution

stationary = stationary_distribution([[0.8, 0.2], [0.3, 0.7]])
np.testing.assert_allclose(stationary.probabilities, [0.6, 0.4])

game = SymmetricGame([[0, 0], [1, 0]], ("A", "B"))
result = rank_game(game, alpha=np.log(2), m=2)
for entry in result.rankings:
    print(entry.rank, entry.labels, entry.score)
# 1 ('B',) approximately 2/3
# 2 ('A',) approximately 1/3
```

`rank_game` evaluates one specified alpha; use `sweep_alpha` to compare a grid.
`result.stationary.probabilities` stays in original state order, while
`result.rankings` is sorted by descending score. Each entry includes the profile
indices, labels, score, and competition rank (for example, `1, 1, 3`). Scores
within `tie_atol` of a tie group's highest score share a rank; the default is
`1e-10`. Scores are not rounded, and approximate ties do not chain together.

For multi-population games, the ranking remains over joint profiles.
`result.marginals[k]` sums out other players and follows
`result.marginal_labels[k]`; these are summaries, not independently computed
rankings. Returned probability arrays are read-only.

The dense solver validates stochasticity and uniqueness before solving the
normalized balance equations. Diagnostics report the stationary residual,
normalization error, minimum probability, clipped negative roundoff mass,
condition number, and number of strongly connected components. Multiple closed
classes raise an error. A reducible chain with one closed class is supported
with a warning. An ill-conditioned system also emits a warning: a small residual
does not guarantee accurate scores in that case. Periodic chains are supported.

## Alpha sweeps

```python
from alpharank import SymmetricGame, geometric_alphas, sweep_alpha

game = SymmetricGame([[0, 0], [1, 0]], ("A", "B"))
sweep = sweep_alpha(game, geometric_alphas(0.001, 10, num=40), m=10)
print(sweep.status, sweep.selected_alpha)
sweep.write_json("experiments/outputs/alpha_sweep/sweep.json")
```

Every alpha is evaluated, including points after an apparent plateau or numerical
failure. Each record contains scores, ranks, marginals, solver diagnostics,
warnings, errors, maximum score change, and whether profile ranks changed.
Invalid inputs fail immediately; numerical failures are recorded per alpha.

By default, a stable window requires four consecutive warning-free points with
unchanged ranks and a maximum per-state score range of `1e-6` across the entire
window. `stable_windows` contains inclusive point-index pairs and may overlap.
Only a stable **final** window selects an alpha; early weak-selection plateaus
cannot stop the sweep. The result status is `stable`, `not_stable`, or
`numerical_limit` when the final window contains warnings or failures.
Selection is a finite-grid heuristic, not proof of the infinite-alpha limit.
If no alpha is selected, inspect the full trace and adjust the grid or numerical
settings; the code does not silently substitute an earlier candidate.

Explore the synthetic example with marimo and Plotly:

```sh
uv run --group experiments marimo edit experiments/alpha_sweep.py
```

The notebook plots scores against logarithmic alpha, marks numerical issues,
shows diagnostics and the selection decision, and offers a save button for the
full JSON sweep, game fixture with dependency versions, and standalone Plotly
HTML. Artifacts go into `experiments/outputs/alpha_sweep/`. The example is a
synthetic validation case, not a paper figure reproduction.

## Canonical paper reproductions

Run all three canonical examples and validate their outputs from the repository root:

```sh
uv run --group experiments python -m experiments.reproduce_canonical
```

Artifacts are written under `experiments/outputs/canonical/`: complete sweeps,
independent high-precision reference scores, ranking comparisons, diagnostics,
input manifests, and standalone Plotly HTML. The command exits with an error if
the paper-table comparison or float64/reference agreement fails.

Open the individual marimo notebooks:

```sh
uv run --group experiments marimo edit experiments/01_rock_paper_scissors.py
uv run --group experiments marimo edit experiments/02_biased_rps.py
uv run --group experiments marimo edit experiments/03_battle_of_the_sexes.py
```

See [the canonical reproduction report](docs/canonical-results.md) for verified
parameters, numerical results, and the distinction between rounded paper tables
and finite-alpha rankings. Each case also saves its response graph.

## Response graphs and sparse computation

```python
from alpharank import SymmetricGame, graph_components, rank_game, response_graph

rps = SymmetricGame([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
graph = response_graph(rps)
assert graph_components(graph).sinks == ((0, 1, 2),)
result = rank_game(rps, alpha=0.1, m=50, sparse=True)
```

`response_graph` returns a CSR matrix with an edge for each unilateral deviation
that does not lower the deviating player's payoff. Exact ties give edges in both
directions. `graph_components` lists strongly connected components and the sinks
among them. These edges compare payoffs; they are not transition probabilities.

Pass `sparse=True` to `transition_matrix`, `rank_game`, or `sweep_alpha` to use CSR
storage and sparse LU. The matrix stays small, but LU factors fill in: in the
benchmark, 1024 states need 139 KB for the matrix and 743,169 factor nonzeros.

```sh
uv run --group experiments python -m experiments.benchmark_scaling
uv run --group experiments marimo edit experiments/04_sparse_scaling.py
```

## Empirical paper reproductions

```sh
uv run --group experiments python -m experiments.reproduce_empirical
```

This reproduces AlphaGo, MuJoCo soccer, 3- and 4-player Kuhn poker, and Leduc poker.
All displayed scores and ranks match the paper, and sweep curves agree within
`1e-7`. AlphaZero chess is missing because its payoff table is not public.

Kuhn and Leduc poker are implemented from scratch in `experiments/poker.py`, and the Kuhn
agents and payoffs come from that code. `experiments/psro.py` also trains new Leduc agents,
which rank differently from the published ones. AlphaGo and soccer use published tables.

Open the notebooks with `marimo edit`: `05_alphago.py`, `06_mujoco_soccer.py`,
`07_kuhn_poker.py`, and `08_leduc_poker.py`. See
[the empirical reproduction report](docs/empirical-results.md) for data sources,
inferred conventions, and evidence that the Kuhn rankings depend strongly on
payoff sampling noise.

## Minecraft extension

Beyond the paper, Alpha-Rank ranks scripted bots that played on a real Minecraft server:
1,440 PvP duels and 1,120 cooperative hunts. The matches are recorded, so the analysis
does not need Minecraft:

```sh
uv run --group experiments python -m experiments.evaluate_minecraft
uv run --group experiments marimo edit experiments/09_minecraft.py
```

A shield-based fighter wins the PvP ranking, and hunting together wins the cooperative
one. See [the Minecraft results](docs/minecraft-results.md) for rules, uncertainty, and
limitations, and [the Minecraft guide](minecraft/README.md) to play new matches.

## Heroes of Might and Magic III extension

`experiments/heroes3.py` is our own simulator of Heroes III battles, built from the
game's published rules and creature statistics, without heroes, spells, war machines or
obstacles. Alpha-Rank ranks the nine town armies, the eight battle tactics, and all 72
town and tactic pairs over 307,260 seeded battles:

```sh
uv run --group experiments python -m experiments.heroes3_study      # replay the battles
uv run --group experiments python -m experiments.evaluate_heroes3
uv run --group experiments marimo edit experiments/10_heroes3.py
uv run --group experiments python -m experiments.heroes3_replay  # replay videos, needs ffmpeg
```

Castle has the strongest army when both sides play greedily, but Tower wins when both
sides play defensively, and one tactic produces a three-town cycle. Holding a line around
the shooters is the strongest tactic. See [the Heroes III results](docs/heroes3-results.md)
for the rules, simplifications and uncertainty.
