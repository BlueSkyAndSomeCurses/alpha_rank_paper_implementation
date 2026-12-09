# Reproduction specification

## Reference and scope

Target: *Alpha-Rank: Multi-Agent Evaluation by Evolution*, arXiv:1903.01373v4,
4 October 2019. [Versioned paper](https://arxiv.org/pdf/1903.01373v4).

First milestone: a verified finite-selection-intensity implementation and
reproduction of the three canonical examples in section 3.2. Second milestone:
the empirical metagames in section 3.4 whose original payoffs can be obtained.

## Notation and conventions

- `K`: number of populations (player roles in multi-population mode).
- `n_k`: number of available strategies for population `k`.
- `m`: evolutionary population size, distinct from the number of strategies.
- `alpha`: nonnegative selection intensity.
- `M[k]`: payoff tensor for player `k`, with shape `(n_1, ..., n_K)`.
- `s`: joint pure-strategy profile; array indices will be zero-based.
- `C[i, j]`: probability of transition from state `i` to state `j`.
- `pi`: stationary probability vector satisfying `C.T @ pi = pi`.

Expose explicit symmetric single-population and multi-population modes.
Joint-profile scores are the primary multi-population result; per-player
marginals, if provided, must be labeled as summaries.

## Numerical and experiment policy

These are proposed project tolerances, not values claimed from the paper:

- Use float64 for baseline numerical calculations.
- Target absolute error `1e-12` for probability normalization and row sums.
- Target stationary residual `||C.T @ pi - pi||_1 <= 1e-10`.
- Compare independent solver results with `atol=1e-10`, `rtol=1e-8` on
  well-conditioned fixtures; document any justified changes to these targets.
- Handle neutral selection explicitly and use stable exponential calculations.
- Report underflow, loss of numerical connectivity, or solver failure rather
  than silently accepting a ranking. A small residual alone is insufficient
  evidence of an accurate distribution in an ill-conditioned chain.
- Do not silently normalize payoff tables: payoff scale affects alpha.

Before implementing each paper experiment, transcribe and verify its payoff
table, strategy order, population size `m`, alpha grid, and figure reference.
Canonical values are verified in `experiments/fixtures/canonical.json` and
empirical values in `experiments/fixtures/empirical.json`. AlphaZero chess has no
public payoff table.
Record random seeds where sampling is used, solver settings, dependency versions,
data provenance, and output paths with each experiment. Synthetic validation
cases must be labeled separately from paper reproductions.

## Implementation checklist

Completed: steps 1–9, except AlphaZero chess in step 9. Step 2 provides `SymmetricGame`,
`MultiPopulationGame`, and `ProfileSpace`, with validation and indexing tests.
Step 3 adds scalar `fixation_probability(payoff_advantage, *, alpha, m)` using
stable exponential differences and explicit underflow warnings. Validation
includes a 100-digit Decimal evaluation of the geometric sum in Eq. (8),
neutral selection, monotonicity, and extreme floating-point inputs.
Step 4 adds dense `transition_matrix(game, *, alpha, m)` for both game modes.
Validation includes hand-calculated matrices, unequal strategy counts,
unilateral-transition topology, row sums, single-state games, and underflow.
Step 5 adds `stationary_distribution` and `rank_game`, with labeled joint-profile
scores, competition ranks, and per-player marginals. The dense solver checks
closed-class uniqueness and reports conditioning and residual diagnostics.
Tests cover analytic distributions, periodic and reducible chains, ill-conditioned
systems, independent eigensolver agreement, ties, and marginalization.
Step 6 adds geometric alpha grids, complete sweep records and JSON export,
score/rank stability checks, and a synthetic marimo/Plotly notebook. Selection
requires a warning-free stable final window and is explicitly a finite-grid
heuristic. Tests cover early plateaus, cumulative drift, rank changes, numerical
limits, failures, and serialization.
Step 7 adds verified canonical fixtures, three marimo/Plotly notebooks, a batch
artifact runner, and a Decimal spanning-tree reference independent of production
solvers. See [canonical results](canonical-results.md) for comparisons and limits.
Step 8 adds weak-response graphs, sink components, CSR transition matrices, and a
sparse LU solver. Tests cover dense/sparse agreement, tied payoffs, reducible
chains, and a guard against densification. The scaling benchmark compares both
backends up to 256 states, where scores agree within `1e-15`, and runs the sparse
backend at 1024 states.
Step 9 adds a data availability audit, five empirical metagames, curves recovered
from the paper's vector figures, a Decimal GTH reference, and four notebooks.
See [empirical results](empirical-results.md). Beyond the paper, it measures how
Kuhn poker rankings change with payoff sampling noise. Kuhn and Leduc poker, fictitious
play, and PSRO are implemented in this repository; OpenSpiel only provides test references.
The next step is the final report and a fresh-environment reproduction.

| Step | Deliverable | Reference / validation |
| --- | --- | --- |
| 1 | Package, dependencies, notebook setup, specification | Import and pytest smoke checks |
| 2 | Game validation and profile indexing | Section 2.1.1; round-trip and shape tests |
| 3 | Stable fixation probabilities | Section 2.1.4, Eq. (9); direct small-case reference |
| 4 | Dense transition matrices for both modes | Eq. (10), Appendix 5.3; hand-computed fixtures |
| 5 | Stationary solver and rankings | Section 3.1.1; residual and independent solver checks |
| 6 | Alpha sweeps and diagnostics | Sections 2.5 and 3.1.1; score and ordering stability |
| 7 | Canonical example notebooks | Section 3.2, Figures 6–8; numerical and plot comparisons |
| 8 | Response graphs and sparse computation | Dense/sparse agreement and scaling benchmarks |
| 9 | Empirical experiment notebooks | Section 3.4; original data availability audit first |
| 10 | Reproduction report and runnable artifacts | Fresh-environment reproduction |

## Notebook targets

| Notebook | Purpose | Parameters |
| --- | --- | --- |
| `00_environment.py` | Validate marimo, Plotly, and package setup | No scientific experiment |
| `alpha_sweep.py` | Synthetic dominance game and numerical-limit exploration | m=10; 40 alpha points from 0.001 to chosen endpoint |
| `01_rock_paper_scissors.py` | Standard RPS reproduction | m=50; alpha 1e-4 to 100; 181 points |
| `02_biased_rps.py` | Biased RPS reproduction | m=50; alpha 1e-4 to 100; 181 points |
| `03_battle_of_the_sexes.py` | Asymmetric two-population reproduction | m=50; alpha 1e-4 to 0.1; 91 points |
| `04_sparse_scaling.py` | Dense/sparse time and memory measurements | m=10; alpha 0.1; seeded random binary games |
| `05_alphago.py` | AlphaGo reproduction | m=50; alpha 1e-4 to 100; 20 points |
| `06_mujoco_soccer.py` | MuJoCo soccer reproduction and cycles | m=50; alpha 1e-4 to 500; 20 points |
| `07_kuhn_poker.py` | 3- and 4-player Kuhn reproduction and sampling study | m=50; alpha 1e-4 to 300; 20 points |
| `08_leduc_poker.py` | Leduc poker reproduction and our own PSRO agents | m=50; alpha 1e-4 to 100; 20 points |
| `09_minecraft.py` | [Minecraft extension](minecraft-results.md), not a paper result | m=50; alpha 0.01 to 100; 25 points |
| `10_heroes3.py` | [Heroes III extension](heroes3-results.md), not a paper result | m=50; alpha 0.01 to 100; 25 points |

All notebooks listed above are implemented. Canonical sampling density is our
choice; population size, payoffs, and plotted alpha ranges are verified against
the paper. Empirical notebooks use the paper's own 20-point grids. Use Plotly for experiment
plots; keep all reusable numerical code in the package and assertions in tests.
