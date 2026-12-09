# Canonical reproduction results

## Scope and provenance

This reproduction targets the score sweeps and ranking tables in Figures 6–8
of [arXiv:1903.01373v4](https://arxiv.org/pdf/1903.01373v4). Payoffs are transcribed
from Figures 3a, 3b, and 7a; section 3.2 specifies population size `m=50`.
Figure axes establish the sweep ranges. Fixtures and their source references
are stored in `experiments/fixtures/canonical.json`.

The paper does not specify the exact sampling grid in these sections. We use
30 geometric intervals per decade, including both endpoints: 181 points for
each RPS case and 91 for Battle of the Sexes. No payoff normalization is applied.
All runs are deterministic. Response graphs show the direction of weak payoff
improvements; they omit the fixation-rate labels in the paper's dynamics panels.

## Running and inspecting

```sh
uv sync --all-groups --locked
uv run --group experiments python -m experiments.reproduce_canonical
uv run pytest
```

Each case writes `sweep.json`, `reference.csv`, `comparison.json`,
`diagnostics.json`, `summary.json`, `manifest.json`, `scores.html`, and
`response_graph.json`/`.html` under `experiments/outputs/canonical/`. The manifest records inputs, fixture checksum,
Python and dependency versions, and numerical settings. The marimo notebooks
provide the same plots and comparisons with a save button.

## Numerical comparison

An independent reference rebuilds fixation rates from the payoff tables in
100-digit Decimal arithmetic, then sums directed spanning-tree weights to obtain
stationary probabilities. It never calls the production fixation, transition,
or stationary routines. It is intentionally restricted to tiny chains (at most
four states), not proposed as a scalable replacement solver. Selected reference
points also agree with a 160-digit computation.

All 453 float64 results agree with that reference to within `2.23e-16` maximum
absolute error. No sampled point fails to produce a distribution.

| Case | Endpoint alpha | Endpoint probabilities in fixture order | Sweep status |
| --- | --- | --- | --- |
| RPS | 100 | approximately `(1/3, 1/3, 1/3)` | `numerical_limit` |
| Biased RPS | 100 | `(0.333333333104, 0.333333333791, 0.333333333104)` | `numerical_limit` |
| Battle of the Sexes | 0.1 | `(0.499986034259, 0.000027725025, 0.000000206457, 0.499986034259)` | `not_stable` |

RPS stays uniform. The biased-RPS curve has an intermediate Paper peak above
0.7 and returns near uniformity. In Battle of the Sexes, the two coordination
profiles have equal mass; `(M,O)` loses mass faster than `(O,M)`. Regression tests
check these features and compare every sampled distribution with the reference.
The biased-RPS Plotly output was also visually compared with Figure 7c.

## Differences that remain visible

- Both RPS sweeps have 34 points with float64 underflow warnings. Their retained
  forward cycle still gives accurate stationary scores here, as independently
  checked. The sweep's conservative policy continues to reject these points for
  automatic selection. The plot marks them with crosses instead of hiding them.
- Battle of the Sexes has no numerical warnings on this grid, but its final
  window still exceeds the default `1e-6` score-change criterion. We do not relax
  that threshold to force a selected alpha.
- Consequently, no run automatically selects an alpha. Ranking comparisons use
  the plotted endpoint and explicitly label it as a comparison point.
- At the displayed precision, all three ranking tables match. The comparison
  uses two-decimal scores and dense ranks for presentation; this is separate
  from the API's unrounded scores and competition ranks. In particular, tiny
  finite-alpha differences in biased RPS and small nonzero off-diagonal masses
  in Battle of the Sexes remain visible in `comparison.json`.

This establishes agreement of the computed score curves and displayed tables,
not proof that the finite-alpha distributions equal their infinite-alpha limits.
