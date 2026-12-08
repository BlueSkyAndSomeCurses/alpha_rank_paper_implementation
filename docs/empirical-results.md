# Empirical reproduction results

This covers section 3.4 of [arXiv:1903.01373v4](https://arxiv.org/pdf/1903.01373v4).
Five of the six metagames are reproduced. Every score and rank shown in the
paper's tables matches, and so do the plotted sweep curves. AlphaZero chess is
not reproduced because its payoff table is not public.

## Data availability

| Domain | Figures | Payoff source | Status |
| --- | --- | --- | --- |
| AlphaGo, 7 agents | 9 | [Silver et al. 2016](https://doi.org/10.1038/nature16961), Extended Data Table 9 | Published table |
| AlphaZero chess, 56 agents | 10, 11 | None found | Not reproducible |
| MuJoCo soccer, 10 agents | 12, 13 | [OpenSpiel `soccer.txt`](https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/data/paper_data/response_graph_ucb/soccer.txt), Apache-2.0 | Published table |
| Kuhn poker, 3 players, 64 profiles | 14 | Regenerated with OpenSpiel, seed 5 | Exact sample recovered |
| Kuhn poker, 4 players, 256 profiles | 15 | Regenerated with OpenSpiel, seed 2 | Exact sample recovered |
| Leduc poker, 3×3 profiles | 16 | [Tuyls et al. 2018](https://arxiv.org/abs/1803.06376), PSRO metagame table | Published table |

For AlphaZero, the paper's arXiv source, the OpenSpiel repository, and a web search
contained no 56×56 win-rate matrix. The plotted scores alone do not supply it.
We do not substitute synthetic data, so Figures 10 and 11 (including the
comparison with maximum-entropy Nash) remain open.

## How results are compared

The arXiv source contains the figures as vector PDFs, which store each sweep curve
as a 20-point polyline. `experiments/extract_paper_curves.py` converts those
coordinates to scores. This recovers the paper's alpha grid and the score of
every state, accurate to about `1e-7`. We evaluate the same 20 alphas and compare:

- each curve named in the legend with the matching strategy;
- the sorted scores of all states, which also covers unnamed curves;
- the scores and ranks in the paper's table, at two decimals.

At the largest alpha we also compare with an independent 50-digit Decimal
calculation that uses subtraction-free (GTH) elimination. It shares no fixation,
transition, or solver code with the package.

| Case | Largest alpha | Max curve difference | Endpoint reference error | Points with warnings |
| --- | --- | --- | --- | --- |
| AlphaGo | 100 | `5.7e-8` | below `1e-16` | 3 of 20 |
| MuJoCo soccer | 500 | `3.3e-8` | `1.7e-16` | 5 of 20 |
| Kuhn poker, 3 players | 300 | `9.4e-8` | `1.7e-16` | 5 of 20 |
| Kuhn poker, 4 players | 300 | `1.5e-8` | `9.4e-16` | 5 of 20 |
| Leduc poker | 100 | `6.1e-8` | below `1e-16` | 5 of 20 |

## Conventions the paper leaves open

- **Population size.** Section 3.4 does not restate `m`. The curves match `m=50`,
  the value given for the canonical examples.
- **Payoff scaling.** AlphaGo uses raw win rates. Soccer uses `2 * win_rate - 1`;
  with raw win rates, scores differ from the plotted curves by up to 0.07.
  Scaling payoffs is equivalent to scaling alpha.
- **Soccer labels.** `soccer.txt` has no agent names. Eight names follow from
  matching curves. H and I follow from the arrow between them in Figure 12a.

## Findings by domain

**AlphaGo.** `AG(rvp)` holds all the mass and is the only sink of the response graph.

**MuJoCo soccer.** The response graph has one sink component containing C, A, B, G,
J, and F, the six agents the paper reports as surviving. All four cycles in
Figure 13 are present.

**Leduc poker.** Profile `(0,0)` holds all the mass and is the only sink.

**Kuhn poker.** The paper says its payoffs are estimated. OpenSpiel's
`get_kuhn_poker_data` uses 100 episodes per entry with fixed seeds and notes that
results depend on the seed. Those settings reproduce Figures 14 and 15.

## Kuhn rankings are dominated by sampling noise

This check goes beyond the paper. We kept the same fictitious-play oracles and
changed only how their payoffs are measured, at `alpha=300` and `m=50`.

- **Exact expected payoffs.** Rational arithmetic over the full game tree gives
  two tied profiles with score 0.5 each: `(2,3,3)` and `(3,3,3)` for three players,
  `(2,3,3,3)` and `(3,3,3,3)` for four. All other scores are negligible.
- **Three players.** The paper also ranks `(2,3,3)` and `(3,3,3)` first and second,
  but with scores 0.22 and 0.14.
- **Four players.** The paper ranks `(3,3,3,3)` fifth, and `(2,3,3,3)` is not among
  its twelve listed profiles.
- **Other seeds.** Twenty seeds for the three-player game give nine different
  top-ranked profiles, with top scores from 0.12 to 1.0.

The sampling error has a root-mean-square size of about 0.2 chips. At large alpha,
the direction of a payoff difference matters far more than its size, so small
errors can reverse edges of the response graph. The published Kuhn scores are
therefore reproducible for the published sample, but they should not be read as
properties of the underlying strategies.

## Numerical limits

Every sweep ends with status `numerical_limit`. Some transition probabilities
underflow or the linear system becomes ill-conditioned at large alpha, so no alpha
is selected automatically. The comparisons use the paper's endpoints, where the
Decimal reference confirms the float64 scores.

That agreement is not guaranteed for other inputs. At `alpha=300`, both the dense
and sparse solvers reject the seed-10 Kuhn sample with an `ArithmeticError`.
The seed study uses the Decimal calculation for this reason.

## Running

```sh
uv run --group experiments python -m experiments.reproduce_empirical
```

Artifacts go to `experiments/outputs/empirical/`. The command fails if a table,
curve, or reference comparison fails. Notebooks `05_alphago.py` through
`08_leduc_poker.py` show the same results interactively.

Fixtures are committed, so neither tool below is needed for normal use:

```sh
# Kuhn metagames; needs OpenSpiel
uv run --with open-spiel==2.0.2 python -m experiments.generate_kuhn
# Paper curves; needs the unpacked arXiv source
uv run --with pymupdf==2.2 python -m experiments.extract_paper_curves PATH/TO/figs
```
