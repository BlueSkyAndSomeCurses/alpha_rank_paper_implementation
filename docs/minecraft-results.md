# Alpha-Rank on Minecraft

This is an extension, not part of the paper. Scripted bots played two games on a real
Minecraft 1.21.4 server, and Alpha-Rank ranked their tactics.

- **PvP:** blocking with a shield between hits (`guard`) ranks first in every bootstrap resample.
- **Hunt:** attacking a golem together and retreating when hurt (`careful` + `careful`)
  ranks first, in 86% of resamples.

Within each game, every bot carries the same gear and differs only in tactics. A shared
bot body limits reach, attack timing, and movement.

## Method

Every pair of strategies, including a strategy with itself, played 40 matches, balanced
over connection order and starting side. Payoffs are averages over those matches.
Rankings use alpha=100 and m=50.

PvP uses one population. The hunt uses two, because single-population Alpha-Rank only
compares a mutant and a resident when they meet each other. It would ignore how well two
cooperators do together. Hunt scores below add up mirrored profiles.

Match results are random, so we resample the matches within each pair 300 times and
rank again. "Ranked first" is the share of resamples a strategy or pair wins. Scores
come from the 50-digit solver used for the
[empirical reproductions](empirical-results.md).

## PvP duels

Kit: iron armor, sword, axe, shield, and a bow with 16 arrows. A win scores 1; a draw or
a 60-second timeout scores 0.5. There were 1,440 duels.

| Strategy | Tactic | Mean score | Alpha-Rank |
| --- | --- | --- | --- |
| `guard` | Shield up except when landing a fully charged hit | 0.85 | 1.00 |
| `adaptive` | Axe against shields, shield against bows, otherwise critical hits | 0.62 | 0.00 |
| `critter` | Jump for critical hits | 0.61 | 0.00 |
| `rusher` | Sprint in and swing at full charge | 0.60 | 0.00 |
| `axer` | Like `rusher`, with the axe | 0.58 | 0.00 |
| `archer` | Keep away and shoot | 0.38 | 0.00 |
| `spammer` | Swing as fast as possible | 0.24 | 0.00 |
| `random` | Wander and swing at random | 0.14 | 0.00 |

`guard` has a 95% interval of 0.97 to 1.00 and is the only sink of the response graph. It
won every duel against five of the seven others. It scored 0.75 against `axer`, whose axe
disables shields, and 0.53 against `archer`, where 38 of 40 duels timed out. `adaptive`
also switches to the axe against shields, but lost every duel to `guard`.

Average score of the row strategy against the column strategy, over 40 duels per pair.
A strategy scores 0.50 against itself by definition. Mirrored cells add up to 1 before rounding:

| | `guard` | `adaptive` | `critter` | `rusher` | `axer` | `archer` | `spammer` | `random` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `guard` | 0.50 | 1.00 | 1.00 | 1.00 | 0.75 | 0.53 | 1.00 | 1.00 |
| `adaptive` | 0.00 | 0.50 | 0.60 | 0.48 | 0.90 | 0.50 | 1.00 | 1.00 |
| `critter` | 0.00 | 0.40 | 0.50 | 0.55 | 0.90 | 0.49 | 1.00 | 1.00 |
| `rusher` | 0.00 | 0.53 | 0.45 | 0.50 | 0.30 | 1.00 | 1.00 | 1.00 |
| `axer` | 0.25 | 0.10 | 0.10 | 0.70 | 0.50 | 0.95 | 1.00 | 1.00 |
| `archer` | 0.48 | 0.50 | 0.51 | 0.00 | 0.05 | 0.50 | 0.00 | 1.00 |
| `spammer` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.50 | 0.40 |
| `random` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.60 | 0.50 |

**Second place is unclear.** Without `guard`, the other seven strategies form one cycle.
For example, `axer` beats `rusher`, `rusher` beats `archer`, and `critter` beats `axer`.
`adaptive` then leads with 0.36, but its interval is 0.01 to 0.97, and it ranks first in
75% of resamples.

Neither connection order (0.514 ± 0.012) nor starting side (0.496 ± 0.012) gave a clear
advantage.

## Cooperative hunt

Two players have 45 seconds in an arena with six pigs and an iron golem with 100 health.
Gear is the same as in PvP, but without the axe and with 8 arrows. Players cannot hurt
each other. Rewards per player:

- 1 for each pig they kill;
- 6 if the golem dies and they dealt at least 10 damage to it;
- minus 3 if they die.

There were 1,120 hunts.

| Strategy | Tactic | Reward with itself | Golem killed, with itself |
| --- | --- | --- | --- |
| `careful` | Attack the golem; flee and forage when badly hurt | 8.36 | 98% |
| `tank` | Attack the golem from behind a shield | 5.70 | 85% |
| `forager` | Hunt pigs only | 3.00 | 0% |
| `opportunist` | Hunt pigs; join only to finish a weakened golem | 3.00 | 0% |
| `sniper` | Shoot the golem, then hunt pigs | 2.84 | 13% |
| `follower` | Hunt pigs until the partner attacks the golem, then help | 2.80 | 0% |
| `brawler` | Attack the golem until one of them dies | -3.00 | 0% |

Average reward of the row strategy when partnered with the column strategy, over 40 hunts
per pair. The partner's reward is in the mirrored cell:

| | `careful` | `opportunist` | `forager` | `tank` | `follower` | `sniper` | `brawler` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `careful` | 8.36 | 0.85 | 0.78 | 7.90 | 8.30 | 2.63 | 6.35 |
| `opportunist` | 4.78 | 3.00 | 3.13 | 6.43 | 2.88 | 5.88 | 5.73 |
| `forager` | 4.83 | 2.88 | 3.00 | 5.85 | 2.83 | 5.75 | 5.75 |
| `tank` | 3.88 | 0.58 | -1.43 | 5.70 | 2.45 | 3.03 | 5.63 |
| `follower` | 7.95 | 2.98 | 3.03 | 4.38 | 2.80 | -1.85 | -1.43 |
| `sniper` | 2.70 | 0.40 | -1.55 | 6.05 | 2.88 | 2.84 | 4.13 |
| `brawler` | 2.13 | -3.00 | -3.00 | 0.45 | -3.00 | -2.85 | -3.00 |

**Cooperation wins, but needs a cooperative partner.** `careful` + `careful` gets all the
mass at alpha=100. With a `forager`, `careful` earns only 0.78, less than the 3.00 from
foraging too.

**The runner-up is close.** `careful` + `follower` ranks first in the other 14% of
resamples. Next to a `careful` partner, `follower` earns 7.95 and `careful` 8.36. Two
followers never kill the golem, because each waits for the other.

**`follower` can lead players out of foraging.** Without it, the game is a stag hunt:
hunting together and foraging are both stable in all 1,000 resamples. With it, foraging
is stable in only 49%. A `follower` does about as well as a `forager` among foragers, and
its partner then gains by switching to `careful`. The full data does show
`opportunist` + `opportunist` as a second sink, but that depends on payoff differences
of about 0.1 and is not a reliable result.

**Rewards matter.** We chose the weights before the tournaments. `careful` + `careful`
stays first when the golem is worth 4 to 10 and death costs 0 to 6. When the golem is
worth 1 or 2, pairs of `opportunist` and `follower` that mostly hunt pigs win instead.

### Replication

We played the hunt twice. In the first run the match clock paused for about 1.5 seconds
when one particular bot died, so some matches ran long. We fixed the clock and replayed
every match. The results above use the replay; the first run is kept in
`minecraft/results/hunt_first_run.jsonl`.

| | First run | Replay | Both |
| --- | --- | --- | --- |
| `careful` + `careful` ranked first | 66% | 86% | 81% |
| `careful` + `follower` ranked first | 34% | 14% | 19% |
| Golem killed by `careful` + `careful` | 35 of 40 | 39 of 40 | 74 of 80 |
| Golem killed by `tank` with a `forager` | 14 of 40 | 7 of 40 | 21 of 80 |

Of the 51 average payoffs that vary between matches, 2 differ by more than two standard
errors, about what chance would give.

## Limitations

- These rankings compare our scripts with this gear. They do not show which tactics are
  best in Minecraft: a better-written archer or axe user could change them.
- We lowered the golem's attack from 15 to 12 so that pairs could win. We aimed for lone
  hunters to win at most about 20% of the time, and pilot matches met that. Over both
  runs, `tank` effectively won alone in 26%.
- Natural health regeneration is off. Mineflayer does not slow players who block or draw
  a bow, so bots sneak instead, which is faster than vanilla (1.30 and 0.86 blocks per second).
- The server is not deterministic. Replaying gives similar statistics, not identical matches.
- Intervals cover match randomness only, not the choice of strategies, gear, or rules.

## Rerunning

The recorded matches are in the repository, so the analysis does not need Minecraft:

```sh
uv run --group experiments python -m experiments.evaluate_minecraft
uv run --group experiments marimo edit experiments/09_minecraft.py
```

Tables and figures go to `experiments/outputs/minecraft/`. The notebook has sliders for
the hunt rewards. To play new matches, see [the Minecraft guide](../minecraft/README.md).
