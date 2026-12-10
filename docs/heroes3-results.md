# Alpha-Rank on Heroes of Might and Magic III

This is an extension, not part of the paper. We wrote our own simulator of Heroes III
battles and used Alpha-Rank to answer three questions:

- **Which town has the strongest army?** Castle, when both sides play the same greedy
  tactic. It ranks first at 1, 2 and 4 weeks of growth, at equal gold, and with four of
  the seven sensible tactics. With defensive tactics, Tower wins instead.
- **Which way of playing is strongest?** Holding a defensive line around your shooters
  (`guard`) ranks first in 89% of bootstrap resamples. Waiting at the edge of the enemy's
  reach (`bait`) ranks first in most of the rest.
- **Which town and tactic, chosen together?** No single answer: Tower with `bait`,
  Castle with `trader` and Castle with `bait` beat each other in a cycle. Tower/`bait`
  ranks first in 59% of resamples and Castle/`trader` in 41%.

The simulator follows the published rules but leaves out heroes, spells, war machines and
obstacles. Results describe this simplified game, not tournament play.

## The simulator

`experiments/heroes3.py` plays a battle between two armies of up to seven stacks on the
standard 15 × 11 hex field. Statistics for the 63 upgraded town creatures are from the
[Heroes III wiki](https://heroes.thelazy.net/index.php/List_of_creatures), using the
Shadow of Death values (not the Horn of the Abyss mod). They are saved in
`experiments/fixtures/heroes3_creatures.json`.

Implemented rules:

- **Turn order:** each round, stacks act from fastest to slowest. Stacks that wait act
  afterwards, slowest first. On a speed tie, the side that did not act last goes first;
  on the first turn, that is the attacker. A defending stack gains 20% defense until its
  next turn.
- **Damage formula:** one roll per creature up to 10 creatures, scaled for larger stacks;
  +5% per point of attack over defense (at most +300%), and −2.5% per point of defense over
  attack (at most −70%). Also hatred (+50%), opposite elementals (+100%), jousting (+5% per
  hex), and halved damage for long shots, shooters in melee, and petrified targets.
- **Retaliation:** once per round. Royal Griffins retaliate without limit, and creatures
  with "no enemy retaliation" never trigger it.
- **Shooting:** limited shots. A shooter cannot shoot with an enemy next to it.
- **Morale:** +1 for a single-town army, +1 with Archangels, −1 against Ghost Dragons.
  Minotaur Kings always have at least +1. Undead, golems and elementals have no morale.
  Good morale gives another action; bad morale loses the turn.
- **Two-hex creatures** occupy two hexes, and **flying creatures** ignore paths.
- **Abilities:** double attacks, breath, three-headed and all-round attacks, Fireball and
  Death Cloud splash, strike and return, binding, blinding, cursing, death blow, disease,
  aging, paralysis, petrification, poison, death stare, life drain, lightning, weakness and
  dispel, fire shield, regeneration, rebirth, resurrection, demon summoning, Ogre Magi
  Bloodlust, Master Genie spells, magic resistance, and spell immunities.

`tests/test_heroes3.py` checks the hex geometry, the damage formula against hand
calculations, retaliation limits, double attacks, blocked shooters, morale, tie order and
rebirth.

### Simplifications

- **No heroes.** There are no hero skills, spells, artifacts, or Necromancy. Luck is
  always zero, since negative luck (including the Arch Devils' penalty) only exists in
  Horn of the Abyss. Necropolis loses most in this simplification, because in the real
  game its strength comes from Necromancy.
- **A bare battlefield:** no war machines, obstacles, terrain, sieges or tactics phase.
  Stacks start in level order down the edge of the field.
- Two-hex creatures always face the enemy. Ground movement counts hex steps around other
  stacks.
- Effects that creatures cast on attack last 3 rounds. Ogre Magi and Master Genies cast at
  advanced level for 6 rounds; Genies choose at random from ten helpful spells.
- Magic resistance (Battle Dwarves, the War Unicorn aura) applies to Blind, Curse,
  Weakness and the Thunderbird's lightning. Death Cloud hurts everything except undead.
  Fireball splash spares fire-immune creatures.
- Ignored, because they matter only with heroes or sieges: mana drain, Pegasus magic
  damper, Storm Elemental spells, and siege attacks.
- A battle is a draw after 60 rounds, or after 12 rounds without damage. Only 0.2% of
  battles were draws.

## Tactics

A tactic decides each stack's action when its turn comes (`experiments/heroes3_tactics.py`).
All tactics except `random` use casters the same way: Genies and Ogre Magi cast their
spells, Archangels resurrect when at least half their power would be used, and Pit Lords
summon Demons from the largest dead stack.

| Tactic | Plays like this |
| --- | --- |
| `guard` | Melee stacks stay within the four columns at their own edge and defend; they attack only enemies that come close. Shooters shoot. Without shooters, plays like `trader`. |
| `bait` | Attack at once only if the trade is favourable. Otherwise wait, then step as close as possible while staying out of every enemy's reach. |
| `trader` | Attack where the value destroyed minus the value lost to retaliation is largest; otherwise advance. |
| `rush` | Attack where the most value is destroyed; otherwise charge the nearest enemy. |
| `focus` | Everyone attacks the most valuable enemy stack and advances towards it. |
| `finisher` | Prefer attacks that destroy a whole stack, then those that kill the largest share. |
| `hunter` | Melee stacks go after enemy shooters first; shooters shoot them first. |
| `random` | Choose a kind of action at random (move, attack, shoot, wait, defend, cast), then one action of that kind. |

Values are the creatures' AI values from the game data. Shooters avoid shots whose
splash would hurt their own side more than the enemy.

## Method

A win scores 1, a draw 0.5, and a loss 0. Every pair of strategies, including a strategy
with itself, fought the same number of battles, half with each side attacking. Every
battle has its own seed, so `python -m experiments.heroes3_study` reproduces the 307,260
recorded battles exactly; this takes about five minutes on 18 cores. Win, draw and loss counts
are in `experiments/fixtures/heroes3_battles.json`.

Rankings use single-population Alpha-Rank with alpha=100 and m=50, as for the
[Minecraft duels](minecraft-results.md). We resample the battles within each pair 300 times
and rank again; "ranked first" is the share of resamples a strategy wins.

**Moving first is a disadvantage.** In mirror battles, where both sides have the same army
and tactic, the attacker scores only 0.34 to 0.41 in most tournaments, and 0.14 with
`focus`. The attacker wins speed ties, so its stacks are the first to step into the
enemy's reach. The schedule gives each strategy both sides equally often, so this adds
noise but favours no one.

## Town armies

Each town fields its seven upgraded creatures, with the number of creatures equal to
weekly growth times the number of weeks, without growth buildings. Both sides play
`trader`, which is the closest of our tactics to the game's own AI. Each pair of towns
fought 100 battles.

With two weeks of growth, Castle is the only sink of the response graph and ranks first in
every resample. Average score of the row town against the column town:

| | Castle | Tower | Conflux | Dungeon | Rampart | Stronghold | Fortress | Inferno | Necropolis | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Castle | 0.50 | 0.85 | 0.99 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 0.93 |
| Tower | 0.15 | 0.50 | 0.67 | 1.00 | 0.98 | 1.00 | 0.97 | 1.00 | 1.00 | 0.81 |
| Conflux | 0.01 | 0.33 | 0.50 | 0.82 | 0.97 | 0.98 | 0.91 | 1.00 | 1.00 | 0.72 |
| Dungeon | 0.00 | 0.00 | 0.18 | 0.50 | 0.23 | 0.92 | 0.96 | 0.80 | 1.00 | 0.51 |
| Rampart | 0.01 | 0.02 | 0.03 | 0.77 | 0.50 | 0.58 | 0.41 | 0.86 | 1.00 | 0.46 |
| Stronghold | 0.00 | 0.00 | 0.02 | 0.08 | 0.42 | 0.50 | 0.82 | 0.66 | 0.99 | 0.39 |
| Fortress | 0.00 | 0.03 | 0.09 | 0.04 | 0.59 | 0.18 | 0.50 | 0.93 | 0.92 | 0.36 |
| Inferno | 0.00 | 0.00 | 0.00 | 0.20 | 0.14 | 0.34 | 0.07 | 0.50 | 0.97 | 0.25 |
| Necropolis | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.08 | 0.03 | 0.50 | 0.07 |

Battles are rarely close: most pairs end above 0.9 or below 0.1. With identical rules and
tactics, a little more army usually wins every time. Castle's Archangels combine the best
attack and defense in the game (30/30), give +1 morale to the whole army, and resurrect
the fallen. Conflux has the most valuable army (57,744 in AI value, against Castle's
47,960), but greedy elementals spend their turns attacking a 30-defense Archangel.

### Sensitivity

| Tournament | First | Ranked first | Sink components |
| --- | --- | --- | --- |
| 1 week of growth | Castle | 100% | Castle |
| 2 weeks | Castle | 100% | Castle |
| 4 weeks | Castle | 100% | Castle |
| 2 weeks, equal gold (26,986 each) | Castle | 100% | Castle |
| 2 weeks, both play `rush` | Castle | 100% | Castle |
| 2 weeks, both play `focus` | Castle | 100% | Castle |
| 2 weeks, both play `finisher` | Castle | 100% | Castle |
| 2 weeks, both play `hunter` | Conflux | 70% | Castle, Conflux, Fortress, Tower |
| 2 weeks, both play `guard` | Tower | 100% | Tower |
| 2 weeks, both play `bait` | Tower | 98% | Tower |

Tournaments with other tactics have 50 battles per pair. At equal gold, the level 7 stacks
do not change: two creatures each, after rounding.

**The best town depends on how both sides play.** When neither side charges, Tower's
shooters (Titans, Arch Mages and Master Gremlins) get time to shoot, and Tower beats Castle
0.98 to 0.02 with `guard`.

**`hunter` produces a cycle.** Castle beats Tower (0.72), Tower beats Conflux (0.92), and
Conflux beats Castle (0.74). This is the kind of intransitive game where Alpha-Rank's
single sink differs from a plain average. Fortress is in the sink only through even
results against Tower, and its score is 0.003.

## Battle tactics

Both sides get the same town's army, with two weeks of growth, and differ only in tactic.
Each pair of tactics fought 40 battles with each of the nine towns' armies.

| | `guard` | `bait` | `trader` | `rush` | `focus` | `finisher` | `hunter` | `random` | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `guard` | 0.50 | 0.55 | 0.51 | 0.60 | 0.84 | 0.90 | 0.79 | 1.00 | 0.71 |
| `bait` | 0.45 | 0.50 | 0.57 | 0.67 | 0.59 | 0.85 | 0.91 | 1.00 | 0.69 |
| `trader` | 0.49 | 0.42 | 0.50 | 0.61 | 0.59 | 0.80 | 0.90 | 1.00 | 0.66 |
| `rush` | 0.40 | 0.33 | 0.39 | 0.50 | 0.46 | 0.77 | 0.83 | 1.00 | 0.59 |
| `focus` | 0.16 | 0.41 | 0.41 | 0.54 | 0.50 | 0.73 | 0.82 | 1.00 | 0.57 |
| `finisher` | 0.10 | 0.15 | 0.20 | 0.23 | 0.27 | 0.50 | 0.61 | 1.00 | 0.38 |
| `hunter` | 0.21 | 0.09 | 0.10 | 0.17 | 0.18 | 0.39 | 0.50 | 1.00 | 0.33 |
| `random` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.50 | 0.06 |

**Letting the enemy come pays.** `guard` is the only sink and ranks first in 89% of
resamples, `bait` in 9%, and `trader` in 2%. Both leading tactics refuse to walk into the
enemy's reach, so the enemy has to come to them and take the first strike. The lead is
small: `guard` beats `bait` 0.55 and `trader` 0.51, over 360 battles each. The bootstrap
interval of its score spans 0 to 1, because at alpha=100 the ranking turns on which side
of 0.5 those two results fall.

**Charging at one target is costly.** `focus` sends every stack towards the same enemy
stack, often into retaliation or range; it loses 0.16 to `guard`. `hunter` chases shooters
across the field and comes second to last. `random` did not win a single battle.

The best tactic depends on the army:

| Army | First | Ranked first | Sink components |
| --- | --- | --- | --- |
| Castle | `bait` | 72% | `bait`, `focus`, `guard`, `trader` |
| Rampart | `trader` | 90% | `trader` |
| Tower | `bait` | 86% | `bait` |
| Inferno | `guard` | 100% | `guard` |
| Necropolis | `guard` | 94% | `guard` |
| Dungeon | `focus` | 62% | `bait`, `focus`, `guard`, `rush` |
| Stronghold | `bait` | 58% | `bait`, `guard`, `rush`, `trader` |
| Fortress | `trader` | 25% | `bait`, `focus`, `guard`, `rush`, `trader` |
| Conflux | `trader` | 94% | `bait`, `focus`, `guard`, `rush`, `trader` |

With only 40 battles per pair, five of the nine armies end in a cycle of four or five
tactics rather than a single winner.

## Town and tactic together

The tournaments above change one thing at a time: the army with both sides on the same
tactic, or the tactic with both sides on the same army. Here each side chooses both. Each
of the 72 strategies is one town's 2-week army played with one tactic, such as
`Castle/trader`. Every pair fought 100 battles, 262,800 in total.

| Strategy | Mean score | Alpha-Rank | 95% interval | Ranked first |
| --- | --- | --- | --- | --- |
| Tower/`bait` | 0.95 | 0.35 | 0.22 to 0.35 | 59% |
| Castle/`trader` | 0.94 | 0.30 | 0.29 to 0.46 | 41% |
| Tower/`guard` | 0.91 | 0.06 | 0.05 to 0.08 | 0% |
| Castle/`bait` | 0.89 | 0.05 | 0.05 to 0.09 | 0% |
| Castle/`guard` | 0.84 | 0.05 | 0.01 to 0.06 | 0% |
| Tower/`trader` | 0.90 | 0.05 | 0.03 to 0.06 | 0% |

**The top is a cycle of mixed choices.** Castle/`trader` beats Tower/`bait` (0.70),
Castle/`bait` beats Castle/`trader` (0.64), and Tower/`bait` beats Castle/`bait` (0.80).
This extends the mirror tournaments: when both sides attack Castle wins, when both wait
Tower wins, and an attacking Castle beats a waiting Tower. Castle/`trader` is the only
strategy that beats Tower/`bait`. The two leaders are not separated by the data: their
intervals overlap and each ranks first in a large share of resamples.

**The winner depends on alpha.** Castle/`trader` leads from alpha 0.2 to 20, with 0.35 to
0.51 of the mass. Tower/`bait` moves ahead only near alpha=100.

**One sink holds 62 of the 72 strategies;** only the nine `random` strategies and
Necropolis/`hunter` are outside it. Chains of narrow wins connect almost every strategy
to every other. The sink alone therefore says little here, but the mass is concentrated:
the three strategies of the cycle hold 0.70 of it.

**The best tactic depends on the army.** By mean score: Castle `trader` 0.94, Tower `bait`
0.95, Conflux `trader` 0.81, Dungeon `bait` 0.66, Stronghold `bait` 0.64, Fortress `focus`
0.61, Rampart `trader` 0.59, Inferno `trader` 0.44, Necropolis `guard` 0.32. Averaged over
the nine armies, `bait` (0.64), `trader` (0.63), `guard` (0.61) and `rush` (0.60) are close.
`guard` leads the mirror-army tournament but not this one.

## Reproduce

```sh
uv run --group experiments python -m experiments.heroes3_study      # replay all battles
uv run --group experiments python -m experiments.heroes3_study --only combined  # one tournament
uv run --group experiments python -m experiments.evaluate_heroes3   # rankings and figures
uv run --group experiments marimo edit experiments/10_heroes3.py
```

The evaluation writes `summary.json` and Plotly figures to `experiments/outputs/heroes3/`.

## Replay videos

`experiments/heroes3_replay.py` renders seven one-minute clips for presentations:

| Clip | Shows |
| --- | --- |
| 1 | Castle vs Tower, both `trader`: Castle wins (85% over 100 battles) |
| 2 | Castle vs Tower, both `guard`: Tower wins (98% over 50 battles) |
| 3–5 | The `hunter` cycle: Castle beats Tower, Tower beats Conflux, Conflux beats Castle |
| 6 | `guard` vs `focus`, both with Castle's army: `focus` walks into reach |
| 7 | `bait` vs `rush`, both with Rampart's army |

Each clip replays a typical battle, not a hand-picked one: among 80 seeded battles (40 with
each side attacking), it takes one that the matchup's usual winner wins, in about the
median number of rounds. Battles longer than 55 seconds play faster; the speed is shown
on screen. Stacks are plain coloured tokens with name and count, with no game art. Damage
and kills appear over the target, and a bar shows how much of each army's starting value
is left.

```sh
uv run --group experiments python -m experiments.heroes3_replay       # all clips, about 30 s
uv run --group experiments python -m experiments.heroes3_replay 2 6   # selected clips
```

Videos go to `experiments/outputs/heroes3/videos/`, with all seven joined in
`all-clips.mp4`. Rendering needs `ffmpeg` with libx264.
