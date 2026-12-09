# Minecraft matches

Scripted [Mineflayer](https://github.com/PrismarineJS/mineflayer) bots play matches
on a real Minecraft 1.21.4 server. Records are saved as JSON lines in `results/`;
`experiments/minecraft.py` ranks them. You do not need Minecraft to rerun the analysis.

## Playing matches

Requires Node 22 or later, on macOS or Linux. Read the
[Minecraft EULA](https://aka.ms/MinecraftEULA) first; the setup command accepts it.

```sh
cd minecraft
npm ci
ACCEPT_MINECRAFT_EULA=true ./setup.sh   # server and Java, into ./runtime (about 200 MB)
npm run check                           # verify combat mechanics
npm run pvp -- --matches 40 --arenas 24
npm run hunt -- --matches 40 --arenas 24
```

Runs resume: matches already in the output file are skipped. Use `--out FILE` to
start a separate data set, and do so after changing a strategy. Press Ctrl+C once
to stop after the current matches. Only one run can use `./runtime` at a time.

The server has no login checks, so it listens on 127.0.0.1 only (port 25665, or
25666 for the checks). Do not expose it. Each start deletes and recreates
`runtime/server/world`.

## Code

| File | Purpose |
| --- | --- |
| `src/server.js` | Start, configure, and stop the server |
| `src/body.js` | Bot body that enforces reach, attack timing, and movement limits |
| `src/tactics.js` | Shared movement, aiming, and perception |
| `src/pvp.js`, `src/hunt.js` | Kits, rules, and strategies |
| `src/arena.js` | Reset an arena, play a match, and record events |
| `src/run.js` | Schedule a round-robin across parallel arenas |
| `src/check.js` | Mechanics checks against the live server |

To add a strategy, add an entry to `STRATEGIES`. It returns a function that runs
20 times per second and acts only through the bot body.
