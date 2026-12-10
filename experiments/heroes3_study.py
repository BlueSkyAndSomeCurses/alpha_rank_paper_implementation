"""
Tournaments of simulated Heroes III battles, ranked with Alpha-Rank.

Two questions:

- towns: which town's army is strongest? Nine town armies fight each other with
  the same weeks of growth (or the same gold) and the same tactic on both sides.
- tactics: which way of playing is strongest? Both sides get the same town's army
  and differ only in tactic; every town is played.

A third, combined tournament lets each side pick both: every strategy is a town's
army played with one tactic, such as Castle/guard against Tower/rush.

Run python -m experiments.heroes3_study to replay every battle and rewrite
experiments/fixtures/heroes3_battles.json. Battles are seeded, so the file is
reproducible.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import os
from pathlib import Path
import time
import zlib

from experiments.heroes3 import TOWNS, Battle, army, army_cost
from experiments.heroes3_tactics import TACTICS


RESULTS = Path(__file__).resolve().parent / "fixtures" / "heroes3_battles.json"
DEFAULT_TACTIC = "trader"
WEEKS = (1, 2, 4)
TACTIC_WEEKS = 2
COMBINED_WEEKS = 2


def budget(weeks: float) -> float:
    """
    Mean cost of the nine towns' armies after this many weeks.
    """
    return sum(army_cost(army(town, weeks)) for town in TOWNS) / len(TOWNS)


def settings(reps_towns: int = 100, reps_tactics: int = 40, reps_combined: int = 100) -> dict[str, dict]:
    """
    Describe every tournament: what fights, how often, and with which armies.

    reps count battles per pair (per town for tactics); sides alternate, so they
    must be even.
    """
    found = {}
    for weeks in WEEKS:
        found[f"towns-{weeks}w"] = {"kind": "towns", "weeks": weeks, "tactic": DEFAULT_TACTIC,
                                    "reps": reps_towns}
    found["towns-2w-gold"] = {"kind": "towns", "weeks": 2, "tactic": DEFAULT_TACTIC,
                              "budget": round(budget(2)), "reps": reps_towns}
    for tactic in TACTICS:
        if tactic not in ("random", DEFAULT_TACTIC):
            found[f"towns-2w-{tactic}"] = {"kind": "towns", "weeks": 2, "tactic": tactic,
                                           "reps": reps_towns // 2}
    found["tactics"] = {"kind": "tactics", "weeks": TACTIC_WEEKS, "reps": reps_tactics}
    found["combined"] = {"kind": "combined", "weeks": COMBINED_WEEKS, "reps": reps_combined}
    return found


def strategies(setting: dict) -> tuple[str, ...]:
    """
    Name a tournament's strategies: towns, tactics, or town/tactic pairs.
    """
    if setting["kind"] == "towns":
        return TOWNS
    if setting["kind"] == "tactics":
        return tuple(TACTICS)
    return tuple(f"{town}/{tactic}" for town in TOWNS for tactic in TACTICS)


def battles(name: str, setting: dict) -> list[tuple]:
    """
    List every battle of a tournament as (a, b, town, a_attacks, seed).

    Strategies a and b are towns, tactics or town/tactic pairs. Each unordered pair,
    a pair with itself included, plays reps battles with a attacking in half of them.
    Tactic battles repeat this for every town's army.
    """
    names = strategies(setting)
    towns = TOWNS if setting["kind"] == "tactics" else (None,)
    jobs = []
    for (i, a), (j, b) in itertools.combinations_with_replacement(enumerate(names), 2):
        for town in towns:
            for rep in range(setting["reps"]):
                seed = zlib.crc32(f"{name}|{a}|{b}|{town}|{rep}".encode())
                jobs.append((a, b, town, rep % 2 == 0, seed))
    return jobs


def play(job: tuple, setting: dict) -> dict:
    """
    Fight one battle and report it from a's point of view.
    """
    a, b, town, a_attacks, seed = job
    sides = (a, b) if a_attacks else (b, a)
    if setting["kind"] == "towns":
        armies = {s: army(s, setting["weeks"], setting.get("budget")) for s in (a, b)}
        tactics = {s: TACTICS[setting["tactic"]] for s in (a, b)}
        result = Battle([armies[sides[0]], armies[sides[1]]],
                        [tactics[sides[0]], tactics[sides[1]]], seed).play()
    elif setting["kind"] == "combined":
        picks = [side.split("/") for side in sides]
        result = Battle([army(town_, setting["weeks"]) for town_, _ in picks],
                        [TACTICS[tactic] for _, tactic in picks], seed).play()
    else:
        stacks = army(town, setting["weeks"])
        result = Battle([stacks, stacks], [TACTICS[sides[0]], TACTICS[sides[1]]], seed).play()
    winner = result["winner"]
    score = 0.5 if winner is None else float((winner == 0) == a_attacks)
    return {"a": a, "b": b, "town": town, "a_attacks": a_attacks, "score": score,
            "rounds": result["rounds"]}


def _play_many(args):
    jobs, setting = args
    return [play(job, setting) for job in jobs]


def run(name: str, setting: dict, workers: int | None = None) -> list[dict]:
    """
    Play a tournament in parallel and count outcomes per (a, b, town, side).
    """
    jobs = battles(name, setting)
    workers = workers or os.cpu_count() or 1
    chunks = [jobs[i::workers * 4] for i in range(workers * 4)]
    with ProcessPoolExecutor(workers) as pool:
        played = [r for part in pool.map(_play_many, [(c, setting) for c in chunks]) for r in part]
    counts = defaultdict(lambda: [0, 0, 0, 0])
    for r in played:
        key = (r["a"], r["b"], r["town"], r["a_attacks"])
        counts[key][{1.0: 0, 0.5: 1, 0.0: 2}[r["score"]]] += 1
        counts[key][3] += r["rounds"]
    return [{"a": a, "b": b, "town": town, "a_attacks": side, "wins": w, "draws": d, "losses": l,
             "rounds": rounds} for (a, b, town, side), (w, d, l, rounds) in sorted(
                 counts.items(), key=lambda item: tuple(map(str, item[0])))]


def load() -> dict:
    """
    Read the recorded tournaments.
    """
    return json.loads(RESULTS.read_text())


def matches(records: list[dict], town: str | None = None) -> list[dict]:
    """
    Expand outcome counts into one match per battle for experiments.minecraft.evaluate.

    With town, keep only the tactic battles fought with that town's army.
    """
    found = []
    for r in records:
        if town is not None and r["town"] != town:
            continue
        for score, n in ((1.0, r["wins"]), (0.5, r["draws"]), (0.0, r["losses"])):
            found += [{"strategies": [r["a"], r["b"]], "score": score}] * n
    return found


def describe(name: str, setting: dict) -> str:
    """
    Say in words what a tournament compares.
    """
    if setting["kind"] == "tactics":
        return f"Tactics, same army on both sides, {setting['weeks']} weeks, all towns"
    if setting["kind"] == "combined":
        return f"Town and tactic chosen together, {setting['weeks']} weeks"
    army_ = f"{setting['weeks']} week{'s' * (setting['weeks'] != 1)} of growth"
    if "budget" in setting:
        army_ = f"equal gold ({setting['budget']:,})"
    return f"Towns, {army_}, both sides play {setting['tactic']}"


def evaluate_tournament(name: str, town: str | None = None, resamples: int = 300, data: dict | None = None):
    """
    Rank one recorded tournament with Alpha-Rank and bootstrap intervals.
    """
    from experiments.minecraft import evaluate

    data = load()["tournaments"] if data is None else data
    return evaluate("pvp", matches=matches(data[name]["records"], town), resamples=resamples)


def overview(resamples: int = 300, data: dict | None = None) -> list[dict]:
    """
    Summarise the winner and the sink components of every tournament.
    """
    data = load()["tournaments"] if data is None else data
    rows = []
    for name, setting in data.items():
        result = evaluate_tournament(name, resamples=resamples, data=data)
        best = result.rows()[0]
        rows.append({"tournament": name, "compares": describe(name, setting), "first": best["label"],
                     "score": best["score"], "low": best["low"], "high": best["high"],
                     "ranked_first": best["ranked_first"], "sinks": [list(s) for s in result.sinks],
                     **side_balance(setting["records"])})
    return rows


def tactics_by_town(resamples: int = 300, data: dict | None = None) -> list[dict]:
    """
    Rank the tactics separately for each town's army.
    """
    data = load()["tournaments"] if data is None else data
    rows = []
    for town in TOWNS:
        result = evaluate_tournament("tactics", town, resamples, data)
        best = result.rows()[0]
        rows.append({"town": town, "first": best["label"], "score": best["score"],
                     "ranked_first": best["ranked_first"], "sinks": [list(s) for s in result.sinks]})
    return rows


def side_balance(records: list[dict]) -> dict[str, float]:
    """
    Report how often the attacker wins in mirror battles, and the draw rate.

    The attacker moves first on ties; mirrored pairs show whether that matters.
    """
    mirror = [r for r in records if r["a"] == r["b"]]
    battles_ = sum(r["wins"] + r["draws"] + r["losses"] for r in mirror)
    attacker = sum((r["wins"] if r["a_attacks"] else r["losses"]) + r["draws"] / 2 for r in mirror)
    total = sum(r["wins"] + r["draws"] + r["losses"] for r in records)
    return {"attacker_score": attacker / battles_, "mirror_battles": battles_,
            "draw_rate": sum(r["draws"] for r in records) / total,
            "mean_rounds": sum(r["rounds"] for r in records) / total}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reps-towns", type=int, default=100)
    parser.add_argument("--reps-tactics", type=int, default=40)
    parser.add_argument("--reps-combined", type=int, default=100)
    parser.add_argument("--only", nargs="+", default=None,
                        help="replay only these tournaments and keep the others recorded in --output")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    chosen = settings(args.reps_towns, args.reps_tactics, args.reps_combined)
    found = {}
    if args.only:
        unknown = set(args.only) - set(chosen)
        if unknown:
            parser.error(f"unknown tournaments: {', '.join(sorted(unknown))}")
        found = json.loads(args.output.read_text())["tournaments"] if args.output.exists() else {}
        chosen = {name: chosen[name] for name in args.only}
    for name, setting in chosen.items():
        start = time.time()
        records = run(name, setting, args.workers)
        found[name] = {**setting, "records": records}
        n = sum(r["wins"] + r["draws"] + r["losses"] for r in records)
        print(f"{name}: {n} battles in {time.time() - start:.0f}s", flush=True)
    found = {name: found[name] for name in settings() if name in found}
    args.output.write_text(json.dumps({"rules": "experiments/heroes3.py", "tournaments": found},
                                      indent=None, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
