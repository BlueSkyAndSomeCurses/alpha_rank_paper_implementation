"""
Rank the recorded Heroes III tournaments and save tables and figures from the repository root.
"""

import argparse
import json
from pathlib import Path

from experiments.heroes3_study import (
    describe, evaluate_tournament, load, overview, side_balance, tactics_by_town)
from experiments.minecraft import ALPHA, M
from experiments.minecraft_figures import payoff_figure, ranking_figure, sweep_figure


MAIN = ("towns-2w", "tactics", "combined")
TITLES = {"towns-2w": "Heroes III towns", "tactics": "Heroes III tactics",
          "combined": "Heroes III town and tactic"}


def main():
    """
    Write one summary for all tournaments plus full results and figures for the main three.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiments/outputs/heroes3"))
    parser.add_argument("--resamples", type=int, default=300)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = load()["tournaments"]
    summary = {"alpha": ALPHA, "m": M, "resamples": args.resamples,
               "tournaments": overview(args.resamples, data),
               "tactics_by_town": tactics_by_town(args.resamples, data)}
    for name in MAIN:
        result = evaluate_tournament(name, resamples=args.resamples, data=data)
        title = TITLES[name]
        summary[name] = {"compares": describe(name, data[name]), "strategies": result.names,
                         "payoffs": result.table.tolist(), "battles_per_pair": result.counts.tolist(),
                         "sink_components": result.sinks, "ranking": result.rows(),
                         "side_balance": side_balance(data[name]["records"])}
        for kind, figure in (("payoffs", payoff_figure), ("ranking", ranking_figure), ("sweep", sweep_figure)):
            figure(result, title=title).write_html(args.output / f"{name}-{kind}.html", include_plotlyjs=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for row in summary["tournaments"]:
        print(f"{row['tournament']:<18} first {row['first']:<10} {row['score']:.3f} "
              f"[{row['low']:.3f}, {row['high']:.3f}] in {row['ranked_first']:.0%}; sinks {row['sinks']}")
    for row in summary["tactics_by_town"]:
        print(f"{row['town']:<11} {row['first']:<9} {row['score']:.2f} first in {row['ranked_first']:.0%}; "
              f"sinks {row['sinks']}")


if __name__ == "__main__":
    main()
