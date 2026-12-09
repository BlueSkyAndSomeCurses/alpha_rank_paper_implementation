"""
Rank the recorded Minecraft matches and save tables and figures from the repository root.
"""

import argparse
import json
from pathlib import Path

from experiments.minecraft import (
    ALPHA, M, evaluate, fairness, load_matches, reward_sensitivity, sink_shares, without,
)
from experiments.minecraft_figures import payoff_figure, ranking_figure, sweep_figure


def main():
    """
    Evaluate both games with bootstrap intervals and the hunt's reward sensitivity.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiments/outputs/minecraft"))
    parser.add_argument("--resamples", type=int, default=300)
    args = parser.parse_args()
    for mode in ("pvp", "hunt"):
        output = args.output / mode
        output.mkdir(parents=True, exist_ok=True)
        matches = load_matches(mode)
        result = evaluate(mode, matches=matches, resamples=args.resamples)
        summary = {
            "matches": len(matches), "alpha": ALPHA, "m": M, "resamples": args.resamples,
            "strategies": result.names, "payoffs": result.table.tolist(),
            "matches_per_pair": result.counts.tolist(), "sink_components": result.sinks,
            "ranking": result.rows(),
        }
        if mode == "pvp":
            summary["fairness"] = fairness(matches)
            summary["ranking_without_guard"] = evaluate(
                mode, matches=without(matches, "guard"), resamples=args.resamples).rows()
        else:
            summary["reward_sensitivity"] = reward_sensitivity(matches)
            summary["sink_shares"] = sink_shares(matches)
            summary["sink_shares_without_follower"] = sink_shares(without(matches, "follower"))
        (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        for name, figure in (("payoffs", payoff_figure), ("ranking", ranking_figure), ("sweep", sweep_figure)):
            figure(result).write_html(output / f"{name}.html", include_plotlyjs=True)
        print(f"{mode}: {len(matches)} matches; {len(result.sinks)} sink component(s)")
        for row in result.rows()[:5]:
            print(f"  {row['label']:24} {row['score']:.3f} [{row['low']:.3f}, {row['high']:.3f}] "
                  f"first in {row['ranked_first']:.0%} of resamples")


if __name__ == "__main__":
    main()
