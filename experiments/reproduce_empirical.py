"""
Regenerate and validate all available empirical reproductions from the repository root.
"""

import argparse
import json
from pathlib import Path

from experiments.empirical import (
    CASES, PAPER_CURVE_ATOL, kuhn_exact_scores, kuhn_seed_study, run_case, top_profile_counts,
)
from experiments.empirical_artifacts import seed_figure, write_artifacts
from experiments.leduc_study import load_study, summarize, winners_figure


def main():
    """
    Run five metagames and both poker studies; fail on any paper mismatch.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiments/outputs/empirical"))
    args = parser.parse_args()
    summaries = []
    for name in CASES:
        run = run_case(name)
        write_artifacts(run, args.output)
        summary = run.summary
        summaries.append(summary)
        curve_error = max(summary["max_labelled_curve_error"], summary["max_sorted_curve_error"])
        if not summary["paper_table_matches"]:
            raise RuntimeError(f"{name}: scores or ranks differ from the paper table")
        if curve_error > PAPER_CURVE_ATOL:
            raise RuntimeError(f"{name}: sweep differs from the paper's plotted curves")
        if summary["endpoint_reference_error"] > 1e-10:
            raise RuntimeError(f"{name}: float64 scores differ from the Decimal reference")
        print(f"{name}: paper table matches; max curve error={curve_error:.3g}; "
              f"endpoint reference error={summary['endpoint_reference_error']:.3g}; "
              f"sweep status={summary['status']}")
    (args.output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")

    seeds = kuhn_seed_study()
    study = {
        "alpha": 300, "m": 50,
        "exact_payoff_scores": {str(players): kuhn_exact_scores(players) for players in (3, 4)},
        "seeds": seeds, "top_profile_counts": top_profile_counts(seeds),
    }
    (args.output / "kuhn_sampling.json").write_text(json.dumps(study, indent=2) + "\n")
    seed_figure(seeds).write_html(args.output / "kuhn_sampling.html", include_plotlyjs=True)
    print(f"kuhn sampling: {len(study['top_profile_counts'])} different winners across {len(seeds)} seeds")

    leduc = load_study()
    rows = summarize(leduc)
    (args.output / "leduc_psro.json").write_text(json.dumps(rows, indent=2) + "\n")
    winners_figure(leduc).write_html(args.output / "leduc_psro.html", include_plotlyjs=True)
    for row in rows:
        print(f"leduc, {row['agents']}: (0,0) first in {row['(0,0)_first']:g} of {row['runs']}, "
              f"(2,2) first in {row['(2,2)_first']:g}")


if __name__ == "__main__":
    main()
