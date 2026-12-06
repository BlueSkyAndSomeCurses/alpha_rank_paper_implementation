"""
Regenerate and validate all canonical artifacts from the repository root.
"""

import argparse
import json
from pathlib import Path

from experiments.canonical import run_case
from experiments.canonical_artifacts import write_artifacts


def main():
    """
    Run all three fixtures and fail if numerical or paper-table comparisons differ.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiments/outputs/canonical"))
    args = parser.parse_args()
    summaries = []
    for name in ("rock_paper_scissors", "biased_rps", "battle_of_the_sexes"):
        run = run_case(name)
        write_artifacts(run, args.output)
        summaries.append(run.summary)
        if not run.summary["paper_table_matches"]:
            raise RuntimeError(f"{name}: rounded paper table does not match")
        if run.summary["failed_points"] or run.summary["max_float64_reference_error"] > 1e-10:
            raise RuntimeError(f"{name}: solver/reference comparison failed; inspect saved diagnostics")
        print(f"{name}: paper table matches; max error={run.summary['max_float64_reference_error']:.3g}; "
              f"sweep status={run.sweep.status}")
    (args.output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
