"""
Benchmark dense and sparse paths in isolated processes on seeded binary games.
"""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter
import warnings

import numpy as np

from alpharank import MultiPopulationGame, stationary_distribution, transition_matrix


def measure(players: int, backend: str) -> dict:
    """
    Measure construction/solve time, exact matrix storage, and process peak RSS.
    """
    shape = (2,) * players
    rng = np.random.default_rng(2026 + players)
    game = MultiPopulationGame(tuple(rng.normal(size=shape) for _ in shape))
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        start = perf_counter()
        matrix = transition_matrix(game, alpha=0.1, m=10, sparse=backend == "sparse")
        build_seconds = perf_counter() - start
        storage = (matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
                   if backend == "sparse" else matrix.nbytes)
        start = perf_counter()
        result = stationary_distribution(matrix)
        solve_seconds = perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "players": players, "states": 2 ** players, "backend": backend,
        "build_seconds": build_seconds, "solve_seconds": solve_seconds,
        "matrix_bytes": storage,
        "matrix_nnz": int(matrix.nnz if backend == "sparse" else np.count_nonzero(matrix)),
        "peak_process_rss_bytes": int(rss if sys.platform == "darwin" else rss * 1024),
        "factor_nnz": result.diagnostics.factor_nnz,
        "residual_l1": result.diagnostics.residual_l1,
        "warnings": [str(item.message) for item in captured],
        "probabilities": result.probabilities.tolist(),
    }


def main():
    """
    Run reproducible cases and save machine-readable measurements and Plotly charts.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiments/outputs/scaling"))
    parser.add_argument("--max-players", type=int, default=10)
    parser.add_argument("--worker", type=int)
    parser.add_argument("--backend", choices=["dense", "sparse"], default="sparse")
    args = parser.parse_args()
    if args.worker is not None:
        print(json.dumps(measure(args.worker, args.backend)))
        return
    if not 2 <= args.max_players <= 12:
        parser.error("--max-players must be between 2 and 12")
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "VECLIB_MAXIMUM_THREADS": "1"}
    rows = []
    for players in range(2, args.max_players + 1, 2):
        reference = None
        for backend in ("dense", "sparse"):
            if backend == "dense" and players > 8:
                continue
            completed = subprocess.run(
                [sys.executable, "-m", "experiments.benchmark_scaling",
                 "--worker", str(players), "--backend", backend],
                check=True, capture_output=True, text=True, env=env,
            )
            row = json.loads(completed.stdout)
            probabilities = np.array(row.pop("probabilities"))
            if backend == "dense":
                reference = probabilities
            row["dense_max_error"] = None if reference is None else float(max(abs(reference - probabilities)))
            if row["dense_max_error"] is not None and row["dense_max_error"] > 1e-10:
                raise RuntimeError("dense/sparse benchmark scores disagree")
            rows.append(row)
            print(f"{backend}: N={row['states']}, storage={row['matrix_bytes']} bytes, "
                  f"build={row['build_seconds']:.4f}s, solve={row['solve_seconds']:.4f}s")
    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {"python": platform.python_version(), "platform": platform.platform(),
                     "numpy": version("numpy"), "scipy": version("scipy"),
                     "seed": "2026 + player count", "alpha": 0.1, "m": 10,
                     "thread_limit": 1, "samples_per_case": 1,
                     "memory_note": "RSS is total fresh-worker peak including interpreter, inputs, solver and native allocations; matrix_bytes is exact stored array size",
                     "dense_limit_states": 256},
        "measurements": rows,
    }
    (args.output / "benchmark.json").write_text(json.dumps(payload, indent=2) + "\n")
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    figure = make_subplots(rows=1, cols=2, subplot_titles=("Build + solve time", "Matrix storage"))
    for backend in ("dense", "sparse"):
        subset = [row for row in rows if row["backend"] == backend]
        for column, values in (
            (1, [row["build_seconds"] + row["solve_seconds"] for row in subset]),
            (2, [row["matrix_bytes"] for row in subset]),
        ):
            figure.add_trace(go.Scatter(x=[row["states"] for row in subset], y=values,
                                       mode="lines+markers", name=backend, legendgroup=backend,
                                       showlegend=column == 1), row=1, col=column)
    figure.update_xaxes(type="log", title_text="Number of profiles")
    figure.update_yaxes(type="log", title_text="Seconds", row=1, col=1)
    figure.update_yaxes(type="log", title_text="Bytes", row=1, col=2)
    figure.update_layout(title="Single-run scaling measurements", template="plotly_white")
    figure.write_html(args.output / "scaling.html", include_plotlyjs=True)


if __name__ == "__main__":
    main()
