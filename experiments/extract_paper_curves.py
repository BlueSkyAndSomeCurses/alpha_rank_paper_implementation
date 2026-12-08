"""
Recover the paper's plotted sweep scores from the vector figures in its arXiv source.

The figures store every curve as a polyline, so scores can be read from PDF
coordinates rather than estimated from pixels. Download and unpack the source of
arXiv:1903.01373v4, then run from the repository root:

    uv run --with pymupdf==2.2 python -m experiments.extract_paper_curves PATH/TO/figs
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from experiments.empirical import CURVES_PATH


# The x axis ends at the last sampled alpha; round endpoints follow from its coordinates.
FIGURES = {
    "alphago": ("pi_vs_alpha_alphago.pdf", 100),
    "mujoco_soccer": ("pi_vs_alpha_soccer.pdf", 500),
    "kuhn_poker_3p": ("pi_vs_alpha_kuhn_poker_3p.pdf", 300),
    "kuhn_poker_4p": ("pi_vs_alpha_kuhn_poker_4p.pdf", 300),
    "leduc_poker": ("pi_vs_alpha_psro.pdf", 100),
}


def extract(path: Path, alpha_stop: float) -> dict:
    """
    Calibrate axes from grid lines, read all polylines, and label them by legend color.

    Fail if the sampled alphas are not the expected 20-point geometric grid or if
    the recovered scores do not sum to one at every alpha.
    """
    import pymupdf

    page = pymupdf.open(path)[0]
    words = page.get_text("words")
    strokes = [item for item in page.get_drawings() if item["type"] == "s"]
    grid = [item["rect"] for item in strokes
            if item["dashes"].startswith("[ 1") and len(item["items"]) == 1]
    xs = sorted({round(rect.x0, 4) for rect in grid if rect.width < 0.01})
    ys = sorted({round(rect.y0, 4) for rect in grid if rect.height < 0.01}, reverse=True)
    ticks = sorted(float(word[4]) for word in words
                   if re.fullmatch(r"\d\.\d+", word[4]) and word[0] < 48)
    if len(ticks) != len(ys):
        raise ValueError(f"{path.name}: cannot match y ticks to grid lines")
    # Grid lines are one decade apart, starting at 1e-4.
    decade = (xs[-1] - xs[0]) / (len(xs) - 1)
    score_per_point = (ticks[-1] - ticks[0]) / (ys[-1] - ys[0])

    curves, legend = [], []
    for item in strokes:
        if item["width"] != 2:
            continue
        color = tuple(round(channel, 4) for channel in item["color"])
        if len(item["items"]) == 1:
            legend.append((item["rect"].y0, color))
            continue
        points = [item["items"][0][1], *(segment[2] for segment in item["items"])]
        curves.append((color, [10 ** (-4 + (point.x - xs[0]) / decade) for point in points],
                       [ticks[0] + (point.y - ys[0]) * score_per_point for point in points]))

    alphas = np.geomspace(1e-4, alpha_stop, 20)
    for _, sampled, _ in curves:
        np.testing.assert_allclose(sampled, alphas, rtol=1e-4)
    scores = np.array([values for *_, values in curves])
    np.testing.assert_allclose(scores.sum(axis=0), 1, atol=5e-6)

    names = [word[4] for word in sorted(words, key=lambda word: word[1])
             if word[0] > 470 and word[4] != "..."]
    colors = [color for color, *_ in curves]
    labels = [None] * len(curves)
    for (_, color), name in zip(sorted(legend), names, strict=True):
        if colors.count(color) != 1:
            raise ValueError(f"{path.name}: legend color for {name} is ambiguous")
        labels[colors.index(color)] = name
    return {
        "figure": path.name, "figure_sha256": sha256(path.read_bytes()).hexdigest(),
        "alpha_start": 1e-4, "alpha_stop": alpha_stop, "num": 20,
        "labels": labels, "scores": [[round(float(v), 8) + 0.0 for v in row] for row in scores],
    }


def main():
    """
    Rebuild the committed curve fixture from a directory of paper figures.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", type=Path)
    args = parser.parse_args()
    payload = {
        "source": "https://arxiv.org/e-print/1903.01373v4",
        "note": "One row per plotted curve in drawing order; null labels are curves omitted from the legend",
        "cases": {name: extract(args.figures / filename, stop)
                  for name, (filename, stop) in FIGURES.items()},
    }
    text = json.dumps(payload, indent=1)
    # Keep numeric rows on single lines.
    text = re.sub(r"\[\s+([-\d.e,\s]+?)\s+\]", lambda m: "[" + " ".join(m[1].split()) + "]", text)
    CURVES_PATH.write_text(text + "\n")
    print(f"wrote {CURVES_PATH}")


if __name__ == "__main__":
    main()
