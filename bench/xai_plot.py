"""Visualise a detector's signed score components by timestamp and channel."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from .signals import CHANNELS

NAVY, TEAL, ORANGE = "#14324d", "#007669", "#ba491d"
METHOD = {"ocsvm": "LSTM and one-class SVM", "mse": "LSTM reconstruction MSE",
          "seasonal": "Seasonal score", "relations": "Additive relation score"}
SCENARIO = {"oscillation": "Three-channel oscillation", "half_amplitude": "Weak oscillation",
            "level_shift": "Inventory and delay shift", "single_channel": "Delay shift",
            "dependence_drop": "Reversed dependence", "normal": "Normal control",
            "reference": "Reference oscillation"}


def plot_cases(records):
    """Use one scale per record. Positive cells add to the score, negative cells offset it."""
    fig = plt.figure(figsize=(12, 3.85 * len(records)), facecolor="white")
    for row, item in enumerate(records):
        cells = np.array(item["cells"]).T
        total = cells.sum(axis=1)
        baseline, score, limit = (item[key] for key in ("baseline", "score", "threshold"))
        np.testing.assert_allclose(baseline + total.sum(), score, atol=1e-9)
        t = item["index"]
        scale = max(abs(cells).max(), 1e-12)
        signed = cells.min() < 0
        palette = [ORANGE, "#f7f8f8", TEAL] if signed else ["#f7f8f8", TEAL]
        cmap = LinearSegmentedColormap.from_list("contributions", palette)
        unit = 1 / len(records)
        bottom = 1 - (row + 1) * unit
        heat = fig.add_axes([.107, bottom + .202*unit, .525, .498*unit])
        img = heat.imshow(cells, aspect="auto", interpolation="nearest", cmap=cmap,
                          vmin=-scale if signed else 0, vmax=scale)
        heat.set_yticks(range(len(CHANNELS)), [name.capitalize() for name in CHANNELS])
        ticks = np.unique(np.linspace(0, cells.shape[1] - 1, 7, dtype=int))
        heat.set_xticks(ticks, ticks + t - cells.shape[1] + 1)
        heat.set_xlabel("Observation index", color=NAVY)
        heat.tick_params(colors=NAVY, length=0, pad=6)
        heat.set_yticks(np.arange(len(CHANNELS) - 1) + .5, minor=True)
        heat.grid(which="minor", color="white", linewidth=.9)
        heat.tick_params(which="minor", length=0)
        heat.spines[:].set_visible(False)
        cb = fig.add_axes([.645, bottom + .202*unit, .009, .498*unit])
        legend = fig.colorbar(img, cax=cb, ticks=[-scale, 0, scale] if signed else [0, scale/2, scale])
        legend.outline.set_visible(False)
        legend.ax.tick_params(colors=NAVY, labelsize=8, length=0)
        legend.ax.set_yticklabels([f"{val:.3f}" for val in legend.get_ticks()])
        bars = fig.add_axes([.745, bottom + .202*unit, .23, .498*unit])
        bars.barh(np.arange(len(total)), total, color=np.where(total < 0, ORANGE, TEAL), height=.54)
        extent = max(abs(total).max(), 1e-12)
        bars.set(xlim=(min(0, total.min()) - .03*extent, max(0, total.max()) + .41*extent),
                 ylim=(len(total) - .5, -.5))
        bars.axvline(0, lw=.8, color="#9ab2c2")
        bars.set_axis_off()
        for i, value in enumerate(total):
            bars.text(max(value, 0) + .027*extent, i, f"{value:+.3f}", va="center",
                      fontsize=10, color=NAVY)
        bars.text(0, 1.06, "Channel total", transform=bars.transAxes, color=NAVY,
                  fontsize=10, fontweight="bold")
        label = SCENARIO.get(item.get("scenario"), "Observation")
        title = f"{label} at {t}    /    {METHOD[item['method']]}"
        fig.text(.028, bottom + .90*unit, title, fontsize=14, fontweight="bold", color=NAVY)
        detail = (f"Baseline {baseline:.3f}     +     contributions {total.sum():.3f}"
                  f"     =     score {score:.3f}          |          threshold {limit:.3f}"
                  f"          |          margin {score-limit:+.3f}")
        fig.text(.028, bottom + .806*unit, detail, fontsize=10.4, color="#415e74")
        if "terms" in item:
            term, value = max(item["terms"].items(), key=lambda pair: pair[1])
            note = f"Largest individual term    {term}    {value:+.3f}"
        else:
            note = ("Green adds to the score. Orange reduces it." if signed
                    else "Darker green indicates a larger contribution.")
        fig.text(.028, bottom + .022*unit, note, color="#415e74", fontsize=9.4)
    return fig


def overview(folder):
    examples = json.loads((folder / "xai_examples.json").read_text(encoding="utf-8"))
    by_case = {(e["scenario"], e["method"]): e for e in examples}
    keys = [("single_channel", "ocsvm"), ("dependence_drop", "relations")]
    chosen = [by_case[key] for key in keys if key in by_case]
    if not chosen:
        raise ValueError("No matching detected events to display")
    return plot_cases(chosen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    figure = overview(args.results)
    figure.savefig(args.results / "xai.png", dpi=170, bbox_inches="tight", pad_inches=.18)
    plt.close(figure)
