"""Rebuild the repository overview from recorded predictions and simulated inputs."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .periodic import SeasonalProfile
from .signals import CHANNELS, SPLITS, waveform
from .simulation import scenarios

NAVY, TEAL, ORANGE = "#163452", "#00776b", "#af4d1c"
COLOURS = [NAVY, TEAL, ORANGE, "#70549c", "#ad3751"]


def overview(folder):
    run = json.loads((folder / "anomaly.json").read_text())["runs"][0]
    seed = run["seed"]
    decisions = pd.read_csv(folder / "anomaly_predictions.csv")
    decisions = decisions[decisions.seed == seed]
    series, y = waveform(seed)
    t = decisions["index"].to_numpy()
    np.testing.assert_array_equal(y[t], decisions.label)
    event = t[y[t] == 1]
    lo, hi = event[0] - 200, event[-1] + 201

    fig = plt.figure(figsize=(13, 8), facecolor="white")
    gs = fig.add_gridspec(2, 2, left=.10, right=.97, top=.93, bottom=.08,
                          width_ratios=(1.68, 1), wspace=.23, hspace=.45)
    left = gs[:, 0].subgridspec(7, 1, height_ratios=(1, 1, 1, 1, 1, .32, 1.65), hspace=.23)
    traces = [fig.add_subplot(left[i]) for i in range(len(CHANNELS))]
    traces[0].set_title(f"A    Five simulated indices, seed {seed}", loc="left", pad=15)
    for i, (name, ax) in enumerate(zip(CHANNELS, traces)):
        ax.plot(t, series[t, i], linewidth=.85, color=COLOURS[i])
        ax.set_ylabel(name.capitalize(), rotation=0, ha="right", va="center",
                      labelpad=29, color=COLOURS[i])
        ax.yaxis.set_label_coords(-.075, .5)
        ax.tick_params(labelbottom=False)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3, prune="both"))

    score = fig.add_subplot(left[6])
    score.set_title("B    Joint reconstruction score", loc="left", pad=8)
    score.plot(t, decisions.ocsvm_score, linewidth=1.1, color=TEAL)
    score.axhline(run["thresholds"]["ocsvm"], color=ORANGE, ls="--", lw=1.3,
                  label="Calibration threshold")
    score.legend(loc="lower right", fontsize=9)
    score.set(xlabel="Observation index", ylabel="OCSVM score")
    for ax in [*traces, score]:
        ax.axvspan(event[0], event[-1] + 1, color="#f4d395", alpha=.46, zorder=-1)
        ax.set_xlim(lo, hi)
        ax.grid(axis="x", color="#bfd0d9", alpha=.35)

    # Illustrate dependence in the labelled interval after the detection experiment.
    ax = fig.add_subplot(gs[0, 1])
    profile = SeasonalProfile.fit(series[:SPLITS[1]])
    cases = {name: (x, label) for name, x, label in scenarios(seed)}
    affected = np.flatnonzero(cases["dependence_drop"][1])
    phase = (affected + SPLITS[-2]) % len(profile.phase_mean)
    for name, label, colour in (("normal", "Normal", TEAL), ("dependence_drop", "Reversed", ORANGE)):
        residual = cases[name][0][affected] - profile.phase_mean[phase]
        a, b = residual[:-1, 1], residual[1:, 2]
        ax.scatter(a, b, color=colour, s=9, alpha=.42, edgecolors="none",
                   label=f"{label}   r = {np.corrcoef(a, b)[0, 1]:+.2f}")
    ax.set_title("C    Orders and shipments one step later", loc="left", pad=15)
    ax.set(xlabel="Order residual at t", ylabel="Shipment residual at t + 1")
    ax.legend(loc="upper center", ncol=2, fontsize=8.5, columnspacing=.7, handlelength=1)
    ax.margins(y=.18)

    report = json.loads((folder / "rul.json").read_text())
    pred = pd.read_csv(folder / "rul_predictions.csv")
    ax = fig.add_subplot(gs[1, 1])
    ax.set_title("D    Remaining life on 100 FD001 engines", loc="left", pad=12)
    ax.plot([0, 155], [0, 155], "--", color="#66819a", lw=1, label="Exact prediction")
    for mask, label, marker, colour in (
        (pred.cycles < 120, "Fewer than 120 cycles", "s", ORANGE),
        (pred.cycles >= 120, "At least 120 cycles", "o", TEAL),
    ):
        ax.scatter(pred.truth[mask], pred[report["selected"]][mask], color=colour, s=25,
                   edgecolors="white", linewidths=.5, label=label, marker=marker)
    ax.set(xlim=(-3, 156), ylim=(-3, 156), xlabel="Observed remaining cycles",
           ylabel="Predicted remaining cycles")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    with plt.rc_context({"font.size": 10, "axes.titleweight": "bold", "text.color": NAVY,
                         "axes.labelcolor": NAVY, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#c3cdd6", "xtick.color": "#526983", "ytick.color": "#526983",
                         "ytick.labelsize": 9, "xtick.labelsize": 9}):
        fig = overview(args.results)
        fig.savefig(args.results / "benchmark.png", dpi=170, bbox_inches="tight", pad_inches=.18)
        plt.close(fig)


if __name__ == "__main__":
    main()
