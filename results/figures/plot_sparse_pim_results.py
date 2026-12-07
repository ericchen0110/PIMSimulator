"""Export a slide-ready comparison from the saved combined-policy rankings."""

import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/pim-results-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


OUTPUT = Path(__file__).resolve().parent
SOURCE = OUTPUT.parent / "combined_sparse.ranking.csv"
with SOURCE.open(newline="") as stream:
    rankings = list(csv.DictReader(stream))


def profile(mapping):
    matches = [
        row for row in rankings
        if (row["mapping"], row["control"], row["gather"], row["scheduler"])
        == (mapping, "independent", "adaptive", "baseline")
    ]
    assert len(matches) == 1
    assert int(matches[0]["cases"]) == 30
    return matches[0]


fastest = profile("contiguous")
lower_power = profile("simd-aware")
profiles = [fastest, lower_power]
runtime = [1.0] + [1 / float(row["geomean_speedup"]) for row in profiles]
energy = [1.0] + [
    1 - float(row["estimated_geomean_energy_reduction_pct"]) / 100
    for row in profiles
]
power = [1.0] + [
    1 - float(row["estimated_geomean_power_reduction_pct"]) / 100
    for row in profiles
]
# Average power = energy / runtime; geometric means preserve this identity.
for index in (1, 2):
    assert abs(power[index] - energy[index] / runtime[index]) < 1e-12

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 15,
    "svg.fonttype": "none",
    "axes.titleweight": "bold",
})
fig = plt.figure(figsize=(16, 9), facecolor="white")
ink, muted = "#152C40", "#536373"
colors = ["#AAB4BE", "#2463BC", "#087F71"]
fig.text(0.055, 0.925, "Sparse PIM: speed and energy gains", fontsize=31,
         fontweight="bold", color=ink)
fig.text(0.055, 0.868,
         "48 configurations tested  •  30 workloads  •  geometric-mean ratios",
         fontsize=17, color=muted)

labels = ["Baseline", f"Fastest\n{float(fastest['geomean_speedup']):.2f}× speedup",
          f"Lower power\n{float(lower_power['geomean_speedup']):.2f}× speedup"]
panels = [("Runtime", runtime), ("Estimated energy", energy),
          ("Estimated average power", power)]
for panel_index, (title, values) in enumerate(panels):
    ax = fig.add_axes([0.20 + panel_index * 0.26, 0.385, 0.225, 0.36])
    ax.set_facecolor("white")
    ax.set_title(title, fontsize=19, loc="left", pad=22, color=ink)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E6EBEF", linewidth=0.8)
    ax.axvline(1, color="#7C8995", linewidth=1.1, linestyle=(0, (4, 4)))
    ax.barh([2, 1, 0], values, height=0.52, color=colors, edgecolor="none")
    for y, value in zip([2, 1, 0], values):
        inside = value > 1.3
        ax.text(value - 0.04 if inside else value + 0.035, y,
                f"{100 * value:.1f}%", va="center",
                ha="right" if inside else "left", fontsize=17,
                fontweight="bold", color="white" if inside else ink)
    ax.set_xlim(0, 1.65)
    ax.set_ylim(-0.55, 2.55)
    ax.set_xticks([0, 0.5, 1, 1.5])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_yticks([2, 1, 0], labels if panel_index == 0 else ["", "", ""])
    ax.tick_params(axis="both", length=0, colors=muted, labelsize=14, pad=10)
    ax.tick_params(axis="y", labelsize=16, colors=ink)
    for spine in ax.spines.values():
        spine.set_visible(False)

fig.text(0.57, 0.315, "Baseline = 100%  •  Shorter bars are better",
         ha="center", fontsize=16, color=muted)
fig.text(0.055, 0.235, "Fastest profile", fontsize=17,
         fontweight="bold", color=colors[1])
fig.text(0.055, 0.165,
         "Contiguous row placement + independent blocks\n"
         "Demand-loaded gather + normal scheduling",
         fontsize=15, color=ink, linespacing=1.5)
fig.text(0.535, 0.235, "Lower-power candidate", fontsize=17,
         fontweight="bold", color=colors[2])
fig.text(0.535, 0.165,
         "SIMD-aware row grouping; same control, cache and scheduler\n"
         "Average improvement; some workloads can slow down",
         fontsize=15, color=ink, linespacing=1.5)
fig.text(0.055, 0.075,
         "Baseline: round-robin rows, lockstep blocks, gather off, normal scheduling. FP16 throughout.",
         fontsize=12, color=muted)
fig.text(0.055, 0.039,
         "Energy and power are uncalibrated simulator estimates, not hardware measurements.",
         fontsize=12, color=muted)

for extension in ("png", "svg"):
    target = OUTPUT / f"sparse-pim-results.{extension}"
    fig.savefig(target, dpi=200, facecolor="white")
    print(target)
plt.close(fig)
