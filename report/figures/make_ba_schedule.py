"""Regenerate the report's BA schedule figure from the saved per-run JSON.

Run with Python plus matplotlib and numpy:
    python report/figures/make_ba_schedule.py
"""
from pathlib import Path
import json
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cairosvg

import figure_style as style

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "evidence" / "standard_checks" / "courtyard_ba_ablation.json"
SCHEDULES = [("none", "No BA"), ("end", "At end"),
             ("every5", "Every 5 + end"), ("every1", "Every image")]


def main():
    style.use_style()
    # A4 with 2 cm margins: exact text width is 170 mm.
    style.TEXT = 170 / 25.4
    plt.rcParams.update({"font.sans-serif": [style._resolved_font], "font.size": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "legend.fontsize": 8})
    rows = json.loads(DATA.read_text())
    fig, ax = style.figure(width=style.TEXT, ratio=0.32)
    for x, (key, label) in enumerate(SCHEDULES):
        runs = sorted([r for r in rows if r["schedule"] == key],
                      key=lambda r: r["run"])
        if [r["run"] for r in runs] != list(range(5)):
            raise ValueError(f"Expected five unique PnP seeds for {key}")
        values = np.array([r["position_median_cm"] for r in runs])
        if not np.isfinite(values).all():
            raise ValueError("Non-finite position error")
        ax.scatter(x + np.linspace(-0.12, 0.12, 5), values, s=22,
                   color=style.PALETTE["blue"], alpha=0.85, linewidths=0,
                   label="Individual run" if x == 0 else None, zorder=3)
        median = statistics.median(values)
        ax.plot([x - 0.22, x + 0.22], [median, median], color="black",
                linewidth=1.8, label="Median of 5 runs" if x == 0 else None,
                zorder=4)
    ax.set_xticks(range(4), [label for _, label in SCHEDULES])
    ax.set_ylabel("Median camera-position\nerror (cm)")
    ax.set_xlabel("BA schedule")
    upper = max(2.05, float(np.ceil(max(r["position_median_cm"] for r in rows) * 1.15 * 2) / 2))
    ax.set_ylim(0, upper)
    ax.set_yticks(np.arange(0, upper + 0.01, 0.5))
    ax.set_xlim(-0.45, 3.45)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", frameon=True, framealpha=1,
              edgecolor="#BBBBBB")
    style.save(fig, str(HERE / "ba_schedule"), formats=("svg",))
    svg = HERE / "ba_schedule.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    # Cairo embeds the installed Nimbus CFF font correctly in the vector PDF.
    cairosvg.svg2pdf(url=str(HERE / "ba_schedule.svg"),
                    write_to=str(HERE / "ba_schedule.pdf"))


if __name__ == "__main__":
    main()
