"""fig_q01_fr_histograms.py

Q1 supporting figure: distribution of the firing rates of every unit, one panel per region (histogram on a linear or log rate axis,
set by --xscale; same bins and same count axis in all panels). Vertical lines mark the arithmetic and geometric mean over units.
Reads the saved Q1 run table per_unit_rates.csv (all 1,449 units, none excluded) and checks the unit count per region against the unit inventory table.
Style comes from con2phys_figstyle.py. Each run writes a new folder and refreshes a viewer page.

Run: python fig_q01_fr_histograms.py [--run <q01 run folder>] [--xscale linear|log] [--layout rows|cols] [--xmax <Hz>]
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_figstyle as FS  # noqa: E402
import con2phys_paths as P  # noqa: E402

DEFAULT_RUN = "D:/analysis/con2phys/working/q01_firing_rate/20261018_131745"
INVENTORY_AREA = "D:/analysis/con2phys/working/phase1_inventory/20260929_090620/inventory_area.csv"
N_BINS = 30
BIN_WIDTH_HZ = 0.5      # used when the axis is capped: fine bins emphasise the low rates
LIVE_DIR = Path("D:/analysis/con2phys/working/figure_iteration/q01_live")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=DEFAULT_RUN)
    ap.add_argument("--xscale", choices=["linear", "log"], default="linear")
    ap.add_argument("--layout", choices=["rows", "cols"], default="rows")
    ap.add_argument("--xmax", type=float, default=30.0)
    a = ap.parse_args()
    FS.apply_style()
    u = pd.read_csv(Path(a.run) / "per_unit_rates.csv")
    inv = pd.read_csv(INVENTORY_AREA).groupby("area")["n_units"].sum()
    warnings = []
    n = u.groupby("group")["rate_hz"].size()
    for r in (1, 2, 3):
        if int(n[r]) != int(inv[r]):
            warnings.append(f"region {r}: {int(n[r])} units in the run table but {int(inv[r])} in the inventory")
    if (u["rate_hz"] <= 0).any():
        warnings.append(f"{int((u['rate_hz'] <= 0).sum())} units with rate 0 cannot be placed on a log axis (not drawn)")
    pos = u[u["rate_hz"] > 0]
    lo, hi = pos["rate_hz"].min(), pos["rate_hz"].max()
    capped = a.xscale == "linear" and a.xmax > 0
    if capped:
        edges = np.arange(0.0, a.xmax + BIN_WIDTH_HZ / 2, BIN_WIDTH_HZ)
    else:
        edges = (np.logspace(np.log10(lo), np.log10(hi), N_BINS + 1) if a.xscale == "log" else np.linspace(lo, hi, N_BINS + 1))   # from the data, never hard-coded
        edges[0], edges[-1] = pos["rate_hz"].min(), pos["rate_hz"].max()
    above = {}
    if a.layout == "rows":
        fig, axes = plt.subplots(3, 1, figsize=(13, 11.5), sharex=True, sharey=True)
    else:
        fig, axes = plt.subplots(1, 3, figsize=FS.panel_figsize(3), sharex=True, sharey=True)
    counts, means = {}, {}
    for ax, r in zip(axes, (1, 2, 3)):
        v = pos.loc[pos["group"] == r, "rate_hz"].to_numpy()
        c, _ = np.histogram(v, bins=edges)
        counts[r] = int(c.sum())
        above[r] = int((v > a.xmax).sum()) if capped else 0       # units beyond the cap: not drawn, counted here and in the provenance file
        if counts[r] + above[r] != len(v):
            warnings.append(f"region {r}: {len(v) - counts[r] - above[r]} units fell outside the bins")
        ax.hist(v, bins=edges, color=FS.REGION_COLORS[r], alpha=FS.DOT_ALPHA, edgecolor="white", linewidth=0.8)
        ax.set_xscale(a.xscale)
        means[r] = (float(v.mean()), float(np.exp(np.log(v).mean())))   # over every unit of the region (unit level; the dots in the per-mouse figure are mouse level)
        ax.axvline(means[r][0], color="black", lw=3, ls="-", zorder=3)
        ax.axvline(means[r][1], color="black", lw=3, ls="--", zorder=3)
        if capped:
            ax.set_xlim(0, a.xmax)
            ax.set_xticks(np.arange(0, a.xmax + 1, 2))
        if a.layout == "cols" or ax is axes[-1]:
            ax.set_xlabel("firing rate (Hz)")
    (axes[1] if a.layout == "rows" else axes[0]).set_ylabel("units")
    fig.tight_layout()
    from matplotlib.lines import Line2D
    FS.region_legend(fig, extra_handles=[Line2D([0], [0], color="black", lw=3, ls="-", label="arithmetic mean of units"),
                                         Line2D([0], [0], color="black", lw=3, ls="--", label="geometric mean of units")])
    if a.layout == "rows":
        fig.subplots_adjust(bottom=0.22)   # room for the five legend lines
    out = Path(P.make_run_dir("working", "figure_iteration_q01"))
    prov = ["script: fig_q01_fr_histograms.py (style: con2phys_figstyle.py)", f"made: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
            f"source run: {a.run}; table read: per_unit_rates.csv; unit counts checked against {INVENTORY_AREA}",
            f"{N_BINS} {a.xscale}ly spaced bins from the smallest to the largest rate (x axis {a.xscale}); same bins, x axis and count axis in every panel",
            (f"x axis capped at {a.xmax} Hz with {BIN_WIDTH_HZ} Hz bins; units above the cap are NOT drawn: {json.dumps(above)} (regions 1, 2, 3)" if capped else "x axis not capped"),
            f"mean lines (arithmetic, geometric; Hz; over all units of each region, computed here from per_unit_rates.csv): {json.dumps(means)}",
            f"units per region drawn: {json.dumps(counts)}; warnings: {warnings}"]
    png = FS.save_figure(fig, out / f"q01_fr_histograms_by_region_{a.xscale}", prov)
    FS.write_live_page(png, FS.SCRATCHPAD_LIVE_DIR, warnings, title=FS.SCRATCHPAD_TITLE)
    print("OUT", out, counts, "above cap:", above, warnings)


if __name__ == "__main__":
    main()
