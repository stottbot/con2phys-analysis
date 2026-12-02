"""fig_q01_firing_rate.py

Q1 figure: firing rate per region, one dot per mouse (grey line joins a mouse), black square and bar = mean and 95% CI over mice
read from the saved run table. Five panels show five ways to average the unit rates (arithmetic mean, geometric mean, median, arithmetic
mean without units below the rate floor, arithmetic mean with the last spike time as the duration). The script reports the averages
side by side and does not pick one. A sixth panel shows one dot per neuron on a log axis.
Reads saved outputs only; recomputes nothing except the dot check (the mean of the dots must reproduce the saved estimate).
Style (colours, fonts, legend, saving, viewer page) comes from con2phys_figstyle.py.
Each run writes a new folder (png, pdf, svg, provenance.txt) and refreshes a self-reloading viewer page.

Run: python fig_q01_firing_rate.py [--run <q01 run folder>]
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

# ---- config: every choice specific to this figure ----
DEFAULT_RUN = "D:/analysis/con2phys/working/q01_firing_rate/20261018_131745"
PANELS = [("arith_mean_hz", "arithmetic\nmean"), ("geo_mean_hz", "geometric\nmean"), ("median_hz", "median"),
          ("arith_mean_hz_excl_lt_floor", "arith. mean,\nunits below\nfloor excluded"),
          ("arith_mean_hz_last_spike_denominator", "arith. mean,\nduration to\nlast spike")]   # the five alternative averages
SEED = 0
UNIT_DOT_SIZE = 22      # bottom panel: one dot per neuron (1,449 dots)
UNIT_ALPHA = 0.55
UNIT_JITTER = 0.35
LIVE_DIR = Path("D:/analysis/con2phys/working/figure_iteration/q01_live")


def build(run_dir):
    run_dir = Path(run_dir)
    FS.apply_style()
    pm = pd.read_csv(run_dir / "per_mouse.csv")
    warnings = []
    fig = plt.figure(figsize=(24, 12.5))
    gs = fig.add_gridspec(2, 2 * len(PANELS), height_ratios=[7.5, 5])
    axes = [fig.add_subplot(gs[0, 0:2])]
    axes += [fig.add_subplot(gs[0, 2 * i:2 * i + 2], sharey=axes[0]) for i in range(1, len(PANELS))]   # shared y so the averages are comparable
    for ax in axes[1:]:
        plt.setp(ax.get_yticklabels(), visible=False)
    axes = np.array(axes)
    rng = np.random.default_rng(SEED)
    checks = {}
    all_lo, all_hi = [], []
    for ax, (measure, label) in zip(axes, PANELS):
        g = pd.read_csv(run_dir / f"groups_{measure}.csv").set_index("group")
        wide = pm.pivot(index="mouse", columns="group", values=measure)
        lows, highs = [], []
        for a in (1, 2, 3):
            vals = wide[a].to_numpy()
            if np.isnan(vals).any():
                warnings.append(f"{measure}: region {a} has {int(np.isnan(vals).sum())} NaN mice (not plotted)")
            mean_dots = float(np.nanmean(vals))               # dot check (second path)
            checks[f"{measure}_region{a}"] = (mean_dots, float(g.loc[a, "estimate"]))
            if not np.isclose(mean_dots, g.loc[a, "estimate"], rtol=1e-9):
                warnings.append(f"{measure} region {a}: mean of dots {mean_dots} != saved estimate {g.loc[a, 'estimate']}")
            lows += [np.nanmin(vals), g.loc[a, "lo"]]
            highs += [np.nanmax(vals), g.loc[a, "hi"]]
        xj = {a: a + rng.uniform(-FS.JITTER, FS.JITTER, len(wide)) for a in (1, 2, 3)}
        for i in range(len(wide)):                             # one grey line per mouse across regions
            ax.plot([xj[a][i] for a in (1, 2, 3)], [wide.iloc[i][a] for a in (1, 2, 3)], color=FS.LINK_COLOR, lw=1, zorder=1)
        for a in (1, 2, 3):
            ax.scatter(xj[a], wide[a], s=FS.DOT_SIZE, color=FS.REGION_COLORS[a], alpha=FS.DOT_ALPHA, zorder=2, linewidths=0)
            ax.errorbar([a + 0.28], [g.loc[a, "estimate"]], yerr=[[g.loc[a, "estimate"] - g.loc[a, "lo"]], [g.loc[a, "hi"] - g.loc[a, "estimate"]]],
                        fmt="s", color="black", markersize=FS.SUMMARY_MARKER_SIZE, elinewidth=FS.SUMMARY_BAR_WIDTH, capsize=0, zorder=3)
        all_lo.append(min(lows)); all_hi.append(max(highs))
        ax.set_xlim(0.5, 3.7)
        ax.set_xticks([1, 2, 3], ["", "", ""])
        ax.set_title(label)
    lo, hi = min(all_lo), max(all_hi)
    pad = (hi - lo) * FS.PAD_FRAC
    axes[0].set_ylim(lo - pad, hi + pad)   # shared; from every dot and CI bar in every panel, never hard-coded
    axes[0].set_ylabel("firing rate (Hz)")
    ur = pd.read_csv(run_dir / "per_unit_rates.csv")
    if len(ur) != int(pm["n_units"].sum()):
        warnings.append(f"per-unit table has {len(ur)} units but per_mouse.csv counts {int(pm['n_units'].sum())}")
    axb = fig.add_subplot(gs[1, :])
    rngb = np.random.default_rng(SEED + 1)
    for a in (1, 2, 3):
        v = ur.loc[ur["group"] == a, "rate_hz"].to_numpy()
        axb.scatter(a + rngb.uniform(-UNIT_JITTER, UNIT_JITTER, len(v)), v, s=UNIT_DOT_SIZE, color=FS.REGION_COLORS[a], alpha=UNIT_ALPHA, linewidths=0)
    for measure, marker, dx in (("arith_mean_hz", "s", 0.0),):
        gg = pd.read_csv(run_dir / f"groups_{measure}.csv").set_index("group")
        for a in (1, 2, 3):
            e = float(gg.loc[a, "estimate"])
            axb.fill_between([a - UNIT_JITTER, a + UNIT_JITTER], float(gg.loc[a, "lo"]), float(gg.loc[a, "hi"]), color="black", alpha=0.3, linewidth=0, zorder=3)
            axb.hlines(e, a - UNIT_JITTER, a + UNIT_JITTER, color="black", linewidth=FS.SUMMARY_BAR_WIDTH, zorder=4)
    ulo, uhi = ur["rate_hz"].min(), ur["rate_hz"].max()
    if ulo <= 0:
        warnings.append(f"{int((ur['rate_hz'] <= 0).sum())} units with rate 0 cannot be placed on the log axis (not drawn)")
        ulo = ur.loc[ur["rate_hz"] > 0, "rate_hz"].min()
    axb.set_yscale("log")
    axb.set_ylim(ulo / 1.3, uhi * 1.3)                     # every neuron fits; from the data with a multiplicative pad
    axb.set_xlim(0.5, 3.5)
    axb.set_xticks([1, 2, 3], ["", "", ""])
    axb.set_ylabel("firing rate (Hz)")
    fig.tight_layout()
    from matplotlib.lines import Line2D
    FS.region_legend(fig, extra_handles=[
        Line2D([0], [0], color="black", linewidth=FS.SUMMARY_BAR_WIDTH, label="arithmetic mean and 95% CI over mice")])
    fig.subplots_adjust(bottom=0.17)   # the legend (four lines) sits below both rows
    return fig, warnings, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=DEFAULT_RUN)
    a = ap.parse_args()
    rec = json.load(open(Path(a.run) / "receipt.json"))
    full = rec.get("config", {}).get("drop_units", "") == "" and rec.get("config", {}).get("run_suffix", "") == ""
    fig, warnings, checks = build(a.run)
    if not full:
        warnings.append("source run is not the full primary run (suffix or drop list set)")
    out = Path(P.make_run_dir("working", "figure_iteration_q01"))
    prov = ["script: fig_q01_firing_rate.py (style: con2phys_figstyle.py)", f"made: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
            f"source run: {a.run} (question script {rec.get('question_script')}, code git {rec.get('code_git_hash')})",
            "tables read: per_mouse.csv; " + "; ".join(f"groups_{m}.csv" for m, _ in PANELS),
            "top row: dots = mice (grey line joins a mouse); black square and bar = mean and 95% CI over mice from the saved groups table",
            "bottom panel: one dot per neuron (all units, per_unit_rates.csv), log rate axis; black line across each cloud = arithmetic mean over mice, grey band = its 95% CI over mice (groups_arith_mean_hz.csv)",
            f"jitter {FS.JITTER}, seed {SEED}; dot check (mean of dots vs saved estimate): {json.dumps(checks)}", f"warnings: {warnings}"]
    png = FS.save_figure(fig, out / "q01_firing_rate_by_region", prov)
    FS.write_live_page(png, LIVE_DIR, warnings)
    print("OUT", out)
    print("WARNINGS", warnings)


if __name__ == "__main__":
    main()
