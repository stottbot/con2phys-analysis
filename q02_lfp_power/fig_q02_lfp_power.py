"""fig_q02_lfp_power.py

Q2 figure: broadband LFP power (1-100 Hz) per region, same design as the Q1 figure.
Top row: the five power methods of the Q2 run plus a 1/f-insensitive measure from the Q2 alternative run (one dot per mouse = mean over that
mouse's channels of log10 power; grey line joins a mouse; black square and bar = mean and 95% CI over the 18 mice, from the saved groups tables).
Bottom panel: every channel as a dot (Welch per channel, method M1), black line across each cloud = M1 mean over mice with its 95% CI over mice
as a thin band. Power is in (data units)^2 (the data set does not state the LFP unit), shown as log10.
Reads saved outputs only; the only computation is the dot check (the mean of the dots reproduces the saved estimate).
Each run writes a new folder (png, pdf, svg, provenance.txt) and refreshes a viewer page (FS.PRIMARY_LIVE_DIR).

Run: python fig_q02_lfp_power.py [--run <q02 run folder>]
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
from matplotlib.lines import Line2D

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_figstyle as FS  # noqa: E402
import con2phys_paths as P  # noqa: E402

DEFAULT_RUN = "D:/analysis/con2phys/working/q02_lfp_power/20261018_133904"
PANELS = [("m1_welch_log10", "Welch,\nper channel"),
          ("m1_artefact_segments_removed_log10", "Welch,\nflagged segments\nremoved"),
          ("m1_bipolar_log10", "bipolar,\nadjacent channels"),
          ("m2_median_channel_first_log10", "median channel\nfirst, then Welch"),
          ("m3_hilbert_log10", "band-pass\nplus Hilbert")]
ALT_RUN = "D:/analysis/con2phys/working/q02_alt_flat_spectrum/20261201_154920"
ALT_PANEL = ("flat_mean_log10psd", "1/f-insensitive:\nmean log power\nper octave")
ALT_YLABEL = "log10 power per Hz ((data units)²/Hz)"
SEED = 0
UNIT_DOT_SIZE = 22
UNIT_ALPHA = 0.55
UNIT_JITTER = 0.35
YLABEL = "log10 power ((data units)²)"


def build(run_dir):
    run_dir = Path(run_dir)
    FS.apply_style()
    pm = pd.read_csv(run_dir / "per_mouse.csv")
    pm_alt = pd.read_csv(Path(ALT_RUN) / "per_mouse.csv")
    warnings = []
    n_top = len(PANELS) + 1
    fig = plt.figure(figsize=(27, 12.5))
    gs = fig.add_gridspec(2, 2 * n_top, height_ratios=[7.5, 5])
    axes = [fig.add_subplot(gs[0, 0:2])]
    axes += [fig.add_subplot(gs[0, 2 * i:2 * i + 2], sharey=axes[0]) for i in range(1, len(PANELS))]   # shared y so the methods are comparable
    for ax in axes[1:]:
        plt.setp(ax.get_yticklabels(), visible=False)
    ax_alt = fig.add_subplot(gs[0, 2 * len(PANELS):2 * n_top])                  # own y axis (different quantity: per Hz)
    axes = np.array(axes)
    rng = np.random.default_rng(SEED)
    checks = {}
    all_lo, all_hi = [], []
    alt_lo, alt_hi = [], []
    for ax, (measure, label) in zip(list(axes) + [ax_alt], PANELS + [ALT_PANEL]):
        is_alt = ax is ax_alt
        src_dir = Path(ALT_RUN) if is_alt else run_dir
        g = pd.read_csv(src_dir / f"groups_{measure}.csv").set_index("group")
        wide = (pm_alt if is_alt else pm).pivot(index="mouse", columns="group", values=measure)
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
        (alt_lo if is_alt else all_lo).append(min(lows)); (alt_hi if is_alt else all_hi).append(max(highs))
        ax.set_xlim(0.5, 3.7)
        ax.set_xticks([1, 2, 3], ["", "", ""])
        ax.set_title(label)
    lo, hi = min(all_lo), max(all_hi)
    pad = (hi - lo) * FS.PAD_FRAC
    axes[0].set_ylim(lo - pad, hi + pad)   # shared; from every dot and CI bar in every panel, never hard-coded
    axes[0].set_ylabel(YLABEL)
    alo, ahi = min(alt_lo), max(alt_hi)
    ax_alt.set_ylim(alo - (ahi - alo) * FS.PAD_FRAC, ahi + (ahi - alo) * FS.PAD_FRAC)   # own limits, from its own dots and CI bars
    ax_alt.set_ylabel(ALT_YLABEL)
    # ---- bottom panel: every channel ----
    ch = pd.read_csv(run_dir / "channel_power.csv")
    if len(ch) != int(pm["n_channels"].sum()):
        warnings.append(f"channel table has {len(ch)} channels but per_mouse.csv counts {int(pm['n_channels'].sum())}")
    axb = fig.add_subplot(gs[1, :])
    rngb = np.random.default_rng(SEED + 1)
    gg = pd.read_csv(run_dir / "groups_m1_welch_log10.csv").set_index("group")
    for a in (1, 2, 3):
        v = ch.loc[ch["area"] == a, "welch_band_power_log10"].to_numpy()
        axb.scatter(a + rngb.uniform(-UNIT_JITTER, UNIT_JITTER, len(v)), v, s=UNIT_DOT_SIZE, color=FS.REGION_COLORS[a], alpha=UNIT_ALPHA, linewidths=0)
        axb.fill_between([a - UNIT_JITTER, a + UNIT_JITTER], float(gg.loc[a, "lo"]), float(gg.loc[a, "hi"]), color="black", alpha=0.3, linewidth=0, zorder=3)
        axb.hlines(float(gg.loc[a, "estimate"]), a - UNIT_JITTER, a + UNIT_JITTER, color="black", linewidth=FS.SUMMARY_BAR_WIDTH, zorder=4)
    clo, chi = ch["welch_band_power_log10"].min(), ch["welch_band_power_log10"].max()
    axb.set_ylim(clo - (chi - clo) * FS.PAD_FRAC, chi + (chi - clo) * FS.PAD_FRAC)   # every channel fits; from the data
    axb.set_xlim(0.5, 3.5)
    axb.set_xticks([1, 2, 3], ["", "", ""])
    axb.set_ylabel(YLABEL)
    fig.tight_layout()
    FS.region_legend(fig, extra_handles=[
        Line2D([0], [0], color="black", linewidth=FS.SUMMARY_BAR_WIDTH, label="mean and 95% CI over mice (Welch, per channel)")])
    fig.subplots_adjust(bottom=0.17)
    return fig, warnings, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=DEFAULT_RUN)
    a = ap.parse_args()
    rec = json.load(open(Path(a.run) / "receipt.json"))
    full = rec.get("config", {}).get("run_suffix", "") == "" and rec.get("config", {}).get("mice", "") == ""
    fig, warnings, checks = build(a.run)
    if not full:
        warnings.append("source run is not the full primary run (suffix or mouse subset set)")
    out = Path(P.make_run_dir("working", "figure_iteration_q02"))
    prov = ["script: fig_q02_lfp_power.py (style: con2phys_figstyle.py)", f"made: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
            f"source run: {a.run} (question script {rec.get('question_script')}, code git {rec.get('code_git_hash')})",
            "tables read: per_mouse.csv; channel_power.csv; " + "; ".join(f"groups_{m}.csv" for m, _ in PANELS),
            f"sixth top panel (own y axis, log10 power per Hz): {ALT_RUN} per_mouse.csv and groups_{ALT_PANEL[0]}.csv",
            "top row: dots = mice (mean over a mouse's channels of log10 band power 1-100 Hz; grey line joins a mouse); black square and bar = mean and 95% CI over mice from the saved groups table",
            "bottom panel: one dot per channel (Welch per channel), black line across each cloud = mean over mice, grey band = its 95% CI over mice (groups_m1_welch_log10.csv)",
            f"jitter {FS.JITTER}, seed {SEED}; dot check (mean of dots vs saved estimate): {json.dumps(checks)}", f"warnings: {warnings}"]
    png = FS.save_figure(fig, out / "q02_lfp_power_by_region", prov)
    FS.write_live_page(png, FS.PRIMARY_LIVE_DIR, warnings)
    print("OUT", out)
    print("WARNINGS", warnings)


if __name__ == "__main__":
    main()
