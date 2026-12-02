"""fig_q05_undirected.py

Plots undirected functional connectivity between the three region pairs (supports Q5) from a saved q05_q06_connectivity.py run.
Four measures, each on its own y axis (different units):
  spikes: mean Pearson r of 100 ms spike counts over every cross-region unit pair (slow changes kept; the Q4 count correlation, across regions);
  LFP, 1-100 Hz average: coherence, imaginary coherence, weighted phase-lag index (the last two ignore zero-lag coupling such as a shared reference).
One dot per mouse, grey line joins a mouse, black square and bar = mean and 95% CI over the 18 mice (saved groups tables).
The groups are region pairs, not regions, so the region colours are not used; the pair colours (purple, brown, grey) are set in this script.
The LFP in this run is not mains-notched. Reads saved outputs only; the only computation is a check that each mean of the dots equals the saved estimate.
Run: python fig_q05_undirected.py [--run <q05_q06 run folder>]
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

DEFAULT_RUN = "D:/analysis/con2phys/working/q05_q06_connectivity/20261018_143448"
PAIRS = ["1-2", "1-3", "2-3"]
PAIR_COLORS = {"1-2": "#7b3294", "1-3": "#a6611a", "2-3": "#555555"}      # purple, brown, grey: deliberately not the region colours
PAIR_LABEL = {"1-2": "Regions 1 and 2", "1-3": "Regions 1 and 3", "2-3": "Regions 2 and 3"}
PANELS = [("spike_mean_r", "spikes\ncount correlation, 100 ms", "mean r over cross-region unit pairs"),
          ("coh_broad_1_100", "LFP coherence\n1-100 Hz", "coherence"),
          ("icoh_broad_1_100", "LFP imaginary coherence\n1-100 Hz", "imaginary coherence"),
          ("wpli_broad_1_100", "LFP weighted phase-lag index\n1-100 Hz", "weighted phase-lag index")]
SEED = 0


def dots_panel(ax, pm, g, measure, rng, warnings, checks):
    wide = pm.pivot(index="mouse", columns="group", values=measure)[PAIRS]
    xs = {p: i + 1 + rng.uniform(-FS.JITTER, FS.JITTER, len(wide)) for i, p in enumerate(PAIRS)}
    for k in range(len(wide)):
        ax.plot([xs[p][k] for p in PAIRS], [wide.iloc[k][p] for p in PAIRS], color=FS.LINK_COLOR, lw=1, zorder=1)
    lows, highs = [], []
    for i, p in enumerate(PAIRS):
        vals = wide[p].to_numpy()
        mean_dots = float(np.nanmean(vals))
        checks[f"{measure}_{p}"] = (mean_dots, float(g.loc[p, "estimate"]))
        if not np.isclose(mean_dots, g.loc[p, "estimate"], rtol=1e-9):
            warnings.append(f"{measure} pair {p}: mean of dots {mean_dots} != saved estimate {g.loc[p, 'estimate']}")
        if np.isnan(vals).any():
            warnings.append(f"{measure}: pair {p} has {int(np.isnan(vals).sum())} NaN mice (not plotted)")
        ax.scatter(xs[p], vals, s=FS.DOT_SIZE, color=PAIR_COLORS[p], alpha=FS.DOT_ALPHA, zorder=2, linewidths=0)
        ax.errorbar([i + 1 + 0.28], [g.loc[p, "estimate"]], yerr=[[g.loc[p, "estimate"] - g.loc[p, "lo"]], [g.loc[p, "hi"] - g.loc[p, "estimate"]]],
                    fmt="s", color="black", markersize=FS.SUMMARY_MARKER_SIZE, elinewidth=FS.SUMMARY_BAR_WIDTH, capsize=0, zorder=3)
        lows += [np.nanmin(vals), g.loc[p, "lo"]]
        highs += [np.nanmax(vals), g.loc[p, "hi"]]
    lo, hi = min(lows), max(highs)
    ax.set_ylim(lo - (hi - lo) * FS.PAD_FRAC, hi + (hi - lo) * FS.PAD_FRAC)
    ax.set_xlim(0.5, 3.7)
    ax.set_xticks([1, 2, 3], ["1 ↔ 2", "1 ↔ 3", "2 ↔ 3"])
    return lo, hi


def build(run_dir):
    run_dir = Path(run_dir)
    FS.apply_style()
    pm = pd.read_csv(run_dir / "per_mouse_undirected.csv")
    warnings, checks = [], {}
    fig, axes = plt.subplots(1, len(PANELS), figsize=(22, 8.6))
    rng = np.random.default_rng(SEED)
    for ax, (measure, title, ylab) in zip(axes, PANELS):
        g = pd.read_csv(run_dir / f"groups_Q5_{measure}.csv").set_index("group")
        dots_panel(ax, pm, g, measure, rng, warnings, checks)
        ax.set_title(title)
        ax.set_ylabel(ylab)
    fig.legend(handles=[Line2D([0], [0], color="black", linewidth=FS.SUMMARY_BAR_WIDTH, label="mean and 95% CI over mice")], loc="lower left",
               bbox_to_anchor=(0.01, 0.0), ncol=1, frameon=False, fontsize=FS.FONT, handletextpad=0.3, labelspacing=0.3)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.16, wspace=0.42)
    return fig, warnings, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=DEFAULT_RUN)
    a = ap.parse_args()
    rec = json.load(open(Path(a.run) / "receipt.json"))
    fig, warnings, checks = build(a.run)
    cfg = rec.get("config", {})
    if cfg.get("run_suffix", "") or cfg.get("mice", ""):
        warnings.append("source run is not the full primary run (suffix or mouse subset set)")
    out = Path(P.make_run_dir("working", "figure_iteration_q05"))
    prov = ["script: fig_q05_undirected.py (style: con2phys_figstyle.py)", f"made: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
            f"source run: {a.run} (question script {rec.get('question_script')}, code git {rec.get('code_git_hash')})",
            "tables read: per_mouse_undirected.csv; " + "; ".join(f"groups_Q5_{m}.csv" for m, _, _ in PANELS),
            "dots = mice, grey line joins a mouse, black square and bar = mean and 95% CI over mice (percentile bootstrap, from the run)",
            "LFP per region = median over up to 12 evenly spaced channels; spectra Hann 2 s windows, 50% overlap; 1-100 Hz = average over that band",
            "NOT mains-notched: this run was made before line noise was notched in the LFP analyses",
            f"pair colours are a proposal, not yet in con2phys_figstyle.py: {PAIR_COLORS}",
            f"jitter {FS.JITTER}, seed {SEED}; dot check: {json.dumps(checks)}", f"warnings: {warnings}"]
    png = FS.save_figure(fig, out / "q05_undirected_by_region_pair", prov)
    FS.write_live_page(png, FS.PRIMARY_LIVE_DIR, warnings)
    print("OUT", out)
    print("WARNINGS", warnings)


if __name__ == "__main__":
    main()
