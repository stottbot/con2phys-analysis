"""fig_q04_pairwise.py

Q4 figure: strength of pairwise spike-train interactions within each region at the 100 ms timescale (same design as the Q1 and Q2 figures).
Top row: mean pairwise correlation (Pearson r of spike counts) per mouse and region, one panel per variant of the Q4 run:
  100 ms bins (primary), 50 ms and 200 ms bins, slow drift removed (10 s moving average subtracted), rate-matched pairs (both units 1-10 Hz), task-residual
  (trial-averaged response removed), all on one shared y axis; and, on its own y axis, the jitter-corrected r (r minus r after jittering spikes by +-25 ms),
  which keeps only synchrony finer than about 25 ms and is a much smaller number.
  One dot per mouse (mean over that mouse's within-region pairs), grey line joins a mouse, black square and bar = mean and 95% CI over the 18 mice (saved groups tables).
Bottom: every within-region pair (r at 100 ms bins), black line across each cloud = primary mean over mice, grey band = its 95% CI over mice.
Reads saved outputs only; the only computation is the dot check (mean of the dots reproduces the saved estimate).
Each run writes a new folder (png, pdf, svg, provenance.txt) and refreshes a viewer page.
Run: python fig_q04_pairwise.py [--run <q04 run folder>]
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

DEFAULT_RUN = "D:/analysis/con2phys/working/q04_pairwise_interactions/20261018_131839"
PANELS = [("mean_r", "100 ms bins\n(primary)"),
          ("mean_r_bin50ms", "50 ms bins"),
          ("mean_r_bin200ms", "200 ms bins"),
          ("mean_r_drift_removed", "slow drift\nremoved"),
          ("mean_r_rate_matched", "rate-matched\npairs (1-10 Hz)"),
          ("mean_r_task_residual", "task response\nremoved")]
OWN_AXIS = ("mean_r_jitter_corrected", "synchrony finer\nthan 25 ms\n(jitter-corrected)")
SEED = 0
PAIR_DOT_SIZE = 6
PAIR_ALPHA = 0.25
PAIR_JITTER = 0.38


def dots_panel(ax, pm, g, measure, rng, warnings, checks):
    wide = pm.pivot(index="mouse", columns="group", values=measure)
    lows, highs = [], []
    xj = {a: a + rng.uniform(-FS.JITTER, FS.JITTER, len(wide)) for a in (1, 2, 3)}
    for i in range(len(wide)):
        ax.plot([xj[a][i] for a in (1, 2, 3)], [wide.iloc[i][a] for a in (1, 2, 3)], color=FS.LINK_COLOR, lw=1, zorder=1)
    for a in (1, 2, 3):
        vals = wide[a].to_numpy()
        mean_dots = float(np.nanmean(vals))
        checks[f"{measure}_region{a}"] = (mean_dots, float(g.loc[a, "estimate"]))
        if not np.isclose(mean_dots, g.loc[a, "estimate"], rtol=1e-9):
            warnings.append(f"{measure} region {a}: mean of dots {mean_dots} != saved estimate {g.loc[a, 'estimate']}")
        if np.isnan(vals).any():
            warnings.append(f"{measure}: region {a} has {int(np.isnan(vals).sum())} NaN mice (not plotted)")
        ax.scatter(xj[a], vals, s=FS.DOT_SIZE, color=FS.REGION_COLORS[a], alpha=FS.DOT_ALPHA, zorder=2, linewidths=0)
        ax.errorbar([a + 0.28], [g.loc[a, "estimate"]], yerr=[[g.loc[a, "estimate"] - g.loc[a, "lo"]], [g.loc[a, "hi"] - g.loc[a, "estimate"]]],
                    fmt="s", color="black", markersize=FS.SUMMARY_MARKER_SIZE, elinewidth=FS.SUMMARY_BAR_WIDTH, capsize=0, zorder=3)
        lows += [np.nanmin(vals), g.loc[a, "lo"]]
        highs += [np.nanmax(vals), g.loc[a, "hi"]]
    ax.set_xlim(0.5, 3.7)
    ax.set_xticks([1, 2, 3], ["", "", ""])
    return min(lows), max(highs)


def build(run_dir):
    run_dir = Path(run_dir)
    FS.apply_style()
    pm = pd.read_csv(run_dir / "per_mouse.csv")
    warnings, checks = [], {}
    n_top = len(PANELS) + 1
    fig = plt.figure(figsize=(27, 12.5))
    gs = fig.add_gridspec(2, 2 * n_top, height_ratios=[7.5, 5], hspace=0.45)
    axes = [fig.add_subplot(gs[0, 0:2])]
    axes += [fig.add_subplot(gs[0, 2 * i:2 * i + 2], sharey=axes[0]) for i in range(1, len(PANELS))]
    for ax in axes[1:]:
        plt.setp(ax.get_yticklabels(), visible=False)
    ax_own = fig.add_subplot(gs[0, 2 * len(PANELS):2 * n_top])
    rng = np.random.default_rng(SEED)
    lo_all, hi_all = [], []
    for ax, (measure, label) in zip(axes, PANELS):
        g = pd.read_csv(run_dir / f"groups_{measure}.csv").set_index("group")
        lo, hi = dots_panel(ax, pm, g, measure, rng, warnings, checks)
        lo_all.append(lo); hi_all.append(hi)
        ax.set_title(label)
    lo, hi = min(lo_all), max(hi_all)
    axes[0].set_ylim(lo - (hi - lo) * FS.PAD_FRAC, hi + (hi - lo) * FS.PAD_FRAC)
    axes[0].set_ylabel("mean pairwise r")
    g = pd.read_csv(run_dir / f"groups_{OWN_AXIS[0]}.csv").set_index("group")
    lo, hi = dots_panel(ax_own, pm, g, OWN_AXIS[0], rng, warnings, checks)
    ax_own.set_ylim(lo - (hi - lo) * FS.PAD_FRAC, hi + (hi - lo) * FS.PAD_FRAC)
    ax_own.set_title(OWN_AXIS[1])
    ax_own.set_ylabel("r minus jittered r")
    ax_own.yaxis.set_label_position("right")
    ax_own.yaxis.tick_right()
    # ---- bottom: every pair ----
    pc = pd.read_csv(run_dir / "pair_correlations.csv")
    if len(pc) != int(pm["n_pairs_total"].sum()):
        warnings.append(f"pair table has {len(pc)} pairs but per_mouse.csv counts {int(pm['n_pairs_total'].sum())} (n_pairs_valid sum {int(pm['n_pairs_valid'].sum())})")
    axb = fig.add_subplot(gs[1, :])
    rngb = np.random.default_rng(SEED + 1)
    gg = pd.read_csv(run_dir / "groups_mean_r.csv").set_index("group")
    v_all = []
    for a in (1, 2, 3):
        v = pc.loc[pc["area"] == a, "r_primary_bin"].dropna().to_numpy()
        v_all.append(v)
        axb.scatter(a + rngb.uniform(-PAIR_JITTER, PAIR_JITTER, len(v)), v, s=PAIR_DOT_SIZE, color=FS.REGION_COLORS[a], alpha=PAIR_ALPHA, linewidths=0, rasterized=True)
        axb.fill_between([a - PAIR_JITTER, a + PAIR_JITTER], float(gg.loc[a, "lo"]), float(gg.loc[a, "hi"]), color="black", alpha=0.3, linewidth=0, zorder=3)
        axb.hlines(float(gg.loc[a, "estimate"]), a - PAIR_JITTER, a + PAIR_JITTER, color="black", linewidth=FS.SUMMARY_BAR_WIDTH, zorder=4)
    allv = np.concatenate(v_all)
    axb.set_ylim(allv.min() - (allv.max() - allv.min()) * FS.PAD_FRAC, allv.max() + (allv.max() - allv.min()) * FS.PAD_FRAC)
    axb.axhline(0, color="#999999", lw=1, zorder=0)
    axb.set_xlim(0.5, 3.5)
    axb.set_xticks([1, 2, 3], ["", "", ""])
    axb.set_ylabel("pairwise r (100 ms bins)")
    axb.set_title("every pair of units within a region (black line and band: mean and 95% CI over mice)")
    from matplotlib.lines import Line2D
    FS.region_legend(fig, extra_handles=[Line2D([0], [0], color="black", linewidth=FS.SUMMARY_BAR_WIDTH, label="mean and 95% CI over mice")])
    fig.subplots_adjust(left=0.05, right=0.96, top=0.92, bottom=0.16, wspace=0.6)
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
    out = Path(P.make_run_dir("working", "figure_iteration_q04"))
    prov = ["script: fig_q04_pairwise.py (style: con2phys_figstyle.py)", f"made: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
            f"source run: {a.run} (question script {rec.get('question_script')}, code git {rec.get('code_git_hash')})",
            "tables read: per_mouse.csv; pair_correlations.csv; " + "; ".join(f"groups_{m}.csv" for m, _ in PANELS + [OWN_AXIS]),
            "top row: dots = mice (mean over within-region pairs), grey line joins a mouse, black square and bar = mean and 95% CI over mice (percentile bootstrap)",
            "jitter-corrected panel has its own y axis (much smaller values); bottom: one dot per pair, line and band from groups_mean_r.csv",
            f"jitter {FS.JITTER}, seed {SEED}; dot check: {json.dumps(checks)}", f"warnings: {warnings}"]
    png = FS.save_figure(fig, out / "q04_pairwise_by_region", prov)
    FS.write_live_page(png, FS.PRIMARY_LIVE_DIR, warnings)
    print("OUT", out)
    print("WARNINGS", warnings)


if __name__ == "__main__":
    main()
