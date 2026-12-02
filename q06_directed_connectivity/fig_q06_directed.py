"""fig_q06_directed.py

Plots directed connectivity (Q6) for the three directions the questionnaire offers (1 -> 2, 3 -> 2, 3 -> 1) from a saved q05_q06_connectivity.py run (not
mains-notched, no channel cleaning, no artifact-window removal, median of up to 12 evenly spaced channels). Panels (each on its own y axis, different units):
  Granger causality, order 20 (40 ms), ln(variance ratio) (the primary measure);
  phase-slope index in theta 4-10, beta 13-30 and gamma 30-80 Hz (positive = the first region leads; Nolte et al. 2008, used by Catanese et al. 2016);
  spike-based lead asymmetry (population counts in 10 ms bins, cross-correlation at lags 1..10 bins with the first region leading minus the same with it lagging).
One dot per mouse, grey line joins a mouse, black square and bar = mean and 95% CI over the 18 mice (saved groups tables). Direction colours are set in this
script (not the region colours). Reads saved outputs only; the only computation is a check that each mean of the dots equals the saved estimate.
Run: python fig_q06_directed.py [--run <q05_q06 run folder>]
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
DIRS = ["1>2", "3>2", "3>1"]
LABELS = ["1 \u2192 2", "3 \u2192 2", "3 \u2192 1"]
COLORS = {"1>2": "#b2182b", "3>2": "#4d4d4d", "3>1": "#8c6bb1"}      # dark red, dark grey, violet: deliberately not the region colours
PANELS = [("gc_order20", "Granger causality\norder 20", "ln variance ratio"),
          ("psi_theta_4_10", "phase-slope index\ntheta 4-10 Hz", "phase-slope index"),
          ("psi_beta_13_30", "phase-slope index\nbeta 13-30 Hz", "phase-slope index"),
          ("psi_gamma_30_80", "phase-slope index\ngamma 30-80 Hz", "phase-slope index"),
          ("spike_lead_asymmetry", "spikes: lead asymmetry\n10 ms bins, ±10 bins", "mean cross-correlation, lead minus lag")]
SEED = 0


def dots_panel(ax, pm, g, measure, rng, warnings, checks):
    wide = pm.pivot(index="mouse", columns="group", values=measure)[DIRS]
    xs = {d: i + 1 + rng.uniform(-FS.JITTER, FS.JITTER, len(wide)) for i, d in enumerate(DIRS)}
    for k in range(len(wide)):
        ax.plot([xs[d][k] for d in DIRS], [wide.iloc[k][d] for d in DIRS], color=FS.LINK_COLOR, lw=1, zorder=1)
    lows, highs = [], []
    for i, d in enumerate(DIRS):
        vals = wide[d].to_numpy()
        m = float(np.nanmean(vals))
        checks[f"{measure}_{d}"] = (m, float(g.loc[d, "estimate"]))
        if not np.isclose(m, g.loc[d, "estimate"], rtol=1e-9, atol=1e-12):
            warnings.append(f"{measure} {d}: mean of dots {m} != saved estimate {g.loc[d, 'estimate']}")
        ax.scatter(xs[d], vals, s=FS.DOT_SIZE, color=COLORS[d], alpha=FS.DOT_ALPHA, zorder=2, linewidths=0)
        ax.errorbar([i + 1 + 0.28], [g.loc[d, "estimate"]], yerr=[[g.loc[d, "estimate"] - g.loc[d, "lo"]], [g.loc[d, "hi"] - g.loc[d, "estimate"]]],
                    fmt="s", color="black", markersize=FS.SUMMARY_MARKER_SIZE, elinewidth=FS.SUMMARY_BAR_WIDTH, capsize=0, zorder=3)
        lows += [np.nanmin(vals), g.loc[d, "lo"]]
        highs += [np.nanmax(vals), g.loc[d, "hi"]]
    lo, hi = min(lows), max(highs)
    ax.set_ylim(lo - (hi - lo) * FS.PAD_FRAC, hi + (hi - lo) * FS.PAD_FRAC)
    if lo < 0 < hi:
        ax.axhline(0, color="#999999", lw=1, zorder=0)
    ax.set_xlim(0.5, 3.7)
    ax.set_xticks([1, 2, 3], LABELS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=DEFAULT_RUN)
    a = ap.parse_args()
    run = Path(a.run)
    rec = json.load(open(run / "receipt.json"))
    FS.apply_style()
    pm = pd.read_csv(run / "per_mouse_directed.csv")
    pm = pm[pm.group.isin(DIRS)]
    warnings, checks = [], {}
    fig, axes = plt.subplots(1, len(PANELS), figsize=(25, 8.0))
    rng = np.random.default_rng(SEED)
    for ax, (measure, title, ylab) in zip(axes, PANELS):
        g = pd.read_csv(run / f"groups_Q6_{measure}.csv").set_index("group")
        dots_panel(ax, pm, g, measure, rng, warnings, checks)
        ax.set_title(title)
        ax.set_ylabel(ylab, fontsize=FS.FONT - 3)
    fig.legend(handles=[Line2D([0], [0], color="black", linewidth=FS.SUMMARY_BAR_WIDTH, label="mean and 95% CI over mice")], loc="lower left",
               bbox_to_anchor=(0.01, 0.0), ncol=1, frameon=False, fontsize=FS.FONT)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.88, bottom=0.16, wspace=0.42)
    out = Path(P.make_run_dir("working", "figure_iteration_q06"))
    prov = ["script: fig_q06_directed.py (style: con2phys_figstyle.py)", f"made: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
            f"source run: {run} (script {rec.get('question_script')}, code git {rec.get('code_git_hash')}); not mains-notched, no channel cleaning, no artifact-window removal",
            "tables read: per_mouse_directed.csv; " + "; ".join(f"groups_Q6_{m}.csv" for m, _, _ in PANELS),
            "Granger: bivariate AR, GC(x->y) = ln(var(e_y | past y) / var(e_y | past y and x)), order 20 samples at 500 Hz, 2 s windows; PSI positive = first region leads; "
            "spike lead asymmetry = mean cross-correlation at lags 1..10 bins (first region leading) minus lags -10..-1",
            "dots = mice, grey line joins a mouse, black square and bar = mean and 95% CI over mice (percentile bootstrap, from the run)",
            f"direction colours are a proposal, not yet in con2phys_figstyle.py: {COLORS}", f"jitter {FS.JITTER}, seed {SEED}; dot check: {json.dumps(checks)}", f"warnings: {warnings}"]
    png = FS.save_figure(fig, out / "q06_directed_three_directions", prov)
    FS.write_live_page(png, FS.PRIMARY_LIVE_DIR, warnings)
    print("OUT", out)
    print("WARNINGS", warnings)


if __name__ == "__main__":
    main()
