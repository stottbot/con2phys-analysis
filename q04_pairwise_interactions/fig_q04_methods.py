"""fig_q04_methods.py

Q4 figure: the two Q4 methods, each with slow shared rate changes kept or removed (the dots panel is the one in fig_q04_pairwise.py).
Left pair, shared y axis: count correlation (Pearson r of spike counts in 100 ms bins): slow changes kept (primary run), and removed (each unit's
  Gaussian-smoothed counts, s.d. 0.5 s, subtracted first; after Mizuseki and Buzsaki 2014).
Right pair, shared y axis: cross-correlogram strength (excess spike pairs within +-100 ms per sqrt(n_i n_j); after Wilson and McNaughton 1994): slow
  changes kept (independent-trains baseline), and removed (flank baseline, 100 to 300 ms either side).
One dot per mouse (mean over that mouse's within-region pairs), grey line joins a mouse, black square and bar = mean and 95% CI over the 18 mice (saved
groups tables). Reads saved outputs only; the only computation is the dot check.
Run: python fig_q04_methods.py
"""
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
from fig_q04_pairwise import dots_panel  # noqa: E402

W = Path("D:/analysis/con2phys/working")
PANELS = [  # (run folder, measure column, title, y label, y-axis group)
    (W / "q04_pairwise_interactions/20261018_131839", "mean_r", "count correlation\nslow changes kept", "mean pairwise r", 0),
    (W / "q04_alt_slow_removed/20261201_175026", "mean_r_slow_0p5s", "count correlation\nslow changes removed", "mean pairwise r", 0),
    (W / "q04_alt_crosscorr/20261201_174311", "mean_strength_indep", "cross-correlogram\nslow changes kept", "excess spike pairs within ±100 ms\n(per sqrt of the two spike counts)", 1),
    (W / "q04_alt_crosscorr/20261201_174311", "mean_strength_flank", "cross-correlogram\nslow changes removed", "excess spike pairs within ±100 ms\n(per sqrt of the two spike counts)", 1),
]
SEED = 0


def build():
    FS.apply_style()
    warnings, checks = [], {}
    fig, axes = plt.subplots(1, 4, figsize=(21, 8.6))
    rng = np.random.default_rng(SEED)
    lims = {0: [], 1: []}
    for ax, (run, measure, title, ylab, grp) in zip(axes, PANELS):
        pm = pd.read_csv(run / "per_mouse.csv")
        g = pd.read_csv(run / f"groups_{measure}.csv").set_index("group")
        lims[grp].append(dots_panel(ax, pm, g, measure, rng, warnings, checks))
        ax.set_title(title)
    for grp in (0, 1):
        lo, hi = min(l for l, _ in lims[grp]), max(h for _, h in lims[grp])
        first = True
        for ax, p in zip(axes, PANELS):
            if p[4] != grp:
                continue
            ax.set_ylim(lo - (hi - lo) * FS.PAD_FRAC, hi + (hi - lo) * FS.PAD_FRAC)
            if first:
                ax.set_ylabel(p[3])
                first = False
            else:
                plt.setp(ax.get_yticklabels(), visible=False)
    from matplotlib.lines import Line2D
    FS.region_legend(fig, extra_handles=[Line2D([0], [0], color="black", linewidth=FS.SUMMARY_BAR_WIDTH, label="mean and 95% CI over mice")])
    fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.24, wspace=0.18)
    pos = [ax.get_position() for ax in axes]          # open a gap between the two methods so the second y label has room
    shift = 0.045
    for ax, p_ in zip(axes[:2], pos[:2]):
        ax.set_position([p_.x0 - 0.0, p_.y0, p_.width - shift / 2, p_.height])
    axes[1].set_position([pos[1].x0 - shift / 2, pos[1].y0, pos[1].width - shift / 2, pos[1].height])
    axes[2].set_position([pos[2].x0 + shift / 2, pos[2].y0, pos[2].width - shift / 2, pos[2].height])
    axes[3].set_position([pos[3].x0 + shift / 2, pos[3].y0, pos[3].width - shift / 2, pos[3].height])
    return fig, warnings, checks


def main():
    fig, warnings, checks = build()
    out = Path(P.make_run_dir("working", "figure_iteration_q04"))
    prov = ["script: fig_q04_methods.py (style: con2phys_figstyle.py)", f"made: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
            "panels: " + "; ".join(f"{t.replace(chr(10), ' ')} = {r} groups_{m}.csv and per_mouse.csv" for r, m, t, _, _ in PANELS),
            "dots = mice (mean over within-region pairs), grey line joins a mouse, black square and bar = mean and 95% CI over mice (percentile bootstrap, from the run)",
            "count correlation: Pearson r of spike counts in 100 ms bins; removed = each unit's Gaussian-smoothed counts (s.d. 0.5 s) subtracted first",
            "cross-correlogram: (pairs within +-100 ms minus expected) / sqrt(n_i n_j); kept = independent-trains expectation; removed = flank (100-300 ms) expectation",
            f"jitter {FS.JITTER}, seed {SEED}; dot check: {json.dumps(checks)}", f"warnings: {warnings}"]
    png = FS.save_figure(fig, out / "q04_two_methods_slow_kept_removed", prov)
    FS.write_live_page(png, FS.PRIMARY_LIVE_DIR, warnings)
    print("OUT", out)
    print("WARNINGS", warnings)


if __name__ == "__main__":
    main()
