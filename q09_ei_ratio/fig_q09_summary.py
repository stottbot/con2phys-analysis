"""Q9 results figure: excitation-inhibition proxies per region, from the saved Q9 run (no recomputation).

Three panels, every mouse a dot, a grey line joins one mouse across regions, the black bar is the mean over the 18 mice with the run's 95% bootstrap CI
(read from the groups tables and checked against the per-mouse values):
  1. spike-based: log10 of (broad-spiking units / narrow-spiking units) with a pseudocount, narrow = trough-to-peak under the Q7 cut (0.40 ms);
     higher = more excitation. (The strict ratio is undefined where a region has no narrow units: 8 mice in Region 1.)
  2. LFP aperiodic exponent, 30-70 Hz fit (the run's primary); lower = flatter = read as more excitation.
  3. LFP aperiodic exponent, 40-90 Hz fit (the largest fit-range change in the sweep).
Reads q09_ei_ratio run 20261018_132554 (a run without the mains notch and LFP cleaning; it uses the Q7 unit table of run 20261018_131747).
Writes a new run folder with the figure. Run: python fig_q09_summary.py
"""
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

SRC = Path("D:/analysis/con2phys/working/q09_ei_ratio/20261018_132554")
PANELS = [("log10_count_ratio_cutoff_pseudo", "log10 broad / narrow units\n(higher = more excitation)"),
          ("lfp_exponent", "LFP exponent, 30-70 Hz fit\n(lower = more excitation)"),
          ("lfp_exponent_fit_40-90", "LFP exponent, 40-90 Hz fit\n(lower = more excitation)")]


def main():
    pm = pd.read_csv(SRC / "per_mouse.csv")
    out = P.make_run_dir("working", "fig_q09_summary")
    fig, axs = plt.subplots(1, 3, figsize=(20, 8.5), layout="constrained")
    rng = np.random.default_rng(0)
    for ax, (col, lab) in zip(axs, PANELS):
        W = pm.pivot(index="mouse", columns="group", values=col)
        g = pd.read_csv(SRC / f"groups_{col}.csv").set_index("group")
        jit = rng.uniform(-0.08, 0.08, size=len(W))
        for i, (m, r) in enumerate(W.iterrows()):
            ax.plot(np.array([1, 2, 3]) + jit[i], r[[1, 2, 3]].to_numpy(float), color="0.75", lw=1.2, zorder=1)
        for reg in (1, 2, 3):
            v = W[reg].to_numpy(float)
            assert abs(np.nanmean(v) - float(g.loc[reg, "estimate"])) < 1e-9, (col, reg)          # the dots reproduce the saved estimate
            assert int(np.isfinite(v).sum()) == int(g.loc[reg, "n_mice"]), (col, reg)
            ax.scatter(reg + jit, v, s=90, color=FS.REGION_COLORS[reg], edgecolor="black", linewidth=0.8, zorder=2)
            ax.plot([reg + 0.25, reg + 0.25], [g.loc[reg, "lo"], g.loc[reg, "hi"]], color="black", lw=4, zorder=3)
            ax.plot([reg + 0.17, reg + 0.33], [g.loc[reg, "estimate"]] * 2, color="black", lw=4, zorder=3)
        ax.set_xticks([1, 2, 3], [f"{FS.REGION_WORD} {r}" for r in (1, 2, 3)], fontsize=FS.FONT + 2, fontweight="bold")
        ax.set_ylabel(lab, fontsize=FS.FONT + 2)
        ax.tick_params(axis="y", labelsize=FS.FONT)
        ax.set_xlim(0.6, 3.6)
        ax.spines[["top", "right"]].set_visible(False)
    png = FS.save_figure(fig, str(out / "fig_q09_summary"), [f"fig_q09_summary.py; source {SRC}; panels {[p[0] for p in PANELS]}",
                         "dot = one mouse (18), grey line joins a mouse, black bar = mean over mice and the run's 95% bootstrap CI; narrow = trough-to-peak under 0.40 ms (Q7 cut); run predates the mains notch"])
    png = png if png else str(out / "fig_q09_summary.png")
    FS.write_live_page(png, Path("D:/analysis/con2phys/working/figure_iteration/q09_summary_live"), title="CON2PHYS Q9 results")
    print("OUT", out)


if __name__ == "__main__":
    main()
