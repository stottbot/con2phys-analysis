"""Q10 results figure: intrinsic timescale per region, from the saved Q10 run (no recomputation).

Three panels, every mouse a dot (a mouse with no valid fit has no dot), grey line joins one mouse across regions where it has values, black bar = mean
over mice with the run's 95% bootstrap CI (read from the groups tables, checked against the per-mouse values):
  1. per-unit autocorrelogram exponential fit, pre-stimulus baseline: median tau over a mouse's valid units (ms)
  2. the same, inter-trial-interval baseline (the sensitivity)
  3. across-trial spike-count autocorrelation of the pre-stimulus baseline (method B); valid in few mice for Region 2
Lower tau = shorter timescale (the question asks for the shortest).
Reads q10_intrinsic_timescale run 20261018_131821 (default window, lag and fit-validity thresholds of the script).
Writes a new run folder with the figure. Run: python fig_q10_summary.py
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

SRC = Path("D:/analysis/con2phys/working/q10_intrinsic_timescale/20261018_131821")
PANELS = [("tau_ms_median_valid", "prestim", "tau_ms_median_valid_prestim", "Unit autocorrelation fit tau (ms)\npre-stimulus baseline"),
          ("tau_ms_median_valid", "iti", "tau_ms_median_valid_iti", "Unit autocorrelation fit tau (ms)\ninter-trial baseline"),
          ("tau_ms_B", "prestim", "tau_ms_B_prestim", "Across-trial count autocorrelation tau (ms)\npre-stimulus baseline")]


def main():
    pm = pd.read_csv(SRC / "per_mouse_all.csv")
    out = P.make_run_dir("working", "fig_q10_summary")
    fig, axs = plt.subplots(1, 3, figsize=(20, 8.5), layout="constrained")
    rng = np.random.default_rng(0)
    for ax, (col, base, gname, lab) in zip(axs, PANELS):
        d = pm[pm.baseline == base]
        W = d.pivot(index="mouse", columns="group", values=col)
        g = pd.read_csv(SRC / f"groups_{gname}.csv").set_index("group")
        jit = rng.uniform(-0.08, 0.08, size=len(W))
        for i, (m, r) in enumerate(W.iterrows()):
            v = r[[1, 2, 3]].to_numpy(float)
            ok = np.isfinite(v)
            ax.plot((np.array([1, 2, 3]) + jit[i])[ok], v[ok], color="0.75", lw=1.2, zorder=1)
        for reg in (1, 2, 3):
            v = W[reg].to_numpy(float)
            ok = np.isfinite(v)
            assert int(ok.sum()) == int(g.loc[reg, "n_mice"]), (gname, reg)
            assert abs(np.nanmean(v) - float(g.loc[reg, "estimate"])) < 1e-6, (gname, reg)        # the dots reproduce the saved estimate
            ax.scatter((reg + jit)[ok], v[ok], s=90, color=FS.REGION_COLORS[reg], edgecolor="black", linewidth=0.8, zorder=2)
            ax.plot([reg + 0.25, reg + 0.25], [g.loc[reg, "lo"], g.loc[reg, "hi"]], color="black", lw=4, zorder=3)
            ax.plot([reg + 0.17, reg + 0.33], [g.loc[reg, "estimate"]] * 2, color="black", lw=4, zorder=3)
        ax.set_xticks([1, 2, 3], [f"{FS.REGION_WORD} {r}" for r in (1, 2, 3)], fontsize=FS.FONT + 2, fontweight="bold")
        ax.set_ylabel(lab, fontsize=FS.FONT + 2)
        ax.tick_params(axis="y", labelsize=FS.FONT)
        ax.set_xlim(0.6, 3.6)
        ax.spines[["top", "right"]].set_visible(False)
    png = FS.save_figure(fig, str(out / "fig_q10_summary"), [f"fig_q10_summary.py; source {SRC}; panels {[p[2] for p in PANELS]}",
                         "dot = one mouse, grey line joins a mouse, black bar = mean over mice with the run's 95% bootstrap CI; a mouse without a valid fit has no dot"])
    png = png if png else str(out / "fig_q10_summary.png")
    FS.write_live_page(png, Path("D:/analysis/con2phys/working/figure_iteration/q10_summary_live"), title="CON2PHYS Q10 results")
    print("OUT", out)


if __name__ == "__main__":
    main()
