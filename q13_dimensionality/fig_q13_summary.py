"""Q13 results figure: dimensionality of neural activity per Region (stimulus to outcome), from the saved Q13 run (no recomputation).

Four panels, all with the same number of units per Region within a mouse (14 mice; 4 have a Region under 8 units):
  1. participation ratio of the raw spike-count covariance (the primary measure)
  2. participation ratio after z-scoring each unit
  3. number of principal components needed for 80% of the variance
  4. number of factors chosen by factor analysis
Dot = one mouse, grey line joins a mouse, black bar = mean over mice with the run's 95% bootstrap CI (groups tables, checked against the per-mouse values).
Reads q13_dimensionality run 20261018_140017.
Run: python fig_q13_summary.py
"""
import glob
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

SRC = Path("D:/analysis/con2phys/working/q13_dimensionality/20261018_140017")
VAR = "matched"
PANELS = [("pr_raw", "Participation ratio\nraw spike counts"),
          ("pr_zscored", "Participation ratio\neach unit z-scored"),
          ("pcs_to_frac", "Principal components\nfor 80% of the variance"),
          ("fa_dim", "Number of factors\n(factor analysis)")]


def main():
    pm = pd.read_csv(sorted(glob.glob(str(SRC / "per_mouse*.csv")))[0])
    out = P.make_run_dir("working", "fig_q13_summary")
    fig, axs = plt.subplots(1, 4, figsize=(22, 8.5), layout="constrained")
    rng = np.random.default_rng(0)
    for ax, (meas, lab) in zip(axs, PANELS):
        W = pm[pm.variant == VAR].pivot(index="mouse", columns="group", values=meas).reindex(range(1, 19))
        g = pd.read_csv(SRC / f"groups_{meas}_{VAR}.csv").set_index("group")
        jit = rng.uniform(-0.08, 0.08, size=len(W))
        for i, (m, r) in enumerate(W.iterrows()):
            v = r[[1, 2, 3]].to_numpy(float)
            ok = np.isfinite(v)
            ax.plot((np.array([1, 2, 3]) + jit[i])[ok], v[ok], color="0.75", lw=1.2, zorder=1)
        for reg in (1, 2, 3):
            v = W[reg].to_numpy(float)
            ok = np.isfinite(v)
            assert int(ok.sum()) == int(g.loc[reg, "n_mice"]) and abs(np.nanmean(v) - float(g.loc[reg, "estimate"])) < 1e-6, (meas, reg)   # dots reproduce the saved estimate
            ax.scatter((reg + jit)[ok], v[ok], s=90, color=FS.REGION_COLORS[reg], edgecolor="black", linewidth=0.8, zorder=2)
            ax.plot([reg + 0.25] * 2, [g.loc[reg, "lo"], g.loc[reg, "hi"]], color="black", lw=4, zorder=3)
            ax.plot([reg + 0.17, reg + 0.33], [g.loc[reg, "estimate"]] * 2, color="black", lw=4, zorder=3)
        ax.set_xticks([1, 2, 3], [f"{FS.REGION_WORD} {r}" for r in (1, 2, 3)], fontsize=FS.FONT + 2, fontweight="bold")
        ax.set_xlim(0.6, 3.6)
        ax.set_ylabel(lab, fontsize=FS.FONT + 2)
        ax.tick_params(axis="y", labelsize=FS.FONT)
        ax.spines[["top", "right"]].set_visible(False)
    png = FS.save_figure(fig, str(out / "fig_q13_summary"), [f"fig_q13_summary.py; source {SRC}; variant {VAR}",
                         "dot = one mouse (14 with matched units), grey line joins a mouse, black bar = mean over mice with the run's 95% bootstrap CI"])
    png = png if png else str(out / "fig_q13_summary.png")
    FS.write_live_page(png, Path("D:/analysis/con2phys/working/figure_iteration/q13_summary_live"), title="CON2PHYS Q13 results")
    print("OUT", out)


if __name__ == "__main__":
    main()
