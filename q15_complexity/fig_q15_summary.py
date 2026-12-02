"""Q15 results figure: complexity of the neural signal per Region (stimulus to trial end), from the saved Q15 run (no recomputation).

Four panels, equal-length 0.5 s windows (the run's primary):
  1. normalised Lempel-Ziv complexity of the LFP
  2. permutation entropy of the LFP
  3. spectral entropy of the LFP (1 to 100 Hz)
  4. normalised Lempel-Ziv complexity of the spiking, units matched across Regions within a mouse
The LFP panels have 17 mice (mouse 2's LFP is offset from the spikes and is left out); the spiking panel has 18.
Dot = one mouse, grey line joins a mouse, black bar = mean over mice with the run's 95% bootstrap CI (groups tables, checked against the per-mouse values).
Reads q15_complexity run 20261018_145331.
Run: python fig_q15_summary.py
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

SRC = Path("D:/analysis/con2phys/working/q15_complexity/20261018_145331")
PANELS = [("lz_norm", "lz_norm", "Lempel-Ziv complexity\nof the LFP"),
          ("perm_ent", "perm_ent", "Permutation entropy\nof the LFP"),
          ("spec_ent", "spec_ent", "Spectral entropy\nof the LFP"),
          ("lz_spike_matched", "lz_spike_matched", "Lempel-Ziv complexity of the\nspiking, same units per region")]


def main():
    pm = pd.read_csv(sorted(glob.glob(str(SRC / "per_mouse*.csv")))[0])
    out = P.make_run_dir("working", "fig_q15_summary")
    fig, axs = plt.subplots(1, 4, figsize=(22, 8.5), layout="constrained")
    rng = np.random.default_rng(0)
    for ax, (col, gname, lab) in zip(axs, PANELS):
        W = pm.pivot(index="mouse", columns="group", values=col).reindex(range(1, 19))
        g = pd.read_csv(SRC / f"groups_{gname}.csv").set_index("group")
        jit = rng.uniform(-0.08, 0.08, size=len(W))
        for i, (m, r) in enumerate(W.iterrows()):
            v = r[[1, 2, 3]].to_numpy(float)
            ok = np.isfinite(v)
            ax.plot((np.array([1, 2, 3]) + jit[i])[ok], v[ok], color="0.75", lw=1.2, zorder=1)
        for reg in (1, 2, 3):
            v = W[reg].to_numpy(float)
            ok = np.isfinite(v)
            assert int(ok.sum()) == int(g.loc[reg, "n_mice"]) and abs(np.nanmean(v) - float(g.loc[reg, "estimate"])) < 1e-6, (col, reg)   # dots reproduce the saved estimate
            ax.scatter((reg + jit)[ok], v[ok], s=90, color=FS.REGION_COLORS[reg], edgecolor="black", linewidth=0.8, zorder=2)
            ax.plot([reg + 0.25] * 2, [g.loc[reg, "lo"], g.loc[reg, "hi"]], color="black", lw=4, zorder=3)
            ax.plot([reg + 0.17, reg + 0.33], [g.loc[reg, "estimate"]] * 2, color="black", lw=4, zorder=3)
        ax.set_xticks([1, 2, 3], [f"{FS.REGION_WORD} {r}" for r in (1, 2, 3)], fontsize=FS.FONT + 2, fontweight="bold")
        ax.set_xlim(0.6, 3.6)
        ax.set_ylabel(lab, fontsize=FS.FONT + 2)
        ax.tick_params(axis="y", labelsize=FS.FONT)
        ax.spines[["top", "right"]].set_visible(False)
    png = FS.save_figure(fig, str(out / "fig_q15_summary"), [f"fig_q15_summary.py; source {SRC}",
                         "dot = one mouse, grey line joins a mouse, black bar = mean over mice with the run's 95% bootstrap CI; LFP panels 17 mice, spiking panel 18"])
    png = png if png else str(out / "fig_q15_summary.png")
    FS.write_live_page(png, Path("D:/analysis/con2phys/working/figure_iteration/q15_summary_live"), title="CON2PHYS Q15 results")
    print("OUT", out)


if __name__ == "__main__":
    main()
