"""Q8 results figure: spike-LFP phase locking at 4-10 Hz per region, from the saved Q8 run (no recomputation).

Three panels, one measure each, for the run's primary setting (high 4-10 Hz power epochs only; reference = the strongest channel of the unit's own
region): pairwise phase consistency (PPC), phase-locking value (PLV), and the fraction of units significantly locked (Rayleigh p < alpha). Every mouse is
a dot, a grey line joins one mouse across regions, the black bar is the mean over mice with the run's 95% bootstrap CI (read from the groups tables and
checked against the per-mouse values).
Reads q08_phase_locking run 20261018_132204 (a run without the mains notch and LFP cleaning; mouse 2 is excluded for its LFP clock offset).
Writes a new run folder with the figure. Run: python fig_q08_summary.py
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

SRC = Path("D:/analysis/con2phys/working/q08_phase_locking/20261018_132204")
REF, VAR = "strongest_channel", "epochs_p75"
MEASURES = [("ppc", "pairwise phase consistency"), ("plv", "phase-locking value"), ("frac_sig", "fraction of units locked")]


def main():
    pm = pd.read_csv(SRC / "per_mouse_all.csv")
    pm = pm[(pm.reference == REF) & (pm.variant == VAR)]
    assert len(pm) > 0, (sorted(pd.read_csv(SRC / "per_mouse_all.csv").reference.unique()), sorted(pd.read_csv(SRC / "per_mouse_all.csv").variant.unique()))
    out = P.make_run_dir("working", "fig_q08_summary")
    fig, axs = plt.subplots(1, 3, figsize=(20, 8.5), layout="constrained")
    rng = np.random.default_rng(0)
    for ax, (col, lab) in zip(axs, MEASURES):
        W = pm.pivot(index="mouse", columns="group", values=col)
        g = pd.read_csv(SRC / f"groups_{col}_{REF}_{VAR}.csv").set_index("group")
        jit = rng.uniform(-0.08, 0.08, size=len(W))
        for i, (m, r) in enumerate(W.iterrows()):
            ax.plot(np.array([1, 2, 3]) + jit[i], r[[1, 2, 3]].to_numpy(float), color="0.75", lw=1.2, zorder=1)
        for reg in (1, 2, 3):
            v = W[reg].to_numpy(float)
            assert abs(np.nanmean(v) - float(g.loc[reg, "estimate"])) < 1e-9, (col, reg)          # the dots reproduce the saved estimate
            ax.scatter(reg + jit, v, s=90, color=FS.REGION_COLORS[reg], edgecolor="black", linewidth=0.8, zorder=2)
            ax.plot([reg + 0.25, reg + 0.25], [g.loc[reg, "lo"], g.loc[reg, "hi"]], color="black", lw=4, zorder=3)
            ax.plot([reg + 0.17, reg + 0.33], [g.loc[reg, "estimate"]] * 2, color="black", lw=4, zorder=3)
        ax.set_xticks([1, 2, 3], [f"{FS.REGION_WORD} {r}" for r in (1, 2, 3)], fontsize=FS.FONT + 2, fontweight="bold")
        ax.set_ylabel(lab, fontsize=FS.FONT + 2)
        ax.tick_params(axis="y", labelsize=FS.FONT)
        ax.set_xlim(0.6, 3.6)
        ax.spines[["top", "right"]].set_visible(False)
    png = FS.save_figure(fig, str(out / "fig_q08_summary"), [f"fig_q08_summary.py; source {SRC}; reference {REF}, variant {VAR} (epochs above the 75th percentile of 4-10 Hz power)",
                         "dot = one mouse (17 mice; mouse 2 excluded for its LFP clock offset), grey line joins a mouse, black bar = mean over mice and the run's 95% bootstrap CI"])
    png = png if png else str(out / "fig_q08_summary.png")
    FS.write_live_page(png, Path("D:/analysis/con2phys/working/figure_iteration/q08_summary_live"), title="CON2PHYS Q8 results")
    print("OUT", out, "| mice", pm.mouse.nunique())


if __name__ == "__main__":
    main()
