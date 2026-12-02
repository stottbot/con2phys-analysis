"""Q12 results figure: information about variable C per trial segment, from the saved Q12 run (no recomputation).

Measure = mutual information (bits) between the true value of C and the decoder's guess on held-out trials, blocked held-out trials, all units of all
regions pooled per mouse. Three panels, one per way of measuring a segment:
  1. whole-segment firing rates, all regions pooled (the primary)
  2. fixed 300 ms windows (so the segments have equal length), all regions pooled
  3. whole-segment firing rates, each region on its own (groups = segments, per-region decoders averaged by the run)
Dot = one mouse (18), grey line joins a mouse across segments, black bar = mean over mice with the run's 95% bootstrap CI (groups tables, checked against the
per-mouse values). The dashed line is chance (0 bits).
Reads q12_segment_variable_c run 20261018_133828. Writes a new run folder with the figure. Run: python fig_q12_summary.py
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

SRC = Path("D:/analysis/con2phys/working/q12_segment_variable_c/20261018_133828")
CV, MEAS = "blocked", "mi_bits"
SEGS = [("pre", "before\nstimulus"), ("stim_outcome", "stimulus to\noutcome"), ("post", "after\noutcome")]
SEGCOL = {"pre": "#7f7f7f", "stim_outcome": "#9467bd", "post": "#17becf"}
PANELS = [("pooled_whole", "Mutual information (bits)\nwhole segment, all regions pooled"),
          ("pooled_window", "Mutual information (bits)\nfixed 300 ms window, all regions pooled"),
          ("per_area_whole", "Mutual information (bits)\nwhole segment, each region on its own")]


def main():
    pm = pd.read_csv(SRC / "per_mouse_all.csv")
    out = P.make_run_dir("working", "fig_q12_summary")
    fig, axs = plt.subplots(1, 3, figsize=(20, 8.5), layout="constrained")
    rng = np.random.default_rng(0)
    for ax, (variant, lab) in zip(axs, PANELS):
        d = pm[(pm.variant == variant) & (pm.cv == CV)]
        W = d.pivot(index="mouse", columns="group", values=MEAS)[[s for s, _ in SEGS]]
        g = pd.read_csv(SRC / f"groups_{MEAS}_{variant}_{CV}.csv").set_index("group")
        jit = rng.uniform(-0.08, 0.08, size=len(W))
        for i, (m, r) in enumerate(W.iterrows()):
            v = r.to_numpy(float)
            ok = np.isfinite(v)
            ax.plot((np.arange(1, 4) + jit[i])[ok], v[ok], color="0.75", lw=1.2, zorder=1)
        for k, (seg, _) in enumerate(SEGS, start=1):
            v = W[seg].to_numpy(float)
            ok = np.isfinite(v)
            assert int(ok.sum()) == int(g.loc[seg, "n_mice"]) and abs(np.nanmean(v) - float(g.loc[seg, "estimate"])) < 1e-6, (variant, seg)   # dots reproduce the saved estimate
            ax.scatter((k + jit)[ok], v[ok], s=90, color=SEGCOL[seg], edgecolor="black", linewidth=0.8, zorder=2)
            ax.plot([k + 0.25] * 2, [g.loc[seg, "lo"], g.loc[seg, "hi"]], color="black", lw=4, zorder=3)
            ax.plot([k + 0.17, k + 0.33], [g.loc[seg, "estimate"]] * 2, color="black", lw=4, zorder=3)
        ax.axhline(0.0, color="black", lw=1.5, ls="--", zorder=0)
        ax.set_xticks([1, 2, 3], [s[1] for s in SEGS], fontsize=FS.FONT + 2, fontweight="bold")
        ax.set_ylabel(lab, fontsize=FS.FONT + 2)
        ax.tick_params(axis="y", labelsize=FS.FONT)
        ax.set_xlim(0.6, 3.6)
        ax.spines[["top", "right"]].set_visible(False)
    png = FS.save_figure(fig, str(out / "fig_q12_summary"), [f"fig_q12_summary.py; source {SRC}; measure {MEAS}, cv {CV}",
                         "dot = one mouse (18), grey line joins a mouse, black bar = mean over mice with the run's 95% bootstrap CI; dashed line = chance (0 bits)"])
    png = png if png else str(out / "fig_q12_summary.png")
    FS.write_live_page(png, Path("D:/analysis/con2phys/working/figure_iteration/q12_summary_live"), title="CON2PHYS Q12 results")
    print("OUT", out)


if __name__ == "__main__":
    main()
