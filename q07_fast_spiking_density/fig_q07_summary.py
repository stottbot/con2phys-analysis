"""Q7 results figure: trough-to-peak distribution per region with its cut (left) and the percentage of narrow-spiking units per mouse (right).

Reads the saved Q7 unit table (run 20261018_131747; waveforms are not recomputed); the 42 positive-going units are left out. The cut is taken from
q07_answer_table.CUTS_MS. Right panel: every mouse is a dot, a grey line joins one mouse across regions, the black bar is the mean over the 18 mice
with a 95% bootstrap CI over mice (10,000 resamples, seed 0). The means and CIs are asserted against the Q7 rows in questionnaire_answers.json.
Writes a new run folder with the figure. Run: python fig_q07_summary.py
"""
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
import q07_answer_table as QA  # noqa: E402

N_BOOT, SEED = 10000, 0


def main():
    U = pd.read_csv(QA.UT)
    D = U[~U.inverted.astype(bool)]
    cuts = QA.CUTS_MS
    W = QA.per_mouse(D, cuts) * 100.0
    saved = json.loads(QA.ANS.read_text(encoding="utf-8"))["questions"]["7"]["rows"]
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, 18, size=(N_BOOT, 18))
    out = P.make_run_dir("working", "fig_q07_summary")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8.5), gridspec_kw={"width_ratios": [1.25, 1]}, layout="constrained")
    # left: histogram of trough-to-peak time per Region, outlines only, with the Region's cut
    bins = np.arange(0.05, 1.2001, 0.025)
    for reg in (1, 2, 3):
        x = D[D.area == reg].t2p_ms.to_numpy()
        h, _ = np.histogram(x, bins=bins)
        ax1.stairs(h / len(x) * 100.0, bins, color=FS.REGION_COLORS[reg], lw=4, label=f"{FS.REGION_WORD} {reg} (n = {len(x)} units)")
        ax1.axvline(cuts[reg], color=FS.REGION_COLORS[reg], lw=3, ls="--")
    ax1.set_xlabel("trough-to-peak time (ms)", fontsize=FS.FONT + 2)
    ax1.set_ylabel("% of the Region's units per 0.025 ms bin", fontsize=FS.FONT + 2)
    ax1.legend(fontsize=FS.FONT, frameon=False, prop={"weight": "bold", "size": FS.FONT})
    # right: narrow percentage per mouse
    jit = rng.uniform(-0.08, 0.08, size=len(W))
    for i, (m, r) in enumerate(W.iterrows()):
        ax2.plot(np.array([1, 2, 3]) + jit[i], r[[1, 2, 3]].to_numpy(float), color="0.75", lw=1.2, zorder=1)
    for k, reg in enumerate((1, 2, 3)):
        v = W[reg].to_numpy(float)
        lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
        assert f"{v.mean():.1f}" == saved[k][0] and f"{lo:.1f} to {hi:.1f}" == saved[k][1], (reg, v.mean(), lo, hi, saved[k])      # the figure reproduces the answer's table
        ax2.scatter(reg + jit, v, s=90, color=FS.REGION_COLORS[reg], edgecolor="black", linewidth=0.8, zorder=2)
        ax2.plot([reg + 0.25, reg + 0.25], [lo, hi], color="black", lw=4, zorder=3)
        ax2.plot([reg + 0.17, reg + 0.33], [v.mean()] * 2, color="black", lw=4, zorder=3)
    ax2.set_xticks([1, 2, 3], [f"{FS.REGION_WORD} {r}\ncut {cuts[r]:.2f} ms" for r in (1, 2, 3)], fontsize=FS.FONT + 1, fontweight="bold")
    ax2.set_ylabel("narrow-spiking units (%)", fontsize=FS.FONT + 2)
    ax2.set_xlim(0.6, 3.6)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=FS.FONT)
        ax.spines[["top", "right"]].set_visible(False)
    png = FS.save_figure(fig, str(out / "fig_q07_summary"), [f"fig_q07_summary.py; source {QA.UT}; cuts {cuts}; {len(D)} of {len(U)} units (positive-going units left out)",
                         "left: histogram outlines, dashed = the Region's cut; right: dot = one mouse (18), grey line joins a mouse, black bar = mean over mice and 95% bootstrap CI over mice; matches the Q7 rows in questionnaire_answers.json"])
    png = png if png else str(out / "fig_q07_summary.png")
    FS.write_live_page(png, Path("D:/analysis/con2phys/working/figure_iteration/q07_summary_live"), title="CON2PHYS Q7 results")
    print("OUT", out)


if __name__ == "__main__":
    main()
