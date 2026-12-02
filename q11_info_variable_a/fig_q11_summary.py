"""Q11 results figure and a plain-words text image of how the measure is defined, from the saved Q11 run (no recomputation).

Figure, three panels (blocked held-out trials, the run's default), each showing mutual information (bits) between the true variable A and the decoder's
guess on held-out trials, minus shuffled guesses:
  1. best trial part chosen without the held-out trials, unit counts matched across regions within a mouse (14 mice; 4 have a region under 8 units)
  2. the same with all units (unmatched, 18 mice)
  3. matched mutual information by trial part (before stimulus, stimulus to outcome, after outcome): mean over mice and the run's 95% CI per region
Dot = one mouse, grey line joins a mouse, black bar = mean over mice with the run's 95% bootstrap CI (groups tables, checked against the per-mouse values).
Definition image: fig_q11_definition.png, text only. Reads q11_info_variable_a run 20261018_132554.
Writes a new run folder with the figure and the definition image. Run: python fig_q11_summary.py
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

SRC = Path("D:/analysis/con2phys/working/q11_info_variable_a/20261018_132554")
CV = "blocked"
MEAS = "mi_bits"
SEGS = [("pre", "before\nstimulus"), ("stim_outcome", "stimulus to\noutcome"), ("post", "after\noutcome")]

CARD = [
    "Q11: how we measured \"information about variable A\"",
    "",
    "1. For every trial, take each unit's firing rate in one part of the trial.",
    "    Parts: before the stimulus, stimulus to outcome, after the outcome.",
    "    Time between trials is never used.",
    "",
    "2. A linear decoder predicts variable A on each trial from the",
    "    population firing rates of one region.",
    "",
    "3. Cross-validation: the decoder is fitted on four fifths of the session",
    "    and tested on the held-out fifth (a block of consecutive trials),",
    "    five times, so every trial is held out once.",
    "",
    "4. Score = mutual information (bits) between the true A and the",
    "    decoder's guess on the held-out trials, minus what shuffled",
    "    guesses give (20 shuffles). 0 = chance. More bits = more information.",
    "",
    "5. The trial part with the best decoding is picked from the fitting",
    "    trials only, never the held-out trials.",
    "",
    "6. Within a mouse, every region gets the same number of units",
    "    (random subsets, 10 draws), so a region with more units has no",
    "    advantage. A mouse with a region under 8 units is left out (4 mice).",
    "",
    "Also computed: decoding accuracy (percent correct on A = 0 and A = 1",
    "trials, averaged), random instead of blocked held-out trials, and all units.",
]


def dots(ax, W, g, rng):
    jit = rng.uniform(-0.08, 0.08, size=len(W))
    for i, (m, r) in enumerate(W.iterrows()):
        v = r[[1, 2, 3]].to_numpy(float)
        ok = np.isfinite(v)
        ax.plot((np.array([1, 2, 3]) + jit[i])[ok], v[ok], color="0.75", lw=1.2, zorder=1)
    for reg in (1, 2, 3):
        v = W[reg].to_numpy(float)
        ok = np.isfinite(v)
        assert int(ok.sum()) == int(g.loc[reg, "n_mice"]) and abs(np.nanmean(v) - float(g.loc[reg, "estimate"])) < 1e-6, reg   # the dots reproduce the saved estimate
        ax.scatter((reg + jit)[ok], v[ok], s=90, color=FS.REGION_COLORS[reg], edgecolor="black", linewidth=0.8, zorder=2)
        ax.plot([reg + 0.25] * 2, [g.loc[reg, "lo"], g.loc[reg, "hi"]], color="black", lw=4, zorder=3)
        ax.plot([reg + 0.17, reg + 0.33], [g.loc[reg, "estimate"]] * 2, color="black", lw=4, zorder=3)
    ax.set_xticks([1, 2, 3], [f"{FS.REGION_WORD} {r}" for r in (1, 2, 3)], fontsize=FS.FONT + 2, fontweight="bold")
    ax.set_xlim(0.6, 3.6)


def main():
    pm = pd.read_csv(SRC / "per_mouse_all.csv")
    out = P.make_run_dir("working", "fig_q11_summary")
    fig, axs = plt.subplots(1, 3, figsize=(20, 8.5), layout="constrained")
    rng = np.random.default_rng(0)
    for ax, variant, lab in ((axs[0], "matched", "Mutual information (bits), best trial part\nsame number of units per region (0 = chance)"),
                             (axs[1], "unmatched", "Mutual information (bits), best trial part\nall units (0 = chance)")):
        d = pm[(pm.variant == variant) & (pm.cv == CV) & (pm.segment == "best_nested")]
        W = d.pivot(index="mouse", columns="group", values=MEAS).reindex(range(1, 19))
        g = pd.read_csv(SRC / f"groups_{MEAS}_best_nested_{CV}_{variant}.csv").set_index("group")
        dots(ax, W, g, rng)
        ax.set_ylabel(lab, fontsize=FS.FONT + 2)
    ax = axs[2]
    for reg, off in ((1, -0.18), (2, 0.0), (3, 0.18)):
        est, lo, hi = [], [], []
        for seg, _ in SEGS:
            g = pd.read_csv(SRC / f"groups_{MEAS}_{seg}_{CV}_matched.csv").set_index("group")
            est.append(g.loc[reg, "estimate"]); lo.append(g.loc[reg, "lo"]); hi.append(g.loc[reg, "hi"])
            v = pm[(pm.variant == "matched") & (pm.cv == CV) & (pm.segment == seg) & (pm.group == reg)][MEAS].to_numpy(float)
            x0 = SEGS.index((seg, _)) + 1 + off
            ax.scatter(np.full(len(v), x0) + rng.uniform(-0.04, 0.04, len(v)), v, s=40, color=FS.REGION_COLORS[reg], edgecolor="black", linewidth=0.5, alpha=0.6, zorder=1)
        x = np.arange(1, 4) + off
        for xi, e, l, h in zip(x, est, lo, hi):
            ax.plot([xi + 0.07] * 2, [l, h], color=FS.REGION_COLORS[reg], lw=4, zorder=3)
        ax.plot(x + 0.07, est, "-o", color=FS.REGION_COLORS[reg], lw=3, ms=11, markeredgecolor="black", zorder=4, label=f"{FS.REGION_WORD} {reg}")
    ax.set_xticks([1, 2, 3], [s[1] for s in SEGS], fontsize=FS.FONT + 2, fontweight="bold")
    ax.set_ylabel("Mutual information (bits) by trial part\nsame number of units per region (0 = chance)", fontsize=FS.FONT + 2)
    ax.legend(prop={"size": FS.FONT + 2, "weight": "bold"}, frameon=False, loc="upper left")
    for a in axs:
        a.axhline(0.0, color="black", lw=1.5, ls="--", zorder=0)
        a.tick_params(axis="y", labelsize=FS.FONT)
        a.spines[["top", "right"]].set_visible(False)
    png = FS.save_figure(fig, str(out / "fig_q11_summary"), [f"fig_q11_summary.py; source {SRC}; cv {CV}",
                         "dot = one mouse, black bar = mean over mice with the run's 95% bootstrap CI; dashed line = chance; panel 3 small dots = mice, large = mean over mice"])
    png = png if png else str(out / "fig_q11_summary.png")
    FS.write_live_page(png, Path("D:/analysis/con2phys/working/figure_iteration/q11_summary_live"), title="CON2PHYS Q11 results")
    # the definition image (text only)
    f2 = plt.figure(figsize=(14, 11))
    f2.text(0.04, 0.95, CARD[0], fontsize=30, fontweight="bold", va="top")
    f2.text(0.04, 0.86, "\n".join(CARD[2:]), fontsize=22, va="top", linespacing=1.35)
    card = out / "fig_q11_definition.png"
    f2.savefig(card, dpi=110)
    Path(str(card) + ".provenance.txt").write_text(f"fig_q11_summary.py; text image describing q11_info_variable_a.py and trial_common.py as run in {SRC}\n", encoding="utf-8")
    print("OUT", out)
    print("CARD", card)


if __name__ == "__main__":
    main()
