"""Figure for q03_flip_spectra.py (Q3): event/control log10 power ratio vs frequency on four Region 3 channels, plus the narrowness index per mouse.

Top row: one panel per channel type (detector, flip depth = depth where the event-triggered LFP changes sign, max negative, top channel);
thin line per mouse, bold line = mean over mice, 140-200 Hz shaded.
Bottom: narrowness index per mouse for the four channels (dots; grey line joins a mouse), black square and bar = mean and 95% CI over mice, read from
groups_narrowness.csv of the run (never recomputed here). The figure is saved with a provenance file beside it.
Usage: python fig_q03_flip_spectra.py [run_dir]   (default: newest run of q03_flip_spectra)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_figstyle as FS  # noqa: E402

CHAN_TYPES = ("detector", "flip", "max_negative", "superficial")
TITLES = {"detector": "Detector channel", "flip": "Flip depth", "max_negative": "Max negative", "superficial": "Superficial"}
COLOR = FS.REGION_COLORS[3]


def main(run_dir=None):
    root = Path("D:/analysis/con2phys/working/q03_flip_spectra")
    run_dir = Path(run_dir) if run_dir else sorted(p for p in root.iterdir() if p.is_dir())[-1]
    sp = np.load(run_dir / "event_over_control_spectrum.npz")
    f = sp["freq"]
    pm = pd.read_csv(run_dir / "per_mouse.csv")
    gt = pd.read_csv(run_dir / "groups_narrowness.csv").set_index("group")
    mice = sorted(pm["mouse"].unique())
    FS.apply_style()
    fig = plt.figure(figsize=(26, 12))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.9], hspace=0.45, wspace=0.25)
    # shared y range from all spectra (every line visible)
    allv = np.concatenate([sp[k] for k in sp.files if k != "freq"])
    pad = FS.PAD_FRAC * (allv.max() - allv.min())
    ylim = (allv.min() - pad, allv.max() + pad)
    for i, ct in enumerate(CHAN_TYPES):
        ax = fig.add_subplot(gs[0, i])
        ax.axvspan(140, 200, color="#dddddd", zorder=0)
        ax.axhline(0, color="black", lw=1)
        stack = []
        for mo in mice:
            k = f"m{mo}_{ct}"
            if k in sp.files:
                ax.plot(f, sp[k], color=COLOR, lw=0.9, alpha=0.55, ls="--" if mo == 2 else "-")
                stack.append(sp[k])
        if stack:
            ax.plot(f, np.mean(stack, axis=0), color="black", lw=3.5)
        ax.set_xlim(0, 250)
        ax.set_ylim(*ylim)
        ax.set_title(f"{TITLES[ct]} (n={len(stack)})")
        ax.set_xlabel("Frequency (Hz)")
        if i == 0:
            ax.set_ylabel("log10 event / control power")
    # narrowness per mouse
    ax = fig.add_subplot(gs[1, :])
    wide = pm.pivot_table(index="mouse", columns="chan_type", values="narrowness")
    xs = np.arange(len(CHAN_TYPES))
    vals = [wide[ct].to_numpy() for ct in CHAN_TYPES]
    rng = np.random.default_rng(0)
    jx = xs[None, :] + rng.uniform(-FS.JITTER, FS.JITTER, (len(wide.index), len(CHAN_TYPES)))   # one jitter per dot, shared by the dot and its joining line
    for r, mo in enumerate(wide.index):
        ax.plot(jx[r], [wide.loc[mo, ct] for ct in CHAN_TYPES], color=FS.LINK_COLOR, lw=1, zorder=1)
    for j, ct in enumerate(CHAN_TYPES):
        v = wide[ct].to_numpy()
        ax.scatter(jx[:, j], v, s=FS.DOT_SIZE, color=COLOR, alpha=FS.DOT_ALPHA, zorder=2)
        g = gt.loc[ct]
        ax.errorbar(xs[j] + 0.28, g["estimate"], yerr=[[g["estimate"] - g["lo"]], [g["hi"] - g["estimate"]]], fmt="s", color="black",
                    ms=FS.SUMMARY_MARKER_SIZE, lw=FS.SUMMARY_BAR_WIDTH, capsize=0, zorder=3)
    ax.axhline(0, color="black", lw=1)
    lo = min(np.nanmin(np.concatenate(vals)), gt.loc[list(CHAN_TYPES), "lo"].min())
    hi = max(np.nanmax(np.concatenate(vals)), gt.loc[list(CHAN_TYPES), "hi"].max())
    p = FS.PAD_FRAC * (hi - lo)
    ax.set_ylim(lo - p, hi + p)
    ax.set_xlim(-0.5, len(CHAN_TYPES) - 0.4)
    ax.set_xticks(xs)
    ax.set_xticklabels([TITLES[c] for c in CHAN_TYPES])
    ax.set_ylabel("Narrowness (140-200 minus flanks)")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.95, bottom=0.07)
    out = run_dir / "fig_q03_flip_spectra"
    prov = [f"script: fig_q03_flip_spectra.py", f"run: {run_dir}", "data: event_over_control_spectrum.npz, per_mouse.csv, groups_narrowness.csv",
            "Region 3 only. Thin line = one mouse (mouse 2 dashed: noisy, flagged); bold black = mean over mice; grey band = 140-200 Hz.",
            "Bottom: narrowness = mean log10 ratio 140-200 Hz minus mean of 100-130 and 210-245 Hz; dots = mice, grey lines join a mouse; "
            "black square and bar = mean and 95% percentile bootstrap CI over mice (groups_narrowness.csv).",
            "LFP source per mouse: see per_mouse.csv column lfp_source (notched where a mains line was found)."]
    png = FS.save_figure(fig, out, prov)
    FS.write_live_page(png, FS.SCRATCHPAD_LIVE_DIR, warnings=[], title=FS.SCRATCHPAD_TITLE)
    print(png)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
