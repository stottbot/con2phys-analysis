"""fig_q05_psd.py

Plots the power spectra of the three regions, 1-100 Hz, in the van der Meer lab's style (supports Q5): power is multiplied by f^2 (1/f^2 normalisation), so a
pure 1/f^2 background is flat and bands with extra power stand out (Catanese, Carmichael and van der Meer 2016, Fig. 3A).
Reads the cleaned region signals of the Q5 wPLI run (outlier-power channels dropped and the rest averaged, mains notched, artifact windows left out) from the
q05_psd.py run folder. Draws one line per mouse (all 18) in a shared log y axis, one panel per region. Bins within 2 Hz of a mouse's own mains notch are not
drawn for that mouse. Writes the figure files and a provenance text into a new run folder.
Run: python fig_q05_psd.py [--run <q05_psd run folder>]
"""
import argparse
import datetime
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_figstyle as FS  # noqa: E402
import con2phys_paths as P  # noqa: E402

DEFAULT_RUN = None          # newest folder of working/q05_psd
N_BOOT, SEED = 10000, 0


def newest(stage):
    root = Path("D:/analysis/con2phys/working") / stage
    return sorted(root.iterdir())[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    a = ap.parse_args()
    run = Path(a.run) if a.run else newest("q05_psd")
    files = sorted(run.glob("mouse_??.npz"))
    assert len(files) == 18, f"{len(files)} mice in {run}"
    FS.apply_style()
    first = np.load(files[0])
    f = first["freq"]
    sel = (f >= 1) & (f <= 100)
    fx = f[sel]
    import pandas as pd
    mains = pd.read_csv("D:/analysis/con2phys/working/lfp_notched_v1/mains_table.csv").set_index("mouse")
    Y = {r: [] for r in (1, 2, 3)}
    for fn in files:
        z = np.load(fn)
        assert np.allclose(z["freq"], f)
        mo = int(fn.stem.split("_")[1])
        masked = np.zeros(len(fx), dtype=bool)
        if int(mains.loc[mo, "mains_hz"]):
            for h in str(mains.loc[mo, "notched_hz"]).split(","):
                masked |= np.abs(fx - float(h)) <= 2.0
        for r in (1, 2, 3):
            v = np.log10(z[f"psd_region{r}"][sel] * fx ** 2)
            v[masked] = np.nan
            ok = ~np.isnan(v)
            v = np.where(np.isnan(v) & (fx > fx[ok].min()) & (fx < fx[ok].max()), np.interp(fx, fx[ok], v[ok]), v)
            Y[r].append(v)
    fig, axes = plt.subplots(3, 1, figsize=(12.5, 13.5), sharex=True, sharey=True)
    cmap = plt.get_cmap("rainbow")
    cols = [cmap(k / 17.0) for k in range(18)]
    stats = {}
    for ax, r in zip(axes, (1, 2, 3)):
        L = np.vstack(Y[r])                      # mice x freq, log10(f^2 PSD); NaN bins (the notch's dip) are simply not drawn, never zero-filled
        for k in range(L.shape[0]):
            ax.plot(fx, 10 ** L[k], color=cols[k], lw=1.6, zorder=2)
        ax.set_yscale("log")
        ax.set_xlim(1, 100)
        ax.set_title(f"{FS.REGION_WORD} {r}")
        stats[r] = (float(np.nanmin(10 ** L)), float(np.nanmax(10 ** L)))
    axes[1].set_ylabel("power × f² (1/f² normalised)")
    axes[2].set_xlabel("frequency (Hz)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(1, 18))
    fig.subplots_adjust(left=0.12, right=0.88, top=0.96, bottom=0.07, hspace=0.22)
    cax = fig.add_axes([0.915, 0.07, 0.014, 0.89])
    cb = fig.colorbar(sm, cax=cax, orientation="vertical", ticks=[1, 6, 12, 18])
    cb.set_label("mouse (same colour in every panel)")
    cb.ax.tick_params(labelsize=FS.FONT)
    out = Path(P.make_run_dir("working", "figure_iteration_q05_psd"))
    prov = ["script: fig_q05_psd.py (style: con2phys_figstyle.py)", f"made: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}", f"source: {run} (q05_psd.py, 18 mice)",
            "PSD = mean over kept 2 s Hann windows (50% overlap) of one-sided power of the region signal (mean of channels without outlier 1-100 Hz power, mains notched); "
            "windows with outlier broadband power in either region left out; multiplied by f^2 (the 1/f^2 normalisation of Catanese et al. 2016)",
            "one line per mouse (18), rainbow colour = mouse number 1 (red end is mouse 18, violet end is mouse 1: matplotlib 'rainbow' runs violet to red), no average; "
            "bins within 2 Hz of a mouse's own mains notch are not drawn for that mouse; shared log y axis",
            f"range of f^2 PSD per region (min, max over mice and bins): {stats}"]
    png = FS.save_figure(fig, out / "q05_psd_f2_normalised_by_mouse", prov)
    FS.write_live_page(png, FS.SCRATCHPAD_LIVE_DIR, [], title=FS.SCRATCHPAD_TITLE)
    print("OUT", out)


if __name__ == "__main__":
    main()
