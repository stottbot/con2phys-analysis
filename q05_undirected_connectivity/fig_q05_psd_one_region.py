"""fig_q05_psd_one_region.py

Plots one region's power spectra in a large panel (supports Q5): one rainbow line per mouse (18 mice, same colours as fig_q05_psd.py), no average. Default region 3.
Same data and treatment as fig_q05_psd.py: power x f^2 (1/f^2 normalised, Catanese et al. 2016), cleaned region signals of the Q5 wPLI run, bins within 2 Hz of a
mouse's own mains notch not drawn.
Run: python fig_q05_psd_one_region.py [--region 3]
"""
import argparse
import datetime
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", type=int, default=3)
    ap.add_argument("--run", default=None)
    a = ap.parse_args()
    r = a.region
    run = Path(a.run) if a.run else sorted((Path("D:/analysis/con2phys/working") / "q05_psd").iterdir())[-1]
    files = sorted(run.glob("mouse_??.npz"))
    assert len(files) == 18, f"{len(files)} mice in {run}"
    FS.apply_style()
    f = np.load(files[0])["freq"]
    sel = (f >= 1) & (f <= 100)
    fx = f[sel]
    mains = pd.read_csv("D:/analysis/con2phys/working/lfp_notched_v1/mains_table.csv").set_index("mouse")
    cmap = plt.get_cmap("rainbow")
    fig, ax = plt.subplots(figsize=(12.5, 8.6))
    for k, fn in enumerate(files):
        z = np.load(fn)
        mo = int(fn.stem.split("_")[1])
        masked = np.zeros(len(fx), dtype=bool)
        if int(mains.loc[mo, "mains_hz"]):
            for h in str(mains.loc[mo, "notched_hz"]).split(","):
                masked |= np.abs(fx - float(h)) <= 2.0
        v = np.log10(z[f"psd_region{r}"][sel] * fx ** 2)
        v[masked] = np.nan
        ok = ~np.isnan(v)
        v = np.where(np.isnan(v) & (fx > fx[ok].min()) & (fx < fx[ok].max()), np.interp(fx, fx[ok], v[ok]), v)      # never extrapolated past the first or last good bin
        ax.plot(fx, 10 ** v, color=cmap(k / 17.0), lw=2.0)
    ax.set_yscale("log")
    ax.set_xlim(1, 100)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("power × f² (1/f² normalised)")
    ax.set_title(f"{FS.REGION_WORD} {r}")
    fig.subplots_adjust(left=0.10, right=0.86, top=0.93, bottom=0.11)
    cax = fig.add_axes([0.90, 0.11, 0.022, 0.82])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(1, 18)), cax=cax, ticks=[1, 6, 12, 18])
    cb.set_label("mouse")
    cb.ax.tick_params(labelsize=FS.FONT)
    out = Path(P.make_run_dir("working", "figure_iteration_q05_psd"))
    prov = ["script: fig_q05_psd_one_region.py (style: con2phys_figstyle.py)", f"made: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}", f"source: {run} (q05_psd.py, 18 mice)",
            f"Region {r}: one line per mouse (18), rainbow colour = mouse number (1 violet to 18 red), no average; power x f^2 (1/f^2 normalisation, Catanese et al. 2016); mains-notch bins (within 2 Hz of the notch) are not data: the line is bridged across them by linear interpolation in log power (display only, not extrapolated past the ends)"]
    png = FS.save_figure(fig, out / f"q05_psd_region{r}_large", prov)
    FS.write_live_page(png, FS.SCRATCHPAD_LIVE_DIR, [], title=FS.SCRATCHPAD_TITLE)
    print("OUT", out)


if __name__ == "__main__":
    main()
