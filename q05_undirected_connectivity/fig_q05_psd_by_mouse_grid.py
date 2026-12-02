"""fig_q05_psd_by_mouse_grid.py

Draws one small panel per trace (18 mice x 3 regions = 54 panels), tightly packed like MATLAB's subtightplot (supports Q5). The panels have no axis labels;
the provenance text carries the key (6 rows x 9 columns, three regions of two rows each, mice 1-9 and 10-18).
Same data as fig_q05_psd.py: power x f^2 (1/f^2 normalised, as in Catanese et al. 2016), cleaned region signals of the Q5 wPLI run, bins within 2 Hz of a mouse's
own mains notch not drawn. All panels share one log y range (so heights compare across the whole grid) and one x range 1-100 Hz.
Run: python fig_q05_psd_by_mouse_grid.py [--run <q05_psd run folder>]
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
    ap.add_argument("--run", default=None)
    a = ap.parse_args()
    run = Path(a.run) if a.run else sorted((Path("D:/analysis/con2phys/working") / "q05_psd").iterdir())[-1]
    files = sorted(run.glob("mouse_??.npz"))
    assert len(files) == 18, f"{len(files)} mice in {run}"
    FS.apply_style()
    f = np.load(files[0])["freq"]
    sel = (f >= 1) & (f <= 100)
    fx = f[sel]
    mains = pd.read_csv("D:/analysis/con2phys/working/lfp_notched_v1/mains_table.csv").set_index("mouse")
    Y = {r: [] for r in (1, 2, 3)}
    for fn in files:
        z = np.load(fn)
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
    allv = np.concatenate([np.concatenate(Y[r]) for r in (1, 2, 3)])
    lo, hi = np.nanmin(allv), np.nanmax(allv)
    ylim = (10 ** (lo - 0.05 * (hi - lo)), 10 ** (hi + 0.05 * (hi - lo)))
    gap = 0.08                                                   # gap between panels as a fraction of a panel's side
    H_IN = 12.0
    s = H_IN / (6 + 5 * gap)                                     # panel side in inches
    W_IN = s * (9 + 8 * gap)
    fig = plt.figure(figsize=(W_IN, H_IN))
    for rr, r in enumerate((1, 2, 3)):
        for half in (0, 1):
            row = 2 * rr + half
            for col in range(9):
                k = half * 9 + col
                left = col * s * (1 + gap) / W_IN
                bottom = (5 - row) * s * (1 + gap) / H_IN
                ax = fig.add_axes([left, bottom, s / W_IN, s / H_IN])
                ax.plot(fx, 10 ** Y[r][k], color="black", lw=1.5)
                ax.set_yscale("log")
                ax.set_xlim(1, 100)
                ax.set_ylim(*ylim)
                ax.minorticks_off()
                ax.set_xticks([])
                ax.set_yticks([])
    out = Path(P.make_run_dir("working", "figure_iteration_q05_psd"))
    prov = ["script: fig_q05_psd_by_mouse_grid.py (style: con2phys_figstyle.py)", f"made: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}", f"source: {run} (q05_psd.py, 18 mice)",
            "same data as fig_q05_psd.py: one panel per mouse and region, black line, no average, one shared log y range for all 54 panels, x = 1-100 Hz in every panel",
            "KEY (the figure carries no labels): 6 rows x 9 columns; rows 1-2 = Region 1, rows 3-4 = Region 2, rows 5-6 = Region 3; within a region the first row is mice 1-9 and the second row mice 10-18, left to right",
            f"shared y range {ylim[0]:.2e} to {ylim[1]:.2e} (power x f^2); power x f^2 = the 1/f^2 normalisation of Catanese et al. 2016; bins within 2 Hz of a mouse's own mains notch not drawn"]
    png = FS.save_figure(fig, out / "q05_psd_grid_mouse_by_region", prov)
    FS.write_live_page(png, FS.SCRATCHPAD_LIVE_DIR, [], title=FS.SCRATCHPAD_TITLE)
    print("OUT", out)


if __name__ == "__main__":
    main()
