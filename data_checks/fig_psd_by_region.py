"""LFP power spectrum of each region.

One panel per region, shared axes: one thin line per mouse (mean over the analysed channels of log10 PSD, Welch 4 s windows, from the
Q3 run's spectra_by_mouse_area.csv), bold line = mean over the 18 mice. Frequency on a log axis, 1-250 Hz (250 Hz = half the 500 Hz sampling rate).
LFP as released (no mains notch). Saves PNG, PDF, SVG and a provenance file in a new run folder.
"""
import datetime
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_figstyle as FS  # noqa: E402
import con2phys_paths as P  # noqa: E402

RUN = Path("D:/analysis/con2phys/working/q03_ripples/20261018_143448")


def main():
    FS.apply_style()
    sp = pd.read_csv(RUN / "spectra_by_mouse_area.csv")
    sp = sp[(sp["freq_hz"] >= 1) & (sp["freq_hz"] < 250)]
    fig, axes = plt.subplots(1, 3, figsize=(24, 7.5), sharex=True, sharey=True)
    for ax, a in zip(axes, (1, 2, 3)):
        piv = sp[sp["area"] == a].pivot(index="freq_hz", columns="mouse", values="mean_log10_psd_over_channels")
        for mo in piv.columns:
            ax.plot(piv.index, piv[mo], color=FS.REGION_COLORS[a], lw=0.9, alpha=0.35)
        ax.plot(piv.index, piv.mean(axis=1), color=FS.REGION_COLORS[a], lw=3.5)
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100, 250], ["1", "10", "100", "250"])
        ax.set_xlabel("frequency (Hz)")
        ax.set_title(f"Region {a}")
    axes[0].set_ylabel("log10 power ((data units)²/Hz)")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.92, bottom=0.13, wspace=0.08)
    out = Path(P.make_run_dir("working", "figure_psd_by_region"))
    prov = ["script: fig_psd_by_region.py", f"made: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}", f"source: {RUN / 'spectra_by_mouse_area.csv'}",
            "thin = one mouse (mean over analysed channels of log10 Welch PSD, 4 s windows), bold = mean over 18 mice; LFP as released, no notch"]
    png = FS.save_figure(fig, out / "psd_by_region", prov)
    print(png)


if __name__ == "__main__":
    main()
