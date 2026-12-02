"""Q6: phase difference between region LFPs against frequency, one line per mouse and a mean line, from the saved PSI run (no recomputation).

The phase-slope index reads direction from the slope of this curve; a fixed time delay gives a straight sloping line.
Reads coherency_spectra.csv of a q06_lfp_psi.py run (path set in SRC). Phase is unwrapped per mouse and shifted by whole turns so mice overlay.
Writes the figure and mean_phase_by_pair.csv into a new run folder.
Run: python fig_q06_phase_spectrum.py
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_figstyle as FS  # noqa: E402
import con2phys_paths as P  # noqa: E402
import con2phys_results as R  # noqa: E402

SRC = "D:/analysis/con2phys/working/q06_lfp_psi/20261201_200320/coherency_spectra.csv"
FMAX = 30.0          # Hz shown (the curve is flat above this up to 100 Hz)


def main():
    d = pd.read_csv(SRC)
    d = d[(d.freq_hz >= 1) & (d.freq_hz <= FMAX) & d.bin_used]
    out = P.make_run_dir("working", "fig_q06_phase_spectrum")
    fig, axs = plt.subplots(1, 3, figsize=(FS.PANEL_WIDTH_IN * 3 + 2, FS.PANEL_HEIGHT_IN))
    rows = []
    for ax, pair in zip(axs, ("1-2", "1-3", "2-3")):
        g = d[d.pair == pair]
        ref = np.degrees(np.angle(np.exp(1j * g[np.isclose(g.freq_hz, 20.0)].phase_rad_i_minus_j).mean()))     # across-mouse phase at 20 Hz, to centre the axis
        Z = []
        for m, s in g.groupby("mouse"):
            s = s.sort_values("freq_hz")
            ph = np.degrees(np.unwrap(s.phase_rad_i_minus_j.to_numpy()))
            ph = ph - 360.0 * np.round((np.interp(20.0, s.freq_hz, ph) - ref) / 360.0)                          # whole turns only: values are unchanged modulo 360
            ax.plot(s.freq_hz, ph, color="0.6", lw=1.2)
            Z.append(pd.Series(ph, index=s.freq_hz.to_numpy()))
        M = pd.concat(Z, axis=1).mean(axis=1)
        ax.plot(M.index, M.values, color="black", lw=4)
        a, b = pair.split("-")
        ax.set_title(f"{FS.REGION_WORD} {a} → {b}", fontweight="bold")
        ax.set_xlabel("frequency (Hz)")
        ax.set_ylabel(f"phase lag, {FS.REGION_WORD} {a} relative to {b} (degrees)")
        rows += [{"pair": pair, "freq_hz": f, "mean_phase_deg": v} for f, v in M.items()]
    fig.subplots_adjust(left=0.07, right=0.99, wspace=0.3, bottom=0.15, top=0.9)
    png = FS.save_figure(fig, str(out / "fig_q06_phase_spectrum"), [f"fig_q06_phase_spectrum.py; source {SRC}", "grey = one mouse; black = mean over mice of the unwrapped phase; 1 to 30 Hz, notched bins left out"])
    from pathlib import Path
    png = png if png else str(out / "fig_q06_phase_spectrum.png")
    FS.write_live_page(png, Path("D:/analysis/con2phys/working/figure_iteration/q06_phase_live"), title="CON2PHYS Q6 phase curve")
    pd.DataFrame(rows).to_csv(out / "mean_phase_by_pair.csv", index=False)
    print("OUT", out)


if __name__ == "__main__":
    main()
