"""Q6: colour-coded matrix, frequency band by region pair, for the phase-slope index and the envelope cross-correlation lag (no recomputation).

Both measures are written so that positive = the first region leads.
Reads the saved group tables (mean over the 18 mice) of a q06_lfp_psi.py run and a q06_amplitude_xcorr.py run (paths set in PSI and AXC below). The lag run
stores 3>1 and 3>2; their signs are flipped here to give 1>3 and 2>3 (lag(j>i) = -lag(i>j) in the run's per-mouse table).
Colour limits are symmetric about zero in each panel, so the middle colour is zero. Colour map: an 8-anchor approximation of MATLAB's parula.
Writes the figure, matrix_psi.csv and matrix_lag_ms.csv into a new run folder.
Run: python fig_q06_band_by_pair_matrix.py
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_figstyle as FS  # noqa: E402
import con2phys_paths as P  # noqa: E402

PSI = "D:/analysis/con2phys/working/q06_lfp_psi/20261201_200320"
AXC = "D:/analysis/con2phys/working/q06_amplitude_xcorr/20261201_195729"
BANDS = [("theta_4_10", "4-10 Hz"), ("theta_7_10", "7-10 Hz"), ("beta_15_25", "15-25 Hz"), ("lowgamma_45_65", "45-65 Hz"), ("highgamma_70_90", "70-90 Hz")]
PAIRS = ["1>2", "1>3", "2>3"]
PARULA = LinearSegmentedColormap.from_list("parula_approx", [(0.2422, 0.1504, 0.6603), (0.2810, 0.3228, 0.9579), (0.1786, 0.5289, 0.9682), (0.0689, 0.6948, 0.8394),
                                                             (0.2161, 0.7843, 0.5923), (0.6720, 0.7793, 0.2227), (0.9970, 0.7659, 0.2199), (0.9769, 0.9839, 0.0805)])


def main():
    psi = np.full((len(BANDS), 3), np.nan)
    lag = np.full((len(BANDS), 3), np.nan)
    for r, (b, _) in enumerate(BANDS):
        g = pd.read_csv(f"{PSI}/groups_all6_psi_{b}.csv").set_index("group")["estimate"]
        a = pd.read_csv(f"{AXC}/groups_Q6_axc_lag_ms_{b}.csv").set_index("group")["estimate"]
        psi[r] = [g["1>2"], g["1>3"], g["2>3"]]
        lag[r] = [a["1>2"], -a["3>1"], -a["3>2"]]
    assert np.isfinite(psi).all() and np.isfinite(lag).all()
    out = P.make_run_dir("working", "fig_q06_band_by_pair_matrix")
    fig, axs = plt.subplots(1, 2, figsize=(20, 8), layout="constrained")
    for ax, M, name, f in ((axs[0], psi, "phase-slope index", "{:+.3f}"), (axs[1], lag, "envelope cross-correlation lag (ms)", "{:+.1f}")):
        v = float(np.abs(M).max())
        im = ax.imshow(M, cmap=PARULA, vmin=-v, vmax=v, aspect="auto")
        for r in range(M.shape[0]):
            for c in range(3):
                ax.text(c, r, f.format(M[r, c]), ha="center", va="center", fontsize=FS.FONT, fontweight="bold", color="black",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))
        ax.set_xticks(range(3), [p.replace(">", " \u2192 ") for p in PAIRS])
        ax.set_yticks(range(len(BANDS)), [b[1] for b in BANDS])
        ax.set_title(name, fontweight="bold", fontsize=FS.FONT + 2)
        ax.tick_params(labelsize=FS.FONT)
        fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03).ax.tick_params(labelsize=FS.FONT - 2)
    fig.get_layout_engine().set(wspace=0.08)
    png = FS.save_figure(fig, str(out / "fig_q06_band_by_pair_matrix"), [f"fig_q06_band_by_pair_matrix.py; sources {PSI} and {AXC}",
                         "cells = mean over the 18 mice; positive = the first region leads; colour limits symmetric about zero per panel; parula approximated from 8 anchors"])
    pd.DataFrame(psi, index=[b[1] for b in BANDS], columns=PAIRS).to_csv(out / "matrix_psi.csv")
    pd.DataFrame(lag, index=[b[1] for b in BANDS], columns=PAIRS).to_csv(out / "matrix_lag_ms.csv")
    print("OUT", out)


if __name__ == "__main__":
    main()
