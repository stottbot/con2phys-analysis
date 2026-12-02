"""FieldTrip check of the Q5 wPLI, step 3 of 3: compare the Python wPLI with FieldTrip's, per frequency and per band.

Reads mouse_NN.mat (fieldtrip_wpli_check_export.py) and ft_mouse_NN.mat (fieldtrip_wpli_check_ft.m) in one export folder. Comparisons, per mouse and pair:
  ours_vs_ftA   : q05 as run (periodic Hann) vs FieldTrip as is (taper 'hanning' = symmetric Hann)   -> expected small: taper definition
  sym_vs_ftA    : ours with FieldTrip's symmetric Hann vs FieldTrip as is                           -> formula check, expected ~1e-15
  ours_vs_ftB   : q05 as run vs FieldTrip on our periodic Hann applied by hand (taper 'rectwin')      -> expected ~1e-15
  deb_sym_vs_ftA: our debiased squared wPLI (symmetric Hann) vs FieldTrip 'wpli_debiased'            -> expected ~1e-15
Band means (bins with lo <= f <= hi, as q05) for ours, FieldTrip A and B, and the bias: mean wPLI vs sqrt(max(mean debiased wPLI^2, 0)).
Writes compare_per_freq_summary.csv and compare_bands.csv in the export folder and prints both.
Run: python fieldtrip_wpli_check_compare.py <export folder>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

BANDS = {"broad_1_100": (1, 100), "theta_7_10": (7, 10), "beta_15_25": (15, 25), "lowgamma_45_65": (45, 65), "highgamma_70_90": (70, 90)}
PAIRS = ["1-2", "1-3", "2-3"]


def main():
    d = Path(sys.argv[1])
    rows, brows = [], []
    for fp in sorted(d.glob("ft_mouse_*.mat")):
        F = loadmat(fp, squeeze_me=False)
        O = loadmat(d / fp.name.replace("ft_", ""), squeeze_me=False)
        mouse = int(O["mouse"].ravel()[0])
        fo, ff = O["freq"].ravel(), F["freq"].ravel()
        idx = np.array([int(np.flatnonzero(np.abs(fo - x) < 1e-9)[0]) for x in ff])   # join by frequency value (ours starts at 0 Hz)
        nwin = int(O["good"].sum())
        assert int(F["ntrials"].ravel()[0]) == nwin, "FieldTrip trial count != our kept windows"
        for p, pair in enumerate(PAIRS):
            ours = O["wpli_ours"][p, idx]
            sym = O["wpli_symhann"][p, idx]
            dsym = O["wpli2_debiased_symhann"][p, idx]
            dours = O["wpli2_debiased_ours"][p, idx]
            A, B, dA = F["wpli_A"][p], F["wpli_B"][p], F["wpli2deb_A"][p]
            for name, x, y in [("ours_vs_ftA", ours, A), ("sym_vs_ftA", sym, A), ("ours_vs_ftB", ours, B), ("deb_sym_vs_ftA", dsym, dA)]:
                e = np.abs(x - y)
                rows.append({"mouse": mouse, "pair": pair, "n_windows": nwin, "comparison": name, "max_abs_diff": e.max(), "median_abs_diff": np.median(e),
                             "freq_of_max": ff[int(e.argmax())]})
            for bn, (lo, hi) in BANDS.items():
                s = (ff >= lo) & (ff <= hi)
                brows.append({"mouse": mouse, "pair": pair, "n_win": nwin, "band": bn, "ours": ours[s].mean(), "ftA": A[s].mean(), "ftB": B[s].mean(),
                              "ours-ftA": ours[s].mean() - A[s].mean(), "ours-ftB": ours[s].mean() - B[s].mean(),
                              "wpli2_ours": (ours[s] ** 2).mean(), "deb_ours": dours[s].mean(), "deb_ftA": dA[s].mean(),
                              "sqrt_deb_ours": np.sqrt(max(dours[s].mean(), 0.0)),
                              "deb_wpli_units": np.sqrt(np.clip(dours[s], 0, None)).mean(),
                              "bias_wpli_units": ours[s].mean() - np.sqrt(np.clip(dours[s], 0, None)).mean(),
                              "n_bins_deb_negative": int((dours[s] < 0).sum()), "n_bins": int(s.sum())})
    R = pd.DataFrame(rows)
    Bt = pd.DataFrame(brows)
    R.to_csv(d / "compare_per_freq_summary.csv", index=False)
    Bt.to_csv(d / "compare_bands.csv", index=False)
    pd.set_option("display.width", 250)
    print("PER-FREQUENCY (199 bins, 1-100 Hz):")
    print(R.to_string(index=False, float_format=lambda v: f"{v:.3e}"))
    print("\nOVERALL per comparison (all 3 mice x 3 pairs):")
    print(R.groupby("comparison").agg(max_abs=("max_abs_diff", "max"), median_of_medians=("median_abs_diff", "median")).to_string(float_format=lambda v: f"{v:.3e}"))
    print("\nBAND MEANS:")
    print(Bt.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print("\nBAND MEAN DIFFERENCES, max |.| over mice and pairs:")
    print(Bt.groupby("band")[["ours-ftA", "ours-ftB"]].apply(lambda g: g.abs().max()).to_string(float_format=lambda v: f"{v:.3e}"))
    print("\nSAMPLE-SIZE BIAS (ours minus debiased, in wPLI units, per-bin sqrt(max(debiased,0)) then band mean), over mice and pairs:")
    print(Bt.groupby("band").agg(ours_min=("ours", "min"), bias_min=("bias_wpli_units", "min"), bias_median=("bias_wpli_units", "median"),
                                 bias_max=("bias_wpli_units", "max"), neg_bins_total=("n_bins_deb_negative", "sum")).to_string(float_format=lambda v: f"{v:.5f}"))
    print("\nPer mouse and pair, broadband: ours, debiased (wPLI units), bias, n_windows:")
    print(Bt[Bt.band == "broad_1_100"][["mouse", "pair", "n_win", "ours", "deb_wpli_units", "bias_wpli_units", "n_bins_deb_negative"]].to_string(index=False, float_format=lambda v: f"{v:.5f}"))


if __name__ == "__main__":
    main()
