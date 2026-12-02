"""Q7 exploration: where the trough-to-peak histogram of each region has its valley, by kernel density estimate at several smoothing widths.

This finds candidate cuts from the data: every local minimum of the density of trough-to-peak time between 0.20 and 0.80 ms, per region, for
several kernel widths, with its depth (density at the minimum divided by the lower of the two neighbouring peaks; 1 = no dip, small = deep valley).
Reads the saved Q7 unit table; the 42 inverted units are left out.
Run: python q07_valley_by_region.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import argrelextrema
from scipy.stats import gaussian_kde

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_paths as P  # noqa: E402

SRC = Path("D:/analysis/con2phys/working/q07_fast_spiking_density/20261018_131747/unit_table.csv")
BW_MS = [0.015, 0.02, 0.03, 0.04]       # kernel standard deviation in ms
LO, HI = 0.20, 0.80


def main():
    U = pd.read_csv(SRC)
    D = U[~U.inverted.astype(bool)]
    grid = np.arange(0.05, 1.2, 0.0025)
    rows = []
    for reg, d in D.groupby("area"):
        x = d.t2p_ms.to_numpy()
        for bw in BW_MS:
            y = gaussian_kde(x, bw_method=bw / x.std(ddof=1))(grid)
            mins = argrelextrema(y, np.less)[0]
            maxs = argrelextrema(y, np.greater)[0]
            for i in mins:
                if not (LO <= grid[i] <= HI):
                    continue
                left, right = maxs[maxs < i], maxs[maxs > i]
                if len(left) == 0 or len(right) == 0:
                    continue
                depth = y[i] / min(y[left[-1]], y[right[0]])
                rows.append({"region": reg, "kernel_sd_ms": bw, "valley_ms": float(grid[i]), "left_peak_ms": float(grid[left[-1]]), "right_peak_ms": float(grid[right[0]]),
                             "depth_ratio": float(depth), "frac_units_below": float((x < grid[i]).mean()), "n_units": len(x)})
    T = pd.DataFrame(rows)
    out = P.make_run_dir("working", "q07_valley_by_region")
    T.to_csv(out / "valleys.csv", index=False)
    pd.set_option("display.width", 250)
    print("OUT", out)
    print(T.round(3).to_string(index=False))
    q = D.groupby("area").t2p_ms.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).round(3)
    print(q.to_string())


if __name__ == "__main__":
    main()
