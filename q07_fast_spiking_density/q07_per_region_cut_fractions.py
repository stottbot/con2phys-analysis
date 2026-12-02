"""Q7 exploration: narrow-unit fraction per region with a separate trough-to-peak cut per region (the valley of each region's own density).

Cuts are read from the valleys table of q07_valley_by_region.py, one set per kernel width that has a valley in every region (taking, per region, the
deepest valley between 0.25 and 0.45 ms). Fraction = mean over the 18 mice, 95% bootstrap CI over mice; paired difference Region 3 minus Region 2
with its CI; count of mice in which each region is highest. The 42 inverted units are left out.
The script reports estimates and confidence intervals and does not pick an answer.
Run: python q07_per_region_cut_fractions.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_paths as P  # noqa: E402

UT = Path("D:/analysis/con2phys/working/q07_fast_spiking_density/20261018_131747/unit_table.csv")
VA = Path("D:/analysis/con2phys/working/q07_valley_by_region/20261201_205217/valleys.csv")
LO, HI = 0.25, 0.45
N_BOOT, SEED = 10000, 0


def main():
    U = pd.read_csv(UT)
    D = U[~U.inverted.astype(bool)]
    V = pd.read_csv(VA)
    V = V[(V.valley_ms >= LO) & (V.valley_ms <= HI)]
    rng = np.random.default_rng(SEED)
    rows, diffs = [], []
    for bw, g in V.groupby("kernel_sd_ms"):
        cuts = g.sort_values("depth_ratio").groupby("region").first().valley_ms
        if len(cuts) < 3:
            print(f"WARNING: kernel {bw} ms has no valley in {LO}-{HI} ms for Region(s) {sorted(set((1, 2, 3)) - set(cuts.index))}; skipped")
            continue
        W = D.assign(n=D.t2p_ms < D.area.map(cuts)).groupby(["mouse", "area"]).n.mean().unstack()
        assert W.shape == (18, 3) and W.notna().all().all()
        top = W.idxmax(axis=1)
        idx = rng.integers(0, 18, size=(N_BOOT, 18))
        for reg in (1, 2, 3):
            v = W[reg].to_numpy()
            b = v[idx].mean(1)
            rows.append({"kernel_sd_ms": bw, "region": reg, "cut_ms": float(cuts[reg]), "frac_narrow_mouse_mean": float(v.mean()), "ci_lo": float(np.percentile(b, 2.5)),
                         "ci_hi": float(np.percentile(b, 97.5)), "n_mice_highest": int((top == reg).sum())})
        dd = (W[3] - W[2]).to_numpy()
        b = dd[idx].mean(1)
        diffs.append({"kernel_sd_ms": bw, "mean_diff_region3_minus_2": float(dd.mean()), "ci_lo": float(np.percentile(b, 2.5)), "ci_hi": float(np.percentile(b, 97.5)),
                      "n_mice_region3_above_2": int((dd > 0).sum()), "n_mice_tied": int((dd == 0).sum())})
    T, DF = pd.DataFrame(rows), pd.DataFrame(diffs)
    out = P.make_run_dir("working", "q07_per_region_cut_fractions")
    T.to_csv(out / "narrow_fraction_per_region_cut.csv", index=False)
    DF.to_csv(out / "region3_minus_region2.csv", index=False)
    pd.set_option("display.width", 250)
    print("OUT", out)
    print(T.round(3).to_string(index=False))
    print(DF.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
