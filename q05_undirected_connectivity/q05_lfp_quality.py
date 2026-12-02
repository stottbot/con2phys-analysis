"""Builds a per-mouse LFP quality table, to pick an exemplar mouse for the Q5 work.

Reads saved outputs only (no new spectra): the Q2 run's per-channel PSDs (all 18 mice, all three regions), the mains table of the notch cache,
and the data inventory (channels per region, LFP duration). Writes lfp_quality_by_mouse.csv. Per mouse:
  mains_score = max(score_50, score_60) from the notch cache (log10 units above the flanks; 0 or less = no line noise);
  frac_outlier_channels = share of a region's channels whose log10 1-100 Hz power is more than 3 robust SDs (median/MAD) from the region median, mean over regions;
  chan_spread = robust SD (MAD-based) of log10 channel power within a region, mean over regions (smaller = channels agree);
  min_channels = fewest channels in any region; duration_min = LFP minutes.
Rank: lowest mains_score, then lowest frac_outlier_channels, then lowest chan_spread. The table is saved; the ranking is a suggestion, not a verdict.
Run: python q05_lfp_quality.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_paths as P  # noqa: E402

Q2 = Path("D:/analysis/con2phys/working/q02_lfp_power/20261018_133904/channel_psd_0_250Hz.npz")
MAINS = Path("D:/analysis/con2phys/working/lfp_notched_v1/mains_table.csv")
INV = Path("D:/analysis/con2phys/working/phase1_inventory/20260929_090620")


def robust_sd(x):
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def main():
    z = np.load(Q2)
    mt = pd.read_csv(MAINS).set_index("mouse")
    inv_a = pd.read_csv(INV / "inventory_area.csv")
    inv_m = pd.read_csv(INV / "inventory_mouse.csv").set_index("mouse")
    rows = []
    for mo in range(1, 19):
        fr, sp, nch = [], [], []
        for a in (1, 2, 3):
            f, psd = z[f"m{mo}_a{a}_freq"], z[f"m{mo}_a{a}_psd"]
            sel = (f >= 1) & (f <= 100)
            lp = np.log10(np.trapezoid(psd[:, sel], f[sel], axis=1))
            sd = robust_sd(lp)
            fr.append(float((np.abs(lp - np.median(lp)) / sd > 3).mean()) if sd > 0 else 0.0)
            sp.append(sd)
            nch.append(len(lp))
        rows.append({"mouse": mo, "mains_hz": int(mt.loc[mo, "mains_hz"]), "mains_score": float(max(mt.loc[mo, "score_50"], mt.loc[mo, "score_60"])),
                     "frac_outlier_channels": float(np.mean(fr)), "chan_spread": float(np.mean(sp)), "min_channels": int(min(nch)),
                     "duration_min": float(inv_m.loc[mo, "lfp_duration_min"])})
    df = pd.DataFrame(rows)
    df["mains_clean"] = df["mains_score"] <= 0.08
    df = df.sort_values(["mains_clean", "frac_outlier_channels", "chan_spread"], ascending=[False, True, True]).reset_index(drop=True)
    out = Path(P.make_run_dir("working", "q05_lfp_quality"))
    df.to_csv(out / "lfp_quality_by_mouse.csv", index=False)
    print(df.round(3).to_string())
    print("OUT", out)


if __name__ == "__main__":
    main()
