"""Ranks the mice by mean 1/f^2-normalised power (20-80 Hz, mains bins excluded) per region and prints it with channel counts, mains frequency, recording length
and the fraction of windows left out, to check whether low power goes with channel count or recording length. Reads the saved q05_psd and q05_lfp_quality runs only.
Run: python q05_psd_low_power_check.py"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

run = sorted(glob.glob("D:/analysis/con2phys/working/q05_psd/*"))[-1]
q = pd.read_csv(sorted(glob.glob("D:/analysis/con2phys/working/q05_lfp_quality/*"))[-1] + "/lfp_quality_by_mouse.csv").set_index("mouse")
rows = []
for mo in range(1, 19):
    z = np.load(f"{run}/mouse_{mo:02d}.npz")
    f = z["freq"]
    band = (f >= 20) & (f <= 80) & ~((np.abs(f - 50) <= 3) | (np.abs(f - 60) <= 3))
    row = {"mouse": mo, "windows": int(z["n_windows"][0]), "frac_left_out": round(float(z["frac_left_out"][0]), 4)}
    for r in (1, 2, 3):
        row[f"logP{r}"] = float(np.log10(z[f"psd_region{r}"][band] * f[band] ** 2).mean())
        row[f"ch{r}"] = f"{int(z[f'channels_kept_region{r}'][0])}/{int(z[f'channels_total_region{r}'][0])}"
    row["mains_hz"] = int(q.loc[mo, "mains_hz"]); row["chan_spread"] = round(float(q.loc[mo, "chan_spread"]), 3); row["dur_min"] = round(float(q.loc[mo, "duration_min"]), 1)
    rows.append(row)
d = pd.DataFrame(rows)
for r in (1, 2, 3):
    d[f"rank{r}"] = d[f"logP{r}"].rank().astype(int)          # 1 = lowest power
pd.set_option("display.width", 250)
print(d[["mouse", "logP1", "logP2", "logP3", "rank1", "rank2", "rank3", "ch1", "ch2", "ch3", "mains_hz", "chan_spread", "dur_min", "frac_left_out"]].round(2).to_string(index=False))
# is low power tied to channel counts or recording length?
for r in (1, 2, 3):
    n = d[f"ch{r}"].str.split("/").str[1].astype(int)
    print(f"region {r}: corr(log power, channels in region) = {np.corrcoef(d[f'logP{r}'], n)[0, 1]:.2f}; corr(log power, recording minutes) = {np.corrcoef(d[f'logP{r}'], d['dur_min'])[0, 1]:.2f}")
d["mean_rank"] = d[["rank1", "rank2", "rank3"]].mean(axis=1)
print(d.sort_values("mean_rank")[["mouse", "rank1", "rank2", "rank3", "mean_rank"]].head(5).to_string(index=False))
