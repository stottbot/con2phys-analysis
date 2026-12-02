"""Q3 check: absolute LFP power in the ripple-range bands per region, from the saved Q3 spectra (no new spectra computed).

The Q3 detector thresholds each channel's own z-scored envelope, so its event rate says nothing about absolute power. This reads
spectra_by_mouse_area.csv of the primary Q3 run (mean over channels of the log10 PSD, per mouse and region) and reports, per band: mean log10 PSD per mouse
and region, mean and 95% bootstrap CI over mice, within-mouse differences between regions, and the number of mice in which each region is highest.
The spectra are not mains-notched; bands containing a mains harmonic (100, 120, 150, 180, 200 Hz) are affected in mice that have line noise,
so a second version leaves +-3 Hz around those harmonics out.
Run: python q03_band_power_by_region.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_paths as P  # noqa: E402
import con2phys_results as R  # noqa: E402

RUN = Path("D:/analysis/con2phys/working/q03_ripples/20261018_143448")
BANDS = [(100, 130), (110, 180), (140, 200), (100, 200)]
HARMONICS = [100, 120, 150, 180, 200]
N_BOOT, SEED = 10000, 0


def main():
    sp = pd.read_csv(RUN / "spectra_by_mouse_area.csv")
    out = Path(P.make_run_dir("working", "q03_band_power_by_region"))
    lines = [f"source: {RUN / 'spectra_by_mouse_area.csv'} (mean over channels of log10 PSD; not mains-notched)"]
    for lo, hi in BANDS:
        for tag, drop in (("all bins", False), ("mains harmonics +-3 Hz left out", True)):
            f = sp["freq_hz"]
            sel = (f >= lo) & (f <= hi)
            if drop:
                for h in HARMONICS:
                    sel &= ~((f >= h - 3) & (f <= h + 3))
            pm = sp[sel].groupby(["mouse", "area"])["mean_log10_psd_over_channels"].mean().reset_index().rename(columns={"area": "group", "mean_log10_psd_over_channels": "v"})
            g = R.group_table(pm, "v", n_boot=N_BOOT, seed=SEED).set_index("group")
            pr = R.paired_table(pm, "v", n_boot=N_BOOT, seed=SEED).set_index(["a", "b"])
            name = f"band{lo}_{hi}_{'noharm' if drop else 'all'}"
            g.to_csv(out / f"groups_{name}.csv")
            pr.to_csv(out / f"paired_{name}.csv")
            lines.append(f"\n{lo}-{hi} Hz, {tag}: mean log10 PSD over mice (95% CI), mice highest")
            for a in (1, 2, 3):
                lines.append(f"  Region {a}: {g.loc[a, 'estimate']:.3f} ({g.loc[a, 'lo']:.3f} to {g.loc[a, 'hi']:.3f}), highest in {int(g.loc[a, 'n_mice_highest'])} of {int(g.loc[a, 'n_mice'])}")
            for a, b in ((3, 1), (3, 2), (2, 1)):
                d = pr.loc[(a, b)]
                lines.append(f"  Region {a} minus Region {b} (log10): {d['mean_a_minus_b']:.3f} ({d['lo']:.3f} to {d['hi']:.3f}) = x{10 ** d['mean_a_minus_b']:.1f}")
    (out / "band_power_by_region.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("OUT", out)


if __name__ == "__main__":
    main()
