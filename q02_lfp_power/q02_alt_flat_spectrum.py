"""Q2 sensitivity: a 1/f-insensitive version of broadband power.

Integrated 1-100 Hz power is dominated by the lowest frequencies (power falls roughly as 1/f^chi). This script asks whether the region ranking
survives when every part of the spectrum gets equal weight. It reads the per-channel Welch PSDs the primary Q2 run already saved
(channel_psd_0_250Hz.npz; same Welch settings: 2 s Hann, 50% overlap, constant detrend), so it does not touch the raw LFP.
Measures per mouse and region (channel values averaged within the region, then log10; mouse-level bootstrap CI as in the primary run):
  flat_mean_log10psd : mean over 1-100 Hz of log10 PSD, frequencies log-spaced (equal weight per octave); (data units)^2/Hz, geometric mean over frequency
  aperiodic_offset   : log-log straight-line fit of PSD (1-100 Hz) per channel; value of the fit at 10 Hz (log10 (data units)^2/Hz)
  aperiodic_exponent : slope of that fit, sign flipped (chi); reported to show whether regions differ in steepness
  robust_offset, robust_exponent : the same quantities from a peak-robust fit on a log-spaced grid (see robust_fit)
The plain fits are least-squares lines without oscillation peak removal (not FOOOF/specparam); the robust fit approximates peak removal.
Second path: flat mean recomputed by np.interp onto a different log grid (200 vs 60 points); must agree to 1e-2 log10 units.
"""
import dataclasses
import sys

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_results as R  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402

PRIMARY_RUN = "D:/analysis/con2phys/working/q02_lfp_power/20261018_133904"


@dataclasses.dataclass(frozen=True)
class AltConfig(StrictConfig):
    source_run: str = PRIMARY_RUN
    band_lo_hz: float = 1.0
    band_hi_hz: float = 100.0
    n_grid: int = 60
    n_grid_check: int = 200
    ref_hz: float = 10.0
    n_boot: int = 10000
    seed: int = 0
    run_suffix: str = ""


def flat_mean(f, P, cfg, n):
    """P: [channels x freqs] PSD. Mean over a log-spaced grid of log10 PSD (interpolated in log-log), per channel."""
    g = np.logspace(np.log10(cfg.band_lo_hz), np.log10(cfg.band_hi_hz), n)
    lp = np.log10(P)
    return np.array([np.interp(np.log10(g), np.log10(f[1:]), lp[c, 1:]).mean() for c in range(P.shape[0])])


def fit_channel(f, P, cfg):
    m = (f >= cfg.band_lo_hz) & (f <= cfg.band_hi_hz)
    x, y = np.log10(f[m]), np.log10(P[:, m])
    # least squares over every bin (linear-spaced bins, so high frequencies carry most points)
    xm = x.mean()
    slope = ((x - xm) * (y - y.mean(axis=1, keepdims=True))).sum(axis=1) / ((x - xm) ** 2).sum()
    icpt = y.mean(axis=1) - slope * xm
    return slope, icpt + slope * np.log10(cfg.ref_hz)


def robust_fit(f, P, cfg):
    """FOOOF-style robust aperiodic fit (same idea, not the package code). Per channel, on a log-spaced grid (equal weight per octave):
    fit a line in log-log, keep only the points on or below that line (peaks sit above it), refit on those points.
    Returns slope, level at ref_hz, and the fraction of grid points kept."""
    g = np.log10(np.logspace(np.log10(cfg.band_lo_hz), np.log10(cfg.band_hi_hz), cfg.n_grid))
    lp = np.log10(P)
    sl, off, kept = [], [], []
    for c in range(P.shape[0]):
        y = np.interp(g, np.log10(f[1:]), lp[c, 1:])
        b1, a1 = np.polyfit(g, y, 1)
        keep = (y - (a1 + b1 * g)) <= 0
        b2, a2 = np.polyfit(g[keep], y[keep], 1)
        sl.append(b2); off.append(a2 + b2 * np.log10(cfg.ref_hz)); kept.append(keep.mean())
    return np.array(sl), np.array(off), np.array(kept)


def main(cfg_dict=None):
    cfg = AltConfig.from_dict(cfg_dict)
    run = R.Run("working", "q02_alt_flat_spectrum" + cfg.run_suffix, "q02_alt_flat_spectrum.py", cfg.to_dict(),
                notes="Sensitivity: 1/f-insensitive broadband power from the primary run's saved per-channel PSDs.")
    z = np.load(cfg.source_run + "/channel_psd_0_250Hz.npz")
    rows, maxdiff = [], 0.0
    mice = sorted({int(k.split("_")[0][1:]) for k in z.files})
    for mo in mice:
        for a in (1, 2, 3):
            f, P = z[f"m{mo}_a{a}_freq"], z[f"m{mo}_a{a}_psd"]
            flat = flat_mean(f, P, cfg, cfg.n_grid)
            chk = flat_mean(f, P, cfg, cfg.n_grid_check)
            maxdiff = max(maxdiff, float(np.max(np.abs(flat - chk))))
            slope, off = fit_channel(f, P, cfg)
            rslope, roff, rkept = robust_fit(f, P, cfg)
            rows.append({"mouse": mo, "group": a, "n_channels": P.shape[0], "flat_mean_log10psd": float(flat.mean()),
                         "aperiodic_offset_log10psd_at_ref": float(off.mean()), "aperiodic_exponent": float(-slope.mean()),
                         "robust_offset_log10psd_at_ref": float(roff.mean()), "robust_exponent": float(-rslope.mean()), "robust_frac_points_kept": float(rkept.mean())})
    pm = pd.DataFrame(rows)
    run.table(pm, "per_mouse.csv")
    measures = {"flat_mean_log10psd": "Mean log10 PSD, 1-100 Hz, log-spaced (equal weight per octave)",
                "aperiodic_offset_log10psd_at_ref": "Log-log line fit, level at 10 Hz",
                "aperiodic_exponent": "Log-log line fit, steepness (chi)",
                "robust_offset_log10psd_at_ref": "Peak-robust (FOOOF-style) log-log fit on a log grid, level at 10 Hz",
                "robust_exponent": "Peak-robust log-log fit, steepness (chi)"}
    summary = {}
    for col, label in measures.items():
        gt = R.group_table(pm, col, n_boot=cfg.n_boot, seed=cfg.seed)
        pt = R.paired_table(pm, col, n_boot=cfg.n_boot, seed=cfg.seed)
        run.table(gt, f"groups_{col}.csv")
        run.table(pt, f"paired_{col}.csv")
        summary[col] = gt.round(4).to_dict(orient="records")
    # how many mice have Region 3 highest, per measure
    top = {c: int((pm.pivot(index="mouse", columns="group", values=c).idxmax(axis=1) == 3).sum()) for c in measures}
    print("mice (of", len(mice), ") with area 3 highest:", top, "| second path max abs diff:", maxdiff, flush=True)
    run.finish(second_path_check={"max_abs_diff_log10_grid60_vs_grid200": maxdiff}, summary=summary, area3_highest_in_n_mice=top)


if __name__ == "__main__":
    main()
