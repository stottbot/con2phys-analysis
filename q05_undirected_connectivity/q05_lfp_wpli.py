"""Q5: undirected functional connectivity = LFP weighted phase-lag index (wPLI; Vinck et al. 2011) between the regions' LFPs.

The wPLI is the primary measure (imaginary coherence is saved too). Per region the cleanest channels are kept and averaged, and the measure is taken between
the two region time series (no electrode pairs). Artifact windows are removed, and mains line noise is notched (con2phys_lfp.py). Bands: broadband 1-100 Hz
first, then theta 7-10, beta 15-25, low gamma 45-65, high gamma 70-90 Hz (the van der Meer lab's band definitions; Catanese et al. 2016, Carmichael et al. 2019).
Per mouse and region:
  1. channel rule: log10 power (Welch, 1-100 Hz) per channel; channels more than chan_mad_z robust SDs (median/MAD) from the region's median are dropped
     (both directions: noisy and dead); the rest are averaged (mean). Counts kept and dropped go to the table; a region losing more than 25% is warned.
  2. artifact windows: 2 s Hann windows, 50% overlap; a window is left out if the broadband 1-100 Hz power of EITHER region in it is more than
     win_mad_z robust SDs above that region's median window power (the same rule as in Q2). Fraction left out goes to the table and is warned above 20%.
  3. wPLI per frequency = |mean_w Im(Sxy)| / mean_w |Im(Sxy)| over the kept windows, then the mean over the frequency bins of each band.
Mouse-level estimates, then mean and 95% bootstrap CI over the 18 mice (R.group_table), within-mouse paired differences (R.paired_table), dots figure.
Second path: wPLI recomputed from explicit FFTs of the same windows (no scipy.signal.stft) at three frequency bins; must agree to 1e-9.
No directed measure here (Q6). Checkpointed per mouse. Run: python q05_lfp_wpli.py
"""
import dataclasses
import sys

import numpy as np
import pandas as pd
from scipy import signal

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_checkpoint as CK  # noqa: E402
import con2phys_io as IO  # noqa: E402
import con2phys_lfp as LF  # noqa: E402
import con2phys_results as R  # noqa: E402
import con2phys_throttle as TH  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402

PAIRS = [(1, 2), (1, 3), (2, 3)]


@dataclasses.dataclass(frozen=True)
class Q05WpliConfig(StrictConfig):
    fmt: str = "py"
    mice: str = ""
    bands: str = "broad_1_100=1-100,theta_7_10=7-10,beta_15_25=15-25,lowgamma_45_65=45-65,highgamma_70_90=70-90"   # name=lo-hi (Hz); the first is the primary
    win_s: float = 2.0
    chan_mad_z: float = 3.0
    win_mad_z: float = 5.0             # windows this many robust SDs above the median window power are left out (Q2 used 5)
    mains_notch: bool = True
    run_suffix: str = ""
    n_boot: int = 10000
    seed: int = 0


def robust_z(x):
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    return (x - med) / (mad if mad > 0 else 1.0)


def clean_signal(lfp, fs, z_thr):
    """Mean of the channels whose log10 1-100 Hz power is not an outlier. Returns (signal, n_channels, n_kept)."""
    nch = lfp.shape[0]
    f, P = signal.welch(np.asarray(lfp, dtype=float), fs=fs, nperseg=int(2 * fs), axis=1)
    sel = (f >= 1) & (f <= 100)
    lp = np.log10(np.trapezoid(P[:, sel], f[sel], axis=1))
    keep = np.abs(robust_z(lp)) <= z_thr
    if not keep.any():
        raise ValueError("every channel flagged as an outlier")
    return np.asarray(lfp[np.flatnonzero(keep)], dtype=float).mean(axis=0), nch, int(keep.sum())


def wpli_from(Sxy):
    im = Sxy.imag
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(im.mean(1)) / np.abs(im).mean(1)


def main(cfg_dict=None):
    cfg = Q05WpliConfig.from_dict(cfg_dict)
    TH.lower_priority()
    BANDS = {kv.split("=")[0]: tuple(float(v) for v in kv.split("=")[1].split("-")) for kv in cfg.bands.split(",")}
    prim = list(BANDS)[0]
    fs = IO.LFP_FS
    nper, nover = int(cfg.win_s * fs), int(cfg.win_s * fs) // 2
    run = R.Run("working", "q05_lfp_wpli" + cfg.run_suffix, "q05_lfp_wpli.py", cfg.to_dict(),
                notes="Q5 wPLI between region LFPs: outlier-power channels dropped and averaged, artifact windows left out, mains notched.")
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else None
    ck = CK.Checkpoint(run, cfg.to_dict(), "q05_lfp_wpli.py", mice)
    rows, spec_rows = ck.list(), ck.list()
    cks = ck.state(max_diff=0.0)
    for m in ck.mice(IO.all_mice, cfg.fmt):
        LF.use_notched(m, cfg.mains_notch)
        for w_ in m.warnings:
            run.warn(f"mouse {m.mouse}: {w_}")
        sig, nch, nkeep, Z, logp = {}, {}, {}, {}, {}
        for a in IO.AREAS:
            sig[a], nch[a], nkeep[a] = clean_signal(m.lfp[a], fs, cfg.chan_mad_z)
            if nkeep[a] < 0.75 * nch[a]:
                run.warn(f"mouse {m.mouse} region {a}: {nch[a] - nkeep[a]} of {nch[a]} channels dropped as power outliers")
        n = min(len(s) for s in sig.values())
        for a in IO.AREAS:
            f, _, Z[a] = signal.stft(sig[a][:n], fs=fs, window="hann", nperseg=nper, noverlap=nover, detrend="constant", boundary=None, padded=False)
            b = (f >= 1) & (f <= 100)
            logp[a] = np.log10((np.abs(Z[a][b]) ** 2).sum(axis=0))
        bad = np.zeros(Z[1].shape[1], dtype=bool)
        for a in IO.AREAS:
            bad |= robust_z(logp[a]) > cfg.win_mad_z
        good = ~bad
        if bad.mean() > 0.20:
            run.warn(f"mouse {m.mouse}: {bad.mean():.0%} of windows left out as artifacts")
        for (i, j) in PAIRS:
            Sxy = (Z[i] * np.conj(Z[j]))[:, good]
            wp = wpli_from(Sxy)
            mxx = (np.abs(Z[i]) ** 2)[:, good].mean(1)
            myy = (np.abs(Z[j]) ** 2)[:, good].mean(1)
            ic = np.abs((Sxy.mean(1) / np.sqrt(mxx * myy)).imag)
            row = {"mouse": m.mouse, "group": f"{i}-{j}", "n_windows": int(good.sum()), "frac_windows_left_out": float(bad.mean()),
                   "channels_kept_i": nkeep[i], "channels_total_i": nch[i], "channels_kept_j": nkeep[j], "channels_total_j": nch[j]}
            for bname, (lo, hi) in BANDS.items():
                sel = (f >= lo) & (f <= hi)
                row[f"wpli_{bname}"] = float(np.nanmean(wp[sel]))
                row[f"icoh_{bname}"] = float(np.nanmean(ic[sel]))
            rows.append(row)
            keepf = f <= 100
            spec_rows.extend((m.mouse, f"{i}-{j}", float(ff), float(v), float(u)) for ff, v, u in zip(f[keepf], wp[keepf], ic[keepf]))
            # second path: explicit FFT of the same kept windows at three frequency bins (no scipy.signal.stft)
            starts = np.arange(good.size)[good] * (nper - nover)
            hann = signal.get_window("hann", nper)
            def seg_fft(x, s0):
                seg = x[s0:s0 + nper]
                seg = seg - seg.mean()
                return np.fft.rfft(seg * hann)
            fx = np.fft.rfftfreq(nper, 1 / fs)
            for k in (np.argmin(np.abs(fx - 10)), np.argmin(np.abs(fx - 30)), np.argmin(np.abs(fx - 60))):
                im = np.array([(seg_fft(sig[i], s)[k] * np.conj(seg_fft(sig[j], s)[k])).imag for s in starts[:200]])
                w2 = abs(im.mean()) / np.abs(im).mean()
                cks["max_diff"] = max(cks["max_diff"], abs(w2 - float(wpli_from((Z[i] * np.conj(Z[j]))[:, good][:, :len(im)])[k])))
        print(f"mouse {m.mouse} done", flush=True)
    U = pd.DataFrame(rows)
    run.table(U, "per_mouse.csv")
    run.table(pd.DataFrame(spec_rows, columns=["mouse", "pair", "freq_hz", "wpli", "imag_coherence"]), "wpli_spectra.csv")
    summary = {}
    for bname in BANDS:
        for pre, lab in (("wpli", "weighted phase-lag index"), ("icoh", "imaginary coherence")):
            col = f"{pre}_{bname}"
            gt = R.group_table(U, col, n_boot=cfg.n_boot, seed=cfg.seed)
            run.table(gt, f"groups_{col}.csv")
            run.table(R.paired_table(U, col, n_boot=cfg.n_boot, seed=cfg.seed), f"paired_{col}.csv")
            R.dots_figure(U, col, lab, f"Q5 {lab} {bname}", str(run.dir / f"fig_{col}"), footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
            summary[col] = gt[["group", "n_mice", "estimate", "lo", "hi", "n_mice_highest", "n_mice_lowest"]].round(4).to_dict(orient="records")
    if cks["max_diff"] > 1e-9:
        run.warn(f"SECOND PATH MISMATCH: max abs wPLI difference {cks['max_diff']}")
    ck.finish()
    run.finish(second_path_max_abs_diff_wpli_explicit_fft=cks["max_diff"], primary_band=prim, summary=summary)


if __name__ == "__main__":
    main()
