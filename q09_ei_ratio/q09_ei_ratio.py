"""Q9: which area has the highest excitation-inhibition ratio (strongest relative excitation)?

A spike-based proxy (from Q7) and the LFP aperiodic exponent are computed side by side. The spike-based ratio is given both as a unit-count ratio and
as a spike-weighted ratio; the LFP exponent comes from a plain regression on the log-log spectrum.
E/I proxies (both indirect; areas may also differ in other ways):
  spike-based  = broad-spiking (putative E) / narrow-spiking (putative I), by unit count and by total spikes; higher = more excitation
  LFP          = aperiodic exponent (slope of log10 PSD vs log10 f, sign flipped); flatter (smaller exponent) is read as more excitation
                 (Gao et al. 2017), so 'higher E/I' corresponds to a lower exponent. The table reports the exponent itself; direction is stated in the figure title.
specparam is not run (PyPI lists only pre-releases of version 2). The fit range (30-70 Hz, with 20-50, 40-90 and 10-40 Hz as sensitivity) and the
line-noise bins excluded from the fit (49-51 and 59-61 Hz) are set in Q09Config. Second path: the PSD from a hand-written segment-FFT average.
"""
import dataclasses
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import signal

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_io as IO  # noqa: E402
import con2phys_lfp as LF  # noqa: E402
import con2phys_results as R  # noqa: E402
import con2phys_units as UN  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Q09Config(StrictConfig):
    fmt: str = "py"
    mice: str = ""                     # comma list for testing; empty = all 18
    mains_notch: bool = True
    run_suffix: str = ""               # non-empty writes to its own folder (alternative / test runs)
    drop_units: str = ""
    q07_run: str = "latest"
    q07_folder: str = "q07_fast_spiking_density"
    robust_k_mad: float = 2.5
    robust_max_iter: int = 5
    fs: float = 500.0
    nperseg_s: float = 2.0
    fit_lo_hz: float = 30.0
    fit_hi_hz: float = 70.0
    sens_fit_ranges: str = "20-50,40-90,10-40"
    notch_bands_hz: str = "49-51,59-61"   # excluded from the fit (line noise, mains frequency unknown)
    cutoff_key: str = "is_narrow_cutoff"
    gmm_key: str = "is_narrow_gmm"
    n_boot: int = 10000
    seed: int = 0


def load_q07(which, folder="q07_fast_spiking_density"):
    runs = sorted(p for p in glob.glob(f"D:/analysis/con2phys/working/{folder}/*/unit_table.csv")
                  if os.path.exists(os.path.join(os.path.dirname(p), "receipt.json"))
                  and R.is_full_run(json.load(open(os.path.join(os.path.dirname(p), "receipt.json")))))
    if not runs:
        raise FileNotFoundError(f"no full Q7 run with unit_table.csv in {folder}; run q07_fast_spiking_density.py first")
    path = runs[-1] if which == "latest" else [p for p in runs if which in p][0]
    return pd.read_csv(path), path


def fit_exponent(f, psd, lo, hi, notches):
    m = (f >= lo) & (f <= hi)
    for a, b in notches:
        m &= ~((f >= a) & (f <= b))
    x, y = np.log10(f[m]), np.log10(psd[m])
    slope, intercept = np.polyfit(x, y, 1)
    return -slope


def fit_exponent_robust(f, psd, lo, hi, notches, k, max_iter):
    """Same log-log line, but bins sitting more than k * MAD above the fitted line (narrowband peaks such as the 52-55 and 65-68 Hz lines in
    mice 2, 10, 14, 15) are masked and the line refitted, until nothing changes. Returns (exponent, number of bins masked)."""
    m = (f >= lo) & (f <= hi)
    for a, b in notches:
        m &= ~((f >= a) & (f <= b))
    x, y = np.log10(f), np.log10(psd)
    keep = m.copy()
    for _ in range(max_iter):
        slope, icpt = np.polyfit(x[keep], y[keep], 1)
        res = y - (slope * x + icpt)
        r_in = res[keep]
        mad = 1.4826 * np.median(np.abs(r_in - np.median(r_in)))
        new = m & ~(res > np.median(r_in) + k * mad)
        if new.sum() < 5 or (new == keep).all():
            break
        keep = new
    slope, icpt = np.polyfit(x[keep], y[keep], 1)
    return -slope, int(m.sum() - keep.sum())


def main(cfg_dict=None):
    cfg = Q09Config.from_dict(cfg_dict)
    notches = [tuple(float(v) for v in s.split("-")) for s in cfg.notch_bands_hz.split(",")]
    ranges = [tuple(float(v) for v in s.split("-")) for s in cfg.sens_fit_ranges.split(",")]
    run = R.Run("working", "q09_ei_ratio" + cfg.run_suffix, "q09_ei_ratio.py", cfg.to_dict(),
                notes="E/I proxies (spike-based ratio and LFP aperiodic exponent) are indirect; specparam not run.")
    if cfg.drop_units and "dupsremoved" not in cfg.q07_folder:
        raise ValueError("drop_units is set but q07_folder is the primary Q7 run; pass q07_folder='q07_fast_spiking_density_alt_dupsremoved'")
    U, upath = load_q07(cfg.q07_run, cfg.q07_folder)
    run.extra["q07_unit_table_used"] = upath
    rows, chan_rows, second_diffs, second_done = [], [], [], {}
    DROP = UN.load_drop_list(cfg.drop_units, run)
    for m in IO.all_mice(cfg.fmt, [int(x) for x in cfg.mice.split(",")] if cfg.mice else None):
        UN.apply_drop_list(m, DROP, run)
        LF.use_notched(m, cfg.mains_notch)
        for w in m.warnings:
            run.warn(f"mouse {m.mouse}: {w}")
        for a in IO.AREAS:
            ua = U[(U.mouse == m.mouse) & (U.area == a)]
            row = {"mouse": m.mouse, "group": a}
            for key, tag in ((cfg.cutoff_key, "cutoff"), (cfg.gmm_key, "gmm")):
                nn, nb = int(ua[key].sum()), int((~ua[key]).sum())
                sn, sb = float(ua.loc[ua[key], "rate_hz"].sum()), float(ua.loc[~ua[key], "rate_hz"].sum())   # summed rates = spikes / duration
                row[f"log10_count_ratio_{tag}_pseudo"] = float(np.log10((nb + 0.5) / (nn + 0.5)))
                if nn == 0 or sn == 0:
                    run.warn(f"mouse {m.mouse} area {a}: no narrow units under {tag}; strict E/I ratio undefined (NaN); pseudocount variant kept")
                    row[f"log10_count_ratio_{tag}"] = np.nan
                    row[f"log10_spike_ratio_{tag}"] = np.nan
                else:
                    row[f"log10_count_ratio_{tag}"] = float(np.log10(nb / nn)) if nb > 0 else np.nan
                    row[f"log10_spike_ratio_{tag}"] = float(np.log10(sb / sn)) if sb > 0 else np.nan
                row[f"n_narrow_{tag}"], row[f"n_broad_{tag}"] = nn, nb
            lfp = m.lfp[a]
            exps = {"main": [], "robust": []}
            for r_ in ranges:
                exps[f"{int(r_[0])}-{int(r_[1])}"] = []
            nper = int(cfg.nperseg_s * cfg.fs)
            for c in range(lfp.shape[0]):
                x = np.asarray(lfp[c], dtype=np.float64)
                if not np.isfinite(x).all() or x.std() == 0:
                    run.warn(f"mouse {m.mouse} area {a} channel {c}: dead/non-finite, excluded")
                    continue
                f, p = signal.welch(x, fs=cfg.fs, nperseg=nper, noverlap=nper // 2, detrend="constant")
                f, p = f[1:], p[1:]
                exps["main"].append(fit_exponent(f, p, cfg.fit_lo_hz, cfg.fit_hi_hz, notches))
                e_rob, n_masked = fit_exponent_robust(f, p, cfg.fit_lo_hz, cfg.fit_hi_hz, notches, cfg.robust_k_mad, cfg.robust_max_iter)
                exps["robust"].append(e_rob)
                chan_rows.append((m.mouse, a, c, exps["main"][-1], e_rob, n_masked))
                if not second_done.get((m.mouse, a)):                 # second path (first live channel per mouse-area): PSD by a hand-written segment-FFT average
                    seg = np.stack([x[i:i + nper] * np.hanning(nper) for i in range(0, len(x) - nper + 1, nper // 2)])
                    seg = seg - seg.mean(axis=1, keepdims=True)
                    pm_ = (np.abs(np.fft.rfft(seg, axis=1)) ** 2).mean(0)
                    fm = np.fft.rfftfreq(nper, 1 / cfg.fs)[1:]
                    second_diffs.append(abs(fit_exponent(fm, pm_[1:], cfg.fit_lo_hz, cfg.fit_hi_hz, notches) - exps["main"][-1]))
                    second_done[(m.mouse, a)] = True
                for r_ in ranges:
                    exps[f"{int(r_[0])}-{int(r_[1])}"].append(fit_exponent(f, p, r_[0], r_[1], notches))
            if not exps["main"]:
                run.warn(f"mouse {m.mouse} area {a}: no live LFP channel; exponent NaN")
            row["n_channels_used"] = len(exps["main"])
            row["lfp_exponent"] = float(np.mean(exps["main"])) if exps["main"] else np.nan
            row["lfp_exponent_robust"] = float(np.mean(exps["robust"])) if exps["robust"] else np.nan
            n_neg = int((np.array(exps["main"]) < 0).sum())
            row["n_channels_negative_exponent"] = n_neg
            if n_neg:
                run.warn(f"mouse {m.mouse} area {a}: {n_neg} of {len(exps['main'])} channels have a NEGATIVE exponent in the "
                         f"{int(cfg.fit_lo_hz)}-{int(cfg.fit_hi_hz)} Hz fit (narrowband noise peaks); see lfp_exponent_robust and channel_exponents.csv")
            for k, v in exps.items():
                if k not in ("main", "robust"):
                    row[f"lfp_exponent_fit_{k}"] = float(np.mean(v)) if v else np.nan
            rows.append(row)
        print(f"mouse {m.mouse} done", flush=True)
    pm = pd.DataFrame(rows)
    run.table(pm, "per_mouse.csv")
    run.table(pd.DataFrame(chan_rows, columns=["mouse", "area", "channel", "lfp_exponent_main_fit", "lfp_exponent_robust_fit", "n_bins_masked_robust"]),
              "channel_exponents.csv")
    measures = {"log10_count_ratio_cutoff_pseudo": "log10((broad+0.5)/(narrow+0.5)) unit-count ratio, cut-off classifier, pseudocount keeps zero-narrow mice; higher = more excitation",
                "log10_count_ratio_gmm_pseudo": "log10((broad+0.5)/(narrow+0.5)) unit-count ratio, mixture classifier, pseudocount; higher = more excitation","log10_count_ratio_cutoff": "log10(broad/narrow unit-count ratio), cut-off classifier; higher = more excitation",
                "log10_count_ratio_gmm": "log10(broad/narrow unit-count ratio), mixture classifier; higher = more excitation",
                "log10_spike_ratio_cutoff": "log10(broad/narrow spike-weighted ratio), cut-off classifier; higher = more excitation",
                "log10_spike_ratio_gmm": "log10(broad/narrow spike-weighted ratio), mixture classifier; higher = more excitation",
                "lfp_exponent": f"LFP aperiodic exponent, {int(cfg.fit_lo_hz)}-{int(cfg.fit_hi_hz)} Hz fit; LOWER (flatter) = more excitation",
                "lfp_exponent_robust": f"LFP aperiodic exponent, {int(cfg.fit_lo_hz)}-{int(cfg.fit_hi_hz)} Hz, narrowband peaks masked (> {cfg.robust_k_mad} MAD); LOWER = more excitation"}
    for r_ in ranges:
        k = f"lfp_exponent_fit_{int(r_[0])}-{int(r_[1])}"
        measures[k] = f"LFP aperiodic exponent, {int(r_[0])}-{int(r_[1])} Hz fit; LOWER = more excitation"
    summary = {}
    for col, label in measures.items():
        gt = R.group_table(pm, col, n_boot=cfg.n_boot, seed=cfg.seed)
        run.table(gt, f"groups_{col}.csv")
        run.table(R.paired_table(pm, col, n_boot=cfg.n_boot, seed=cfg.seed), f"paired_{col}.csv")
        R.dots_figure(pm, col, col, f"Q9 {label}", str(run.dir / f"fig_{col}"), footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
        summary[col] = gt[["group", "n_mice", "n_nan", "estimate", "lo", "hi", "n_mice_highest", "n_mice_lowest", "n_mice_highest_tied", "n_mice_lowest_tied",
                           "n_mice_complete_for_ranks"]].round(4).to_dict(orient="records")
    run.finish(second_path_max_abs_diff_exponent_manual_fft_vs_welch=float(np.max(second_diffs)) if second_diffs else None,
               direction_notes={"lfp_exponent*": "LOWER exponent (flatter spectrum) = MORE excitation, so n_mice_highest counts the LEAST excitatory area for these columns",
                                "log10_*ratio*": "HIGHER = more excitation (broad/narrow)"},
               strict_ratio_note="strict log10 ratios drop mice with zero narrow units (see n_nan and n_mice_complete_for_ranks); the *_pseudo columns keep them",
               summary=summary)


if __name__ == "__main__":
    main()
