"""Q15: which area has the most complex neural signal (stimulus presentation to trial end)?

The LFP is primary, with a spike-based version as second path. Lempel-Ziv complexity (normalised against phase-randomised surrogates), permutation
entropy and spectral entropy are reported side by side, so the dependence of the answer on the definition of complexity is visible. Equal-length windows
tile each stimulus-to-trial-end segment and are averaged per trial; whole-segment versions are a sensitivity analysis.
LFP time alignment: mouse 2's LFP is offset ~6.5 s from spikes/trials, so by default mouse 2 is excluded from the LFP measures; lfp_policy='shift'
applies the measured offset instead. The spike-based measure does not need the LFP and includes mouse 2.
Cost control (recorded in the receipt): at most max_trials random trials per mouse and max_channels evenly spaced channels per area.
Measures: LZ76 (Kaspar-Schuster) on the window binarised at its own median / same for one phase-randomised surrogate; permutation entropy (order 4, delay 1,
normalised by log 4!); spectral entropy of the 1-100 Hz spectrum (normalised). Spike LZ: area population counts in 10 ms bins, binarised at the median,
divided by the LZ of a time-shuffled copy.
Unit test inside main(): lz76 of '0001101001000101' must equal 6 (Kaspar and Schuster 1987 example).
Writes per-mouse tables, group and paired tables with bootstrap CIs over mice, dot figures, and complexity_windows.csv (one row per mouse, area, trial,
window, channel). The script reports estimates and confidence intervals and does not pick an answer.
Averaging: windows and channels are averaged within each trial, then trials are averaged into the mouse value.
Whole-segment versions (*_whole) apply the same measures to the single stretch stim_start -> trial_end (truncated at max_seg_s); spectral entropy of
stretches of different length has different frequency resolution, so *_whole is a sensitivity analysis, not a like-for-like replacement.
Spike windows with a constant count series give no LZ; they are counted per mouse-area (n_spike_windows_dropped_constant) and warned.
"""
import dataclasses
import math
import sys

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_checkpoint as CK  # noqa: E402
import con2phys_io as IO  # noqa: E402
import con2phys_lfp as LF  # noqa: E402
import con2phys_results as R  # noqa: E402
import con2phys_units as UN  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Q15Config(StrictConfig):
    fmt: str = "py"
    mice: str = ""
    win_s: float = 0.5
    lfp_policy: str = "exclude"        # what to do with a mouse whose LFP clock is offset (mouse 2): exclude | shift
    max_trials: int = 200
    max_channels: int = 8
    pe_order: int = 4
    pe_delay: int = 1
    se_lo_hz: float = 1.0
    se_hi_hz: float = 100.0
    spike_bin_s: float = 0.01
    min_seg_s: float = 0.25
    max_seg_s: float = 5.0             # segments longer than this are truncated (tail of the trial) for the tiling
    n_boot: int = 10000
    seed: int = 0
    mains_notch: bool = True
    run_suffix: str = ""               # non-empty writes to its own folder (alternative runs)
    drop_units: str = ""


def lz76(s):
    n = len(s)
    i, k, l, k_max, c = 0, 1, 1, 1, 1
    while True:
        if s[i + k - 1] == s[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            if k > k_max:
                k_max = k
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i, k, k_max = 0, 1, 1
            else:
                k = 1
    return c


def phase_randomize(x, rng):
    F = np.fft.rfft(x)
    ph = rng.uniform(0, 2 * np.pi, len(F))
    ph[0] = 0.0
    if len(x) % 2 == 0:
        ph[-1] = 0.0
    return np.fft.irfft(np.abs(F) * np.exp(1j * ph), n=len(x))


def binarize(x):
    return (x > np.median(x)).astype(np.int8).tolist()


def perm_entropy(x, order, delay):
    n = len(x) - (order - 1) * delay
    if n < 2:
        return np.nan
    idx = np.arange(order) * delay
    pats = np.array([np.argsort(x[i + idx], kind="stable") for i in range(n)])
    code = (pats * (order ** np.arange(order))).sum(1)
    _, cnt = np.unique(code, return_counts=True)
    p = cnt / cnt.sum()
    return float(-(p * np.log(p)).sum() / np.log(math.factorial(order)))


def spec_entropy(x, fs, lo, hi):
    f = np.fft.rfftfreq(len(x), 1 / fs)
    P = np.abs(np.fft.rfft(x - x.mean())) ** 2
    sel = (f >= lo) & (f <= hi)
    p = P[sel] / P[sel].sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(sel.sum()))


def lfp_measures(x, cfg, fs, rng):
    lz = lz76(binarize(x)) / max(lz76(binarize(phase_randomize(x, rng))), 1)
    return lz, perm_entropy(x, cfg.pe_order, cfg.pe_delay), spec_entropy(x, fs, cfg.se_lo_hz, cfg.se_hi_hz)


def spike_lz(sorted_spikes, a0, length_s, bin_s, rng):
    """LZ of the area population count series in bin_s bins (binarised at the median) over a time-shuffled copy; NaN if the counts are constant."""
    nbin = int(round(length_s / bin_s))
    edges = a0 + np.arange(nbin + 1) * bin_s
    cnt = np.diff(np.searchsorted(sorted_spikes, edges)).astype(float)
    if nbin < 4 or cnt.std() == 0:
        return np.nan
    return lz76(binarize(cnt)) / max(lz76(binarize(rng.permutation(cnt))), 1)


def main(cfg_dict=None):
    cfg = Q15Config.from_dict(cfg_dict)
    if cfg.lfp_policy not in ("exclude", "shift"):
        raise ValueError(f"lfp_policy must be 'exclude' or 'shift', got {cfg.lfp_policy!r}")
    assert lz76([int(c) for c in "0001101001000101"]) == 6, "lz76 unit test failed"
    run = R.Run("working", "q15_complexity" + cfg.run_suffix, "q15_complexity.py", cfg.to_dict(),
                notes="LFP measures primary, spike-based measure second path; mouse 2 LFP excluded by default (clock offset).")
    rng = np.random.default_rng(cfg.seed)
    fs = IO.LFP_FS
    wn = int(cfg.win_s * fs)
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else None
    ck = CK.Checkpoint(run, cfg.to_dict(), "q15_complexity.py", mice)
    rows, per_mouse = ck.list(), ck.list()
    DROP = UN.load_drop_list(cfg.drop_units, run)
    for m in ck.mice(IO.all_mice, cfg.fmt):
        UN.apply_drop_list(m, DROP, run)
        rng = np.random.default_rng([cfg.seed, m.mouse])
        rng_m = np.random.default_rng([cfg.seed, m.mouse, 15])
        K_match = min(len(m.area_units(a_)) for a_ in IO.AREAS)
        LF.use_notched(m, cfg.mains_notch)
        for w in m.warnings:
            run.warn(f"mouse {m.mouse}: {w}")
        tr = m.trials
        t0 = tr.stim_start.to_numpy()
        t1 = tr.trial_end.to_numpy()
        ok = np.flatnonzero((t1 - t0) >= max(cfg.min_seg_s, cfg.win_s))
        if len(ok) > cfg.max_trials:
            run.warn(f"mouse {m.mouse}: {len(ok)} usable trials, random subset of {cfg.max_trials} used (cost control)")
            ok = np.sort(rng.choice(ok, cfg.max_trials, replace=False))
        use_lfp = True
        offset = 0.0
        if m.lfp_offset_s != 0.0:
            if cfg.lfp_policy == "exclude":
                run.warn(f"mouse {m.mouse}: LFP clock offset {m.lfp_offset_s} s; mouse excluded from the LFP measures (spike measure kept)")
                use_lfp = False
            else:
                offset = m.lfp_offset_s
                run.warn(f"mouse {m.mouse}: LFP shifted by measured offset {offset} s (lfp_policy='shift')")
        for a in IO.AREAS:
            keys = ["lz_norm", "perm_ent", "spec_ent", "lz_spike", "lz_norm_whole", "perm_ent_whole", "spec_ent_whole", "lz_spike_whole", "lz_spike_matched"]
            trial_vals = {k: [] for k in keys}
            n_win_lfp, n_spike_win, n_spike_win_dropped = 0, 0, 0
            n_spm_win_dropped, n_whole_dropped = 0, 0
            area_ids = m.area_units(a)
            chans = []
            if use_lfp:
                nch = m.lfp[a].shape[0]
                chans = np.unique(np.linspace(0, nch - 1, min(cfg.max_channels, nch)).round().astype(int))
            sp = np.sort(np.concatenate([m.spikes[int(u)] for u in area_ids])) if len(area_ids) else np.array([])
            ids_m = rng_m.choice(area_ids, size=K_match, replace=False) if len(area_ids) > K_match else area_ids
            sp_m = np.sort(np.concatenate([m.spikes[int(u)] for u in ids_m])) if len(ids_m) else np.array([])
            for ti in ok:
                s0, s1 = t0[ti], min(t1[ti], t0[ti] + cfg.max_seg_s)
                nwin = int((s1 - s0) / cfg.win_s)
                w_lz, w_pe, w_se, w_sp = [], [], [], []
                w_spm = []
                for wi in range(nwin):
                    a0 = s0 + wi * cfg.win_s
                    lz_spm = spike_lz(sp_m, a0, cfg.win_s, cfg.spike_bin_s, rng_m)
                    if np.isnan(lz_spm):
                        n_spm_win_dropped += 1
                    w_spm.append(lz_spm)
                    lz_sp = spike_lz(sp, a0, cfg.win_s, cfg.spike_bin_s, rng)
                    n_spike_win += 1
                    if np.isnan(lz_sp):
                        n_spike_win_dropped += 1
                    w_sp.append(lz_sp)
                    rows.append((m.mouse, a, int(m.trials.raw_row.to_numpy()[ti]), wi, -1, np.nan, np.nan, np.nan, lz_sp))
                    if not use_lfp:
                        continue
                    i0 = int(round((a0 + offset) * fs))
                    for ch in chans:
                        x = np.asarray(m.lfp[a][ch, i0:i0 + wn], dtype=float)
                        if len(x) < wn or x.std() == 0:
                            continue
                        lz, pe, se = lfp_measures(x, cfg, fs, rng)
                        w_lz.append(lz); w_pe.append(pe); w_se.append(se); n_win_lfp += 1
                        rows.append((m.mouse, a, int(m.trials.raw_row.to_numpy()[ti]), wi, int(ch), lz, pe, se, np.nan))
                for k, v in (("lz_norm", w_lz), ("perm_ent", w_pe), ("spec_ent", w_se), ("lz_spike", w_sp), ("lz_spike_matched", w_spm)):
                    trial_vals[k].append(float(np.nanmean(v)) if len(v) and np.isfinite(v).any() else np.nan)
                # whole segment (truncated at max_seg_s), same measures on the single long stretch
                L = int(round((s1 - s0) * fs))
                lz_whole = spike_lz(sp, s0, s1 - s0, cfg.spike_bin_s, rng)
                if np.isnan(lz_whole):
                    n_whole_dropped += 1
                trial_vals["lz_spike_whole"].append(lz_whole)
                wl, wp, ws = [], [], []
                if use_lfp:
                    i0 = int(round((s0 + offset) * fs))
                    for ch in chans:
                        x = np.asarray(m.lfp[a][ch, i0:i0 + L], dtype=float)
                        if len(x) < L or x.std() == 0:
                            continue
                        lz, pe, se = lfp_measures(x, cfg, fs, rng)
                        wl.append(lz); wp.append(pe); ws.append(se)
                for k, v in (("lz_norm_whole", wl), ("perm_ent_whole", wp), ("spec_ent_whole", ws)):
                    trial_vals[k].append(float(np.nanmean(v)) if len(v) else np.nan)
            if n_spike_win_dropped:
                run.warn(f"mouse {m.mouse} area {a}: {n_spike_win_dropped} of {n_spike_win} spike windows had a constant count series (no LZ) and were dropped")
            if n_spm_win_dropped or n_whole_dropped:
                run.warn(f"mouse {m.mouse} area {a}: constant-count spike series with no LZ, dropped from the trial mean: matched windows {n_spm_win_dropped} of {n_spike_win}, whole-segment {n_whole_dropped} of {len(ok)} trials")
            per_mouse.append({"mouse": m.mouse, "group": a, "n_trials": len(ok), "n_channels": len(chans), "n_windows_lfp": n_win_lfp,
                              "n_spike_windows": n_spike_win, "n_spike_windows_dropped_constant": n_spike_win_dropped,
                              "n_spike_windows_matched_dropped_constant": n_spm_win_dropped, "n_trials_spike_whole_dropped_constant": n_whole_dropped,
                              **{k: (float(np.nanmean(v)) if len(v) and np.isfinite(v).any() else np.nan) for k, v in trial_vals.items()}})
        print(f"mouse {m.mouse} done", flush=True)
    pm = pd.DataFrame(per_mouse)
    run.table(pm, "per_mouse.csv")
    run.table(pd.DataFrame(rows, columns=["mouse", "area", "raw_trial_row", "window", "channel", "lz_norm", "perm_ent", "spec_ent", "lz_spike"]),
              "complexity_windows.csv")
    summary = {}
    for col, lab in (("lz_norm", "LFP Lempel-Ziv / phase-randomised surrogate"), ("perm_ent", "LFP permutation entropy"),
                     ("spec_ent", "LFP spectral entropy"), ("lz_spike", "spike-count Lempel-Ziv / shuffled"),
                     ("lz_norm_whole", "WHOLE-segment LFP Lempel-Ziv / surrogate"), ("perm_ent_whole", "WHOLE-segment LFP permutation entropy"),
                     ("spec_ent_whole", "WHOLE-segment LFP spectral entropy"), ("lz_spike_whole", "WHOLE-segment spike-count Lempel-Ziv / shuffled"),
                     ("lz_spike_matched", "spike-count Lempel-Ziv / shuffled, unit counts matched across areas")):
        if pm.loc[pm[col].notna(), "mouse"].nunique() < 6:
            run.warn(f"{col}: fewer than 6 mice with a value; group table and figure not produced")
            continue
        gt = R.group_table(pm, col, n_boot=cfg.n_boot, seed=cfg.seed)
        run.table(gt, f"groups_{col}.csv")
        run.table(R.paired_table(pm, col, n_boot=cfg.n_boot, seed=cfg.seed), f"paired_{col}.csv")
        R.dots_figure(pm, col, lab, f"Q15 {lab}", str(run.dir / f"fig_{col}"), footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
        summary[col] = gt[["group", "n_mice", "estimate", "lo", "hi", "n_mice_highest"]].round(4).to_dict(orient="records")
    ck.finish()
    run.finish(summary=summary)


if __name__ == "__main__":
    main()
