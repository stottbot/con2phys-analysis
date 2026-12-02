"""Q3 with an absolute amplitude threshold shared by the three Regions of a mouse.

If ripple density is meant to include amplitude, a per-channel z-score hides it: q03_ripples.py z-scores each channel by its own mean and SD, so overall
amplitude cancels within a Region. Here the thresholds are in signal units and are the same for all three Regions of a mouse: the ripple-band envelopes of
the three Regions' channels are pooled, and
    event = envelope > pooled mean + thr_sd * pooled SD, runs closer than merge_s merged, kept if >= min_dur_s and if the peak > pooled mean + peak_sd * pooled SD
(the van der Meer lab's ripple detection rules: 140-220 Hz, 3 SD threshold, 25 ms minimum, 5 SD peak; min_dur_s 0.026 = 13 samples
at 500 Hz, because 0.025 rounds to 12 samples = 24 ms). Channel per Region = the one with the most band power after subtracting the across-channel median,
as in q03_ripples.py. Density = events per minute. The per-channel z version (same rules, own mean and SD) is computed beside it for comparison.
Noise floor: the same absolute thresholds applied to phase-randomised copies of each channel (same spectrum, no events by construction).
Second path: brick-wall FFT band-pass and FFT analytic signal with the same absolute thresholds (counts close, not identical: filter shapes differ).
Mouse-level CIs (bootstrap over mice). The script reports estimates and confidence intervals and does not pick an answer.
Run: python q03_shared_threshold.py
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
from con2phys_config import StrictConfig  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Q03SharedConfig(StrictConfig):
    fmt: str = "py"
    mice: str = ""
    max_channels: int = 12
    band: str = "140-220"
    thr_sd: float = 3.0                # lab rule
    peak_sd: float = 5.0               # lab rule
    min_dur_s: float = 0.026           # lab rule 25 ms; 13 samples at 500 Hz
    merge_s: float = 0.02
    mains_notch: bool = True           # script default of q03_ripples.py (mains harmonics at 180 Hz sit inside the band)
    n_surrogates: int = 3
    run_suffix: str = ""
    n_boot: int = 10000
    seed: int = 0


def envelope(x, sos):
    return np.abs(signal.hilbert(signal.sosfiltfilt(sos, x)))


def envelope_fft(x, fs, lo, hi):
    n = len(x)
    F = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / fs)
    F[(f < lo) | (f > hi)] = 0
    H = np.full(len(F), 2.0)
    H[0] = 1.0
    if n % 2 == 0:
        H[-1] = 1.0
    full = np.zeros(n, dtype=complex)
    full[:len(F)] = F * H
    return np.abs(np.fft.ifft(full))


def events_abs(env, thr, peak, min_n, merge_n):
    """(start, end) sample pairs: env > thr, merged within merge_n, lasting >= min_n, peak > peak (all in signal units)."""
    above = env > thr
    d = np.diff(above.astype(int), prepend=0, append=0)
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    if len(st) == 0:
        return []
    merged = [[st[0], en[0]]]
    for s, e in zip(st[1:], en[1:]):
        if s - merged[-1][1] < merge_n:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if e - s >= min_n and env[s:e].max() > peak]


def phase_randomize(x, rng):
    F = np.fft.rfft(x)
    ph = rng.uniform(0, 2 * np.pi, len(F))
    ph[0] = 0.0
    if len(x) % 2 == 0:
        ph[-1] = 0.0
    return np.fft.irfft(np.abs(F) * np.exp(1j * ph), n=len(x))


def main(cfg_dict=None):
    cfg = Q03SharedConfig.from_dict(cfg_dict)
    lo, hi = (float(v) for v in cfg.band.split("-"))
    fs = IO.LFP_FS
    run = R.Run("working", "q03_shared_threshold" + cfg.run_suffix, "q03_shared_threshold.py", cfg.to_dict(),
                notes="Absolute threshold shared by the three Regions of a mouse (pooled ripple-band envelope); per-channel z version beside it.")
    min_n, merge_n = int(round(cfg.min_dur_s * fs)), int(round(cfg.merge_s * fs))
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else None
    ck = CK.Checkpoint(run, cfg.to_dict(), "q03_shared_threshold.py", mice)
    rows = ck.list()
    for m in ck.mice(IO.all_mice, cfg.fmt):
        rng = np.random.default_rng([cfg.seed, m.mouse])
        LF.use_notched(m, cfg.mains_notch)
        for w in m.warnings:
            run.warn(f"mouse {m.mouse}: {w}")
        x_best, chan_best = {}, {}
        for a in IO.AREAS:
            lf = m.lfp[a]
            nch = lf.shape[0]
            chans = np.unique(np.linspace(0, nch - 1, min(cfg.max_channels, nch)).round().astype(int))
            X = np.asarray(lf[chans], dtype=float)
            Xr = X - np.median(X, axis=0, keepdims=True)                  # common-signal subtraction, as in q03_ripples.py
            power = [np.mean(signal.sosfiltfilt(sos, x) ** 2) for x in Xr]
            best = int(np.argmax(power))
            x_best[a], chan_best[a] = Xr[best], int(chans[best])
        env = {a: envelope(x_best[a], sos) for a in IO.AREAS}
        if len({len(e) for e in env.values()}) != 1:
            run.warn(f"mouse {m.mouse}: Regions have different LFP lengths {[len(env[a]) for a in IO.AREAS]}; pooled statistics weight Regions by length")
        pooled = np.concatenate([env[a] for a in IO.AREAS])
        mu, sd = float(pooled.mean()), float(pooled.std())
        thr, peak = mu + cfg.thr_sd * sd, mu + cfg.peak_sd * sd
        pooled2 = np.concatenate([envelope_fft(x_best[a], fs, lo, hi) for a in IO.AREAS])   # second path has its own pooled statistics
        mu2, sd2 = float(pooled2.mean()), float(pooled2.std())
        for a in IO.AREAS:
            e = env[a]
            dur_min = len(e) / fs / 60
            ev = events_abs(e, thr, peak, min_n, merge_n)
            own_mu, own_sd = float(e.mean()), float(e.std())
            ev_own = events_abs(e, own_mu + cfg.thr_sd * own_sd, own_mu + cfg.peak_sd * own_sd, min_n, merge_n)
            sur = [len(events_abs(envelope(phase_randomize(x_best[a], rng), sos), thr, peak, min_n, merge_n)) for _ in range(cfg.n_surrogates)]
            e2 = envelope_fft(x_best[a], fs, lo, hi)
            n2 = len(events_abs(e2, mu2 + cfg.thr_sd * sd2, mu2 + cfg.peak_sd * sd2, min_n, merge_n))
            rows.append({"mouse": m.mouse, "group": a, "best_channel": chan_best[a], "recording_min": dur_min,
                         "density_shared_per_min": len(ev) / dur_min, "noise_floor_shared_per_min": float(np.mean(sur)) / dur_min,
                         "density_shared_minus_floor": (len(ev) - float(np.mean(sur))) / dur_min,
                         "density_own_z_per_min": len(ev_own) / dur_min,
                         "n_events_shared": len(ev), "n_events_shared_second_path": n2, "n_events_own_z": len(ev_own),
                         "env_mean": own_mu, "env_sd": own_sd, "pooled_mean": mu, "pooled_sd": sd, "shared_threshold": thr, "shared_peak_threshold": peak,
                         "mean_event_peak_shared": float(np.mean([e[s:t].max() for s, t in ev])) if ev else np.nan,
                         "time_above_shared_threshold_pct": float(100 * np.mean(e > thr))})
            if not ev:
                run.warn(f"mouse {m.mouse} Region {a}: no events at the shared threshold (density 0; mean event peak is NaN)")
        print(f"mouse {m.mouse} done", flush=True)
    pm = pd.DataFrame(list(rows))
    run.table(pm, "per_mouse.csv")
    summary = {}
    for col, lab in (("density_shared_per_min", "ripple events per minute, threshold shared across Regions"),
                     ("density_shared_minus_floor", "events per minute minus phase-randomised floor, shared threshold"),
                     ("density_own_z_per_min", "ripple events per minute, each channel's own threshold"),
                     ("env_mean", "mean 140-220 Hz envelope (LFP units as released)")):
        gt = R.group_table(pm, col, n_boot=cfg.n_boot, seed=cfg.seed)
        run.table(gt, f"groups_{col}.csv")
        run.table(R.paired_table(pm, col, n_boot=cfg.n_boot, seed=cfg.seed), f"paired_{col}.csv")
        R.dots_figure(pm, col, lab, "", str(run.dir / f"fig_{col}"), footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
        summary[col] = gt[["group", "n_mice", "estimate", "lo", "hi", "n_mice_highest"]].round(4).to_dict(orient="records")
    rel = (pm.n_events_shared - pm.n_events_shared_second_path).abs() / pm.n_events_shared.clip(lower=1)
    ck.finish()
    run.finish(second_path_relative_event_count_difference={"median": float(rel.median()), "max": float(rel.max()), "n_mouse_regions": int(len(rel))},
               second_path_note="brick-wall FFT band-pass and FFT analytic signal with its own pooled thresholds; counts close, not identical",
               summary=summary)


if __name__ == "__main__":
    main()
