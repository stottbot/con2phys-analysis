"""Q3: which region has the highest ripple-band event density? The spectra are saved first, then a detector is run.

The spectra (high-frequency power and the roll-off near 250 Hz per region) are saved before any detector, so that it is clear whether ripple-band events can
be told from noise. The detector follows the lab-style recipe of the Liu et al. 2022 consensus statement (band-pass, z-scored envelope, common-signal
subtraction) on the whole recording; events present in all regions at once are flagged and their fraction reported.
LFP is sampled at 500 Hz, so Nyquist = 250 Hz: the classic ripple band (~150-250 Hz) is at/beyond the top of the representable range. This script therefore
saves the spectra (spectra_by_mouse_area.csv, with per-channel curves in spectra_channels.npz) and only then runs a detector in a band that fits below Nyquist
(default 100-200 Hz, sensitivity 80-160 and 120-220). The detector output is a check that the numbers are not just noise:
every real density is shown next to the density from a phase-randomised copy of the same channel (noise floor), and "real minus noise floor" is a column.
Design defaults: Butterworth order 4 zero-phase band-pass; envelope = |Hilbert|; z-score by the channel's own mean/SD over the whole recording;
events = envelope z > thr, runs closer than merge_s merged first, then kept if >= min_dur_s; the analysed channel per region = the channel (of at most
max_channels evenly spaced) with the highest band power after subtracting the across-channel median (common-signal removal); density = events per minute.
Shared events: an event in one region is 'shared' if events exist within +-shared_win_s in both other regions.
Second path: detect_second_path counts events with a brick-wall FFT band-pass and an FFT analytic signal; counts are expected to be close, not identical.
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
class Q03Config(StrictConfig):
    fmt: str = "py"
    mice: str = ""
    max_channels: int = 12
    psd_win_s: float = 4.0
    bands: str = "100-200,80-160,120-220"      # first is the primary; all below 250 Hz Nyquist
    thresholds: str = "3.0,2.5,4.0"            # first is the primary
    min_dur_s: float = 0.015
    merge_s: float = 0.02
    min_peak_z: float = 0.0
    shared_win_s: float = 0.05
    shared_wins_s: str = "0.02,0.1"      # extra coincidence windows for the sensitivity check
    chance_shift_s: float = 37.7         # circular shift of the other areas' events for the chance baseline
    mains_notch: bool = True
    run_suffix: str = ""
    notch_hz: str = ""
    notch_q: float = 30.0
    n_surrogates: int = 5              # noise-floor copies per mouse-area
    n_boot: int = 10000
    seed: int = 0


def phase_randomize(x, rng):
    F = np.fft.rfft(x)
    ph = rng.uniform(0, 2 * np.pi, len(F))
    ph[0] = 0.0
    if len(x) % 2 == 0:
        ph[-1] = 0.0
    return np.fft.irfft(np.abs(F) * np.exp(1j * ph), n=len(x))


def detect(x, sos, thr, min_n, merge_n, peak_z=0.0):
    """returns event centre samples for a (already common-signal-subtracted) channel."""
    env = np.abs(signal.hilbert(signal.sosfiltfilt(sos, x)))
    z = (env - env.mean()) / env.std()
    above = z > thr
    d = np.diff(above.astype(int), prepend=0, append=0)
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    if len(st) == 0:
        return np.array([], int), float(env.mean())
    merged = [[st[0], en[0]]]
    for s, e in zip(st[1:], en[1:]):
        if s - merged[-1][1] < merge_n:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    merged = [(s, e) for s, e in merged if e - s >= min_n]
    if peak_z > 0:
        merged = [(s, e) for s, e in merged if z[s:e].max() > peak_z]
    return np.array([(s + e) // 2 for s, e in merged], dtype=int), float(env.mean())


def detect_second_path(x, fs, lo, hi, thr, min_n, merge_n, peak_z=0.0):
    """Second-path detector: brick-wall FFT band-pass, analytic signal built in the frequency domain, explicit run-length loop (no scipy filtering or hilbert)."""
    n = len(x)
    F = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / fs)
    F[(f < lo) | (f > hi)] = 0
    H = np.zeros(len(F))
    H[:] = 2.0
    H[0] = 1.0
    if n % 2 == 0:
        H[-1] = 1.0
    # build the full-length spectrum: positive frequencies doubled, negative zeroed
    full = np.zeros(n, dtype=complex)
    full[:len(F)] = F * H
    env = np.abs(np.fft.ifft(full))
    z = (env - env.mean()) / env.std()
    runs, start = [], None
    for i, v in enumerate(z > thr):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append([start, i]); start = None
    if start is not None:
        runs.append([start, n])
    merged = []
    for s, e in runs:
        if merged and s - merged[-1][1] < merge_n:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return len([1 for s, e in merged if e - s >= min_n and (peak_z <= 0 or max(z[s:e]) > peak_z)])


def main(cfg_dict=None):
    cfg = Q03Config.from_dict(cfg_dict)
    bands = [tuple(float(v) for v in b.split("-")) for b in cfg.bands.split(",")]
    thrs = [float(t) for t in cfg.thresholds.split(",")]
    fs = IO.LFP_FS
    run = R.Run("working", "q03_ripples" + cfg.run_suffix, "q03_ripples.py", cfg.to_dict(),
                notes="Spectra saved first; detector bands are below Nyquist (250 Hz); noise floor from phase-randomised copies.")
    rng = np.random.default_rng(cfg.seed)
    notch_list = [float(x) for x in cfg.notch_hz.split(",")] if cfg.notch_hz else []
    if notch_list:
        run.warn(f"SENSITIVITY: mains notch at {notch_list} Hz (Q={cfg.notch_q}) applied before channel choice, detection and noise floor")
    min_n, merge_n = int(round(cfg.min_dur_s * fs)), int(round(cfg.merge_s * fs))
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else None
    ck = CK.Checkpoint(run, cfg.to_dict(), "q03_ripples.py", mice)
    spec_rows, rows = ck.list(), ck.list()
    chan_curves, event_times = ck.dict(), ck.dict()
    for m in ck.mice(IO.all_mice, cfg.fmt):
        rng = np.random.default_rng([cfg.seed, m.mouse])
        LF.use_notched(m, cfg.mains_notch)
        for w in m.warnings:
            run.warn(f"mouse {m.mouse}: {w}")
        events = {}
        for a in IO.AREAS:
            lf = m.lfp[a]
            nch = lf.shape[0]
            chans = np.unique(np.linspace(0, nch - 1, min(cfg.max_channels, nch)).round().astype(int))
            X = np.asarray(lf[chans], dtype=float)
            # ---- spectra (before any detector)
            nper = int(cfg.psd_win_s * fs)
            f, P = signal.welch(X, fs=fs, nperseg=nper, axis=1)
            chan_curves[f"m{m.mouse}_a{a}_freq"] = f
            chan_curves[f"m{m.mouse}_a{a}_psd"] = P
            logP = np.log10(P + 1e-30).mean(0)
            for fi, v in zip(f, logP):
                spec_rows.append((m.mouse, a, float(fi), float(v)))
            hi = (f >= 150) & (f <= 240)
            lo = (f >= 20) & (f <= 40)
            top = (f >= 240) & (f < 250)
            ref = (f >= 200) & (f <= 210)
            slope = float(np.polyfit(np.log10(f[(f >= 120) & (f <= 240)]), logP[(f >= 120) & (f <= 240)], 1)[0])
            Xr = X - np.median(X, axis=0, keepdims=True)                  # common-signal subtraction
            fl = (np.abs(f - 120) >= 3) & (np.abs(f - 120) <= 6)
            line120 = float(logP[np.argmin(np.abs(f - 120))] - np.median(logP[fl]))
            for f0 in notch_list:
                bn, an = signal.iirnotch(f0, cfg.notch_q, fs)
                Xr = signal.filtfilt(bn, an, Xr, axis=1)
            for b_i, (blo, bhi) in enumerate(bands):
                sos = signal.butter(4, [blo, bhi], btype="bandpass", fs=fs, output="sos")
                power = [np.mean(signal.sosfiltfilt(sos, x) ** 2) for x in Xr]
                best = int(np.argmax(power))
                for thr in thrs:
                    if not (b_i == 0 or thr == thrs[0]):
                        continue                                          # sensitivity: vary band OR threshold, not both
                    ev, _ = detect(Xr[best], sos, thr, min_n, merge_n, cfg.min_peak_z)
                    n2 = detect_second_path(Xr[best], fs, blo, bhi, thr, min_n, merge_n, cfg.min_peak_z) if (b_i == 0 and thr == thrs[0]) else np.nan
                    sur = []
                    for _ in range(cfg.n_surrogates):
                        e2, _ = detect(phase_randomize(Xr[best], rng), sos, thr, min_n, merge_n, cfg.min_peak_z)
                        sur.append(len(e2))
                    dur_min = X.shape[1] / fs / 60
                    all_ch = [len(detect(x, sos, thr, min_n, merge_n, cfg.min_peak_z)[0]) / dur_min for x in Xr]
                    rows.append({"mouse": m.mouse, "group": a, "band": f"{blo:g}-{bhi:g}", "thr": thr, "best_channel": int(chans[best]),
                                 "density_per_min": len(ev) / dur_min, "noise_floor_per_min": float(np.mean(sur)) / dur_min,
                                 "density_minus_floor": (len(ev) - float(np.mean(sur))) / dur_min, "density_mean_all_channels": float(np.mean(all_ch)),
                                 "n_events": len(ev), "n_events_second_path": n2, "recording_min": dur_min, "line_noise_120hz_log10_over_flanks": line120,
                                 "psd_high_over_low": float(10 ** (logP[hi].mean() - logP[lo].mean())),
                                 "psd_240_250_over_200_210": float(10 ** (logP[top].mean() - logP[ref].mean())), "loglog_slope_120_240": slope})
                    if b_i == 0 and thr == thrs[0]:
                        events[a] = ev / fs
        def _shared(e, others_ev, win):
            sh = np.ones(len(e), bool)
            for oe in others_ev:
                idx = np.searchsorted(oe, e)
                dl = np.abs(oe[np.clip(idx, 0, len(oe) - 1)] - e)
                dr = np.abs(oe[np.clip(idx - 1, 0, len(oe) - 1)] - e)
                sh &= np.minimum(dl, dr) <= win
            return float(sh.mean())
        wins = sorted({cfg.shared_win_s, *[float(x) for x in cfg.shared_wins_s.split(",") if x]})
        for a in IO.AREAS:
            others = [o for o in IO.AREAS if o != a]
            e = events.get(a, np.array([]))
            event_times[f"m{m.mouse}_a{a}"] = e
            upd = {}
            if len(e) and all(len(events.get(o, [])) for o in others):
                oe = [events[o] for o in others]
                shifted = [np.sort((events[o] + cfg.chance_shift_s) % m.duration_s) for o in others]
                for win in wins:
                    upd[f"frac_shared_win{int(round(win * 1000))}ms"] = _shared(e, oe, win)
                    upd[f"frac_shared_chance_win{int(round(win * 1000))}ms"] = _shared(e, shifted, win)
                upd["frac_events_shared_all_areas"] = upd[f"frac_shared_win{int(round(cfg.shared_win_s * 1000))}ms"]
                upd["frac_shared_minus_chance"] = upd["frac_events_shared_all_areas"] - upd[f"frac_shared_chance_win{int(round(cfg.shared_win_s * 1000))}ms"]
            else:
                run.warn(f"mouse {m.mouse} area {a}: no events in this area or another area; shared fraction NaN")
                upd["frac_events_shared_all_areas"] = np.nan
            for r in rows:
                if r["mouse"] == m.mouse and r["group"] == a and r["band"] == f"{bands[0][0]:g}-{bands[0][1]:g}" and r["thr"] == thrs[0]:
                    r.update(upd)
        print(f"mouse {m.mouse} done", flush=True)
    pm = pd.DataFrame(rows)
    run.table(pm, "per_mouse_all.csv")
    run.table(pd.DataFrame(spec_rows, columns=["mouse", "area", "freq_hz", "mean_log10_psd_over_channels"]), "spectra_by_mouse_area.csv")
    np.savez_compressed(run.dir / "spectra_channels.npz", **chan_curves)
    np.savez_compressed(run.dir / "event_times_primary.npz", **event_times)          # detected event centres (s) per mouse and area, primary band and threshold
    summary = {}
    prim = pm[(pm.band == f"{bands[0][0]:g}-{bands[0][1]:g}") & (pm.thr == thrs[0])]
    for col, lab in (("density_per_min", "ripple-band event density (per min)"), ("density_minus_floor", "density minus phase-randomised noise floor (per min)"),
                     ("noise_floor_per_min", "noise-floor density (per min)"), ("frac_events_shared_all_areas", "fraction of events shared by all 3 areas"),
                     ("frac_shared_minus_chance", "shared fraction minus shifted-events chance"),
                     ("psd_high_over_low", "PSD 150-240 Hz over 20-40 Hz"), ("psd_240_250_over_200_210", "PSD 240-250 Hz over 200-210 Hz (roll-off)"),
                     ("loglog_slope_120_240", "log-log PSD slope, 120-240 Hz")):
        if prim.loc[prim[col].notna(), "mouse"].nunique() < 6:
            run.warn(f"{col}: fewer than 6 mice with a value; group table and figure not produced")
            continue
        gt = R.group_table(prim, col, n_boot=cfg.n_boot, seed=cfg.seed)
        run.table(gt, f"groups_{col}.csv")
        R.dots_figure(prim, col, lab, f"Q3 {lab}, band {bands[0][0]:g}-{bands[0][1]:g} Hz, z>{thrs[0]}", str(run.dir / f"fig_{col}"), footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
        summary[col] = gt[["group", "n_mice", "estimate", "lo", "hi", "n_mice_highest"]].round(4).to_dict(orient="records")
    for (band, thr), sub in pm.groupby(["band", "thr"]):
        if (band, thr) == (f"{bands[0][0]:g}-{bands[0][1]:g}", thrs[0]):
            continue
        if sub.loc[sub.density_per_min.notna(), "mouse"].nunique() < 6:
            run.warn(f"density band {band} thr {thr}: fewer than 6 mice with a value; not summarised")
            continue
        gt = R.group_table(sub, "density_per_min", n_boot=cfg.n_boot, seed=cfg.seed)
        run.table(gt, f"groups_density_band{band}_thr{thr}.csv")
        summary[f"density_band{band}_thr{thr}"] = gt[["group", "n_mice", "estimate", "lo", "hi", "n_mice_highest"]].round(4).to_dict(orient="records")
    p2 = prim.dropna(subset=["n_events_second_path"])
    rel = (p2.n_events - p2.n_events_second_path).abs() / p2.n_events.clip(lower=1)
    ck.finish()
    run.finish(second_path_detector_relative_event_count_difference={"median": float(rel.median()), "max": float(rel.max()), "n_mouse_areas": int(len(rel))},
               second_path_note="independent detector (brick-wall FFT band-pass, FFT analytic signal, explicit run-length loop) on the same channel; counts are expected to be "
                                "close, not identical, because the filter shapes differ",
               summary=summary)


if __name__ == "__main__":
    main()
