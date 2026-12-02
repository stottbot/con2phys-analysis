"""Is time zero the same for spikes, LFP and trials? (the 'three time zeros' pitfall)

Read-only on the data. Two independent tests per mouse, written to a new run folder under
D:/analysis/con2phys/working/phase2_alignment/ (append-only), with a receipt and every warning.

Test A, spikes vs trials: shift the trial event times (stim_start, outcome) over +-SHIFT_MAX_S and measure
  the population spike response around the shifted event (paired t of post - pre rate across trials).
  If clocks agree, |t| peaks at shift 0.
Test B, spikes vs LFP: per area, cross-correlate the area's population spike count (BIN_S bins) with the
  mean gamma-band LFP envelope (bins aligned to LFP sample 0) over +-LAG_MAX_S. If clocks agree the
  peak sits at lag 0. Spikes before LFP time 0 are dropped and counted.
Both tests describe evidence, they do not correct anything. Offsets found are reported, not applied.
"""
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy import signal

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_paths as P  # noqa: E402

# ---- config: every choice exposed ------------------------------------------------------------
FMT = "py"
N_MICE = 18
AREAS = (1, 2, 3)
LFP_FS = 500.0
BIN_S = 0.1                 # spike/LFP-envelope bin for test B
GAMMA_BAND_HZ = (30.0, 80.0)   # LFP envelope band for test B
LFP_CHANNEL_STEP = 3        # use every Nth channel of an area (keeps I/O and run time low)
LAG_MAX_S = 20.0
DETREND_WIN_S = 60.0        # subtract a moving average of this length from both series
SHIFT_MAX_S = 20.0
SHIFT_STEP_S = 0.25
PRE_S, POST_S = 0.5, 0.5    # windows around a (shifted) event for test A
EVENTS = ("stim_start", "outcome")
# ----------------------------------------------------------------------------------------------

warnings = []


def warn(mouse, msg):
    w = f"mouse {mouse}: {msg}"
    warnings.append(w)
    print("WARNING:", w, flush=True)


def valid_trials(tr, m):
    """Complete trials with sane ordering; the exclusions are counted and reported."""
    cols = ["trial_start", "stim_start", "outcome", "trial_end"]
    n0 = len(tr)
    ok = tr[cols].notna().all(axis=1)
    ok &= (tr["trial_start"] <= tr["stim_start"]) & (tr["stim_start"] <= tr["outcome"]) & (tr["outcome"] <= tr["trial_end"])
    from con2phys_io import MAX_PLAUSIBLE_SEGMENT_S as _MAXSEG
    with np.errstate(invalid="ignore"):
        ok &= ~(((tr["stim_start"] - tr["trial_start"]) > _MAXSEG) | ((tr["outcome"] - tr["stim_start"]) > _MAXSEG) | ((tr["trial_end"] - tr["outcome"]) > _MAXSEG))
    n_bad = int((~ok).sum())
    if n_bad:
        warn(m, f"{n_bad} of {n0} trials excluded from alignment test (NaN or times out of order)")
    return tr[ok].reset_index(drop=True), n_bad


def test_a(spikes, tr):
    """Return {event: (shifts, |t| per shift)} using a population (all units) response."""
    out = {}
    shifts = np.arange(-SHIFT_MAX_S, SHIFT_MAX_S + 1e-9, SHIFT_STEP_S)
    for ev in EVENTS:
        t0 = tr[ev].to_numpy()
        tvals = np.full(len(shifts), np.nan)
        for i, s in enumerate(shifts):
            e = t0 + s
            post = np.searchsorted(spikes, e + POST_S) - np.searchsorted(spikes, e)
            pre = np.searchsorted(spikes, e) - np.searchsorted(spikes, e - PRE_S)
            d = (post / POST_S) - (pre / PRE_S)
            sd = d.std(ddof=1)
            tvals[i] = d.mean() / (sd / np.sqrt(len(d))) if sd > 0 else np.nan
        out[ev] = (shifts, tvals)
    return out


def gamma_envelope_100ms(lfp, n_bins):
    sos = signal.butter(4, GAMMA_BAND_HZ, btype="bandpass", fs=LFP_FS, output="sos")
    chans = range(0, lfp.shape[0], LFP_CHANNEL_STEP)
    env = np.zeros(n_bins)
    step = int(round(BIN_S * LFP_FS))
    for c in chans:
        x = np.asarray(lfp[c], dtype=np.float64)
        e = np.abs(signal.hilbert(signal.sosfiltfilt(sos, x - x.mean())))
        e = e[: n_bins * step].reshape(n_bins, step).mean(axis=1)
        env += e
    return env / len(list(chans))


def detrend(x):
    w = int(DETREND_WIN_S / BIN_S)
    k = np.ones(w) / w
    y = x - np.convolve(x, k, mode="same") / np.convolve(np.ones_like(x), k, mode="same")
    return (y - y.mean()) / (y.std() if y.std() > 0 else 1.0)


def xcorr_lags(a, b):
    """corr(a[i], b[i+L]) for L in +-LAG_MAX_S; positive L = b lags a."""
    n = len(a)
    full = signal.correlate(b, a, mode="full", method="fft") / n
    mid = n - 1
    L = int(LAG_MAX_S / BIN_S)
    lags = np.arange(-L, L + 1)
    return lags * BIN_S, full[mid - L: mid + L + 1]


def main():
    run = P.make_run_dir("working", "phase2_alignment")
    print("run folder:", run, flush=True)
    rows_a, rows_b = [], []
    for m in range(1, N_MICE + 1):
        d = P.mouse_data_dir(m, FMT)
        ba = np.load(d / "brain_area.npy", allow_pickle=True).item()
        cid, area = np.asarray(ba["cluster_id"]), np.asarray(ba["brain_area"])
        cl = np.load(d / "clusters.npy")
        sp = np.load(d / "spikes.npy")
        tr = pd.read_csv(d / "trial_data.csv")
        vt, n_bad = valid_trials(tr, m)
        # Test A
        res = test_a(sp, vt)
        for ev, (shifts, tv) in res.items():
            at0 = float(tv[np.argmin(np.abs(shifts))])
            best = int(np.nanargmax(np.abs(tv)))
            rows_a.append({"mouse": m, "event": ev, "n_trials": len(vt), "n_trials_excluded": n_bad,
                           "t_at_shift0": at0, "best_shift_s": float(shifts[best]), "t_at_best": float(tv[best]),
                           "abs_t0_over_abs_tbest": abs(at0) / abs(tv[best]) if tv[best] else np.nan})
        # Test B
        for a in AREAS:
            lfp = np.load(d / f"lfp_{a}.npy", mmap_mode="r")
            n_bins = int(lfp.shape[1] / LFP_FS / BIN_S)
            spk = sp[np.isin(cl, cid[area == a])]
            n_neg = int((spk < 0).sum())
            hist = np.histogram(spk[spk >= 0], bins=n_bins, range=(0, n_bins * BIN_S))[0].astype(float)
            env = gamma_envelope_100ms(lfp, n_bins)
            lags, cc = xcorr_lags(detrend(hist), detrend(env))
            best = int(np.argmax(np.abs(cc)))
            rows_b.append({"mouse": m, "area": a, "n_units": int((area == a).sum()), "n_spikes_dropped_negative_time": n_neg,
                           "corr_at_lag0": float(cc[len(cc) // 2]), "best_lag_s": float(lags[best]),
                           "corr_at_best": float(cc[best]),
                           "abs_corr0_over_abs_corr_best": abs(float(cc[len(cc) // 2])) / abs(float(cc[best]))})
            print(f"mouse {m} area {a}: corr@0 {cc[len(cc)//2]:+.3f}  best lag {lags[best]:+.1f} s (corr {cc[best]:+.3f})", flush=True)
        for r in rows_a[-len(EVENTS):]:
            print(f"mouse {m} trials/{r['event']}: t@0 {r['t_at_shift0']:+.1f}, best shift {r['best_shift_s']:+.2f} s (t {r['t_at_best']:+.1f})", flush=True)
    adf, bdf = pd.DataFrame(rows_a), pd.DataFrame(rows_b)
    adf.to_csv(run / "test_a_spikes_vs_trials.csv", index=False)
    bdf.to_csv(run / "test_b_spikes_vs_lfp.csv", index=False)
    try:
        gh = subprocess.run(["git", "-c", "safe.directory=*", "-C", "D:/code/Github_repositories/con2phys-code", "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    except Exception as e:
        gh = f"unavailable: {e}"
    (run / "receipt.json").write_text(json.dumps({
        "script": "phase2_alignment_check.py", "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "code_git_hash": gh,
        "config": {k: v for k, v in globals().items() if k.isupper() and not k.startswith("_")},
        "n_warnings": len(warnings), "warnings": warnings}, indent=2, default=str))
    print("done | receipt:", run / "receipt.json")


if __name__ == "__main__":
    main()
