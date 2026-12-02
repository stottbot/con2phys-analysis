"""Q6 (directed): amplitude cross-correlation between the regions' band-limited LFP envelopes.

Method after Adhikari et al. 2010 as used in Catanese, Carmichael and van der Meer 2016 (J Neurophysiol) and Carmichael, Yuen and van der Meer 2019 (bioRxiv):
band-pass the LFP, take the instantaneous amplitude (Hilbert envelope), rank-transform the envelopes (Catanese et al. 2016), cross-correlate over
+-max_lag_ms, and take the lag of the peak. A peak at a positive lag means the first region leads (its envelope comes earlier).
The script reports estimates and confidence intervals and does not pick an answer.
Per mouse and region pair, on the Q5 pipeline (outlier-power channels dropped and averaged, artifact windows left out, mains notched):
  1. band-pass (zero-phase Butterworth, so filtering adds no lag) -> Hilbert envelope -> rank over the good samples -> z-score. A raw-amplitude version is
     kept as a sensitivity column (Carmichael et al. 2019 used raw amplitudes).
  2. normalised cross-correlation r(k) over all lags with an FFT, counting only samples that are good at both ends of the lag; peak lag = argmax r(k) within
     +-max_lag_ms, refined by a parabola through the three samples around it (the LFP is 500 Hz = 2 ms per sample, so a lag below 2 ms is an interpolated
     estimate below the sampling step). Zero-lag r is the non-directional amplitude correlation.
  3. asymmetry = mean r over lags +1..+asym_ms minus mean r over -asym_ms..-1 (positive = first region leads); needs no peak, so it also works when the peak is flat.
  4. null: the same peak r found at n_surr random lags 20 s or more away (the envelope pair is then unrelated but keeps its slow structure). This is a lag-shift
     surrogate, not the Fourier-phase shuffle of Catanese et al. 2016 (cheaper on a session of 1-3 million samples).
Second path: r(k) at three lags recomputed from explicit sample sums (no FFT) must agree to 1e-8. Self-test: a delayed shared envelope must give a peak at the delay.
Checkpointed per mouse. Run: python q06_amplitude_xcorr.py
"""
import dataclasses
import itertools
import sys

import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy import fft as sfft

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_checkpoint as CK  # noqa: E402
import con2phys_io as IO  # noqa: E402
import con2phys_lfp as LF  # noqa: E402
import con2phys_results as R  # noqa: E402
import con2phys_throttle as TH  # noqa: E402
import q05_lfp_wpli as Q5  # noqa: E402  (clean_signal and robust_z: one definition of the cleaning)
from con2phys_config import StrictConfig  # noqa: E402

PAIRS = [(1, 2), (1, 3), (2, 3)]
OFFERED = ["1>2", "3>2", "3>1"]      # the directions the questionnaire offers for Q6


@dataclasses.dataclass(frozen=True)
class AxcConfig(StrictConfig):
    fmt: str = "py"
    mice: str = ""
    bands: str = "theta_4_10=4-10,theta_7_10=7-10,beta_15_25=15-25,lowgamma_45_65=45-65,highgamma_70_90=70-90"
    filter_order: int = 4              # Butterworth order per direction; applied forward and backward (zero phase)
    max_lag_ms: float = 100.0          # search window for the peak (Carmichael 2019 used +-100 ms; Catanese 2016 +-50 ms)
    asym_ms: float = 20.0              # lags 1..asym_ms on each side for the asymmetry
    n_surr: int = 200                  # random-lag surrogates per mouse, pair and band
    surr_min_shift_s: float = 20.0
    win_s: float = 2.0
    chan_mad_z: float = 3.0            # same as q05_lfp_wpli
    win_mad_z: float = 5.0             # same as q05_lfp_wpli
    mains_notch: bool = True
    run_suffix: str = ""
    n_boot: int = 10000
    seed: int = 0


def envelope(x, fs, lo, hi, order):
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, x)
    n = len(y)
    return np.abs(signal.hilbert(y, N=sfft.next_fast_len(n))[:n])


def prep(env, good, rank):
    """z-score the envelope over the good samples (rank-transformed first when rank is True); bad samples set to 0."""
    v = env[good]
    if rank:
        v = stats.rankdata(v)
    v = (v - v.mean()) / v.std()
    out = np.zeros(len(env))
    out[good] = v
    return out


def xcorr_all(x, y, good):
    """r(k) for every lag k in -(n-1)..(n-1): mean over t of x[t] y[t+k] on samples good at both ends. x, y are z-scored over good samples (0 elsewhere).
    Positive k: y at a LATER time than x, i.e. x leads. Returns (lags, r, count)."""
    n = len(x)
    num = signal.fftconvolve(y, x[::-1], mode="full")
    m = good.astype(float)
    cnt = signal.fftconvolve(m, m[::-1], mode="full")
    lags = np.arange(-(n - 1), n)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num / np.where(cnt > 0.5, cnt, np.nan)
    return lags, r, cnt


def peak_lag(r_win, lags_win, fs):
    """Lag (ms) of the maximum of r in the window; parabolic refinement unless the maximum is on the edge. Returns (lag_ms, r_peak, was_on_edge)."""
    k = int(np.nanargmax(r_win))
    edge = k == 0 or k == len(r_win) - 1
    lag = float(lags_win[k])
    if not edge and np.all(np.isfinite(r_win[k - 1:k + 2])):
        a, b, c = r_win[k - 1], r_win[k], r_win[k + 1]
        den = a - 2 * b + c
        if den < 0:
            lag += 0.5 * (a - c) / den
    return 1000.0 * lag / fs, float(r_win[k]), edge


def pair_stats(zi, zj, good, fs, cfg, rng, n_surr):
    L = int(round(cfg.max_lag_ms * fs / 1000.0))
    A = max(1, int(round(cfg.asym_ms * fs / 1000.0)))
    n = len(zi)
    lags, r, cnt = xcorr_all(zi, zj, good)
    c0 = n - 1
    win = slice(c0 - L, c0 + L + 1)
    lag_ms, rpk, edge = peak_lag(r[win], lags[win], fs)
    pos = np.nanmean(r[c0 + 1:c0 + A + 1])
    neg = np.nanmean(r[c0 - A:c0])
    out = {"lag_ms": lag_ms, "peak_r": rpk, "r0": float(r[c0]), "asym": float(pos - neg), "edge": bool(edge)}
    # null: peak r in a +-L window around random lags far from zero, with at least 60 s of overlapping good samples
    minshift = int(cfg.surr_min_shift_s * fs)
    ok = np.flatnonzero((np.abs(lags) >= minshift) & (np.abs(lags) <= n - 1 - L - 1) & (cnt >= 60 * fs))
    if len(ok) < 10 or n_surr <= 0:
        out.update(null_mean=np.nan, null_sd=np.nan, z_peak=np.nan, p_peak=np.nan, n_null=0)
        return out, (lags, r, cnt)
    pick = rng.choice(ok, size=n_surr, replace=True)
    null = np.array([np.nanmax(r[k - L:k + L + 1]) for k in pick])
    out.update(null_mean=float(null.mean()), null_sd=float(null.std(ddof=1)), z_peak=float((rpk - null.mean()) / null.std(ddof=1)),
               p_peak=float((1 + np.sum(null >= rpk)) / (n_surr + 1)), n_null=int(n_surr))
    return out, (lags, r, cnt)


def self_test(seed=3, delay_ms=12.0):
    """A shared slow envelope drives two band-limited noises; i's copy comes delay_ms earlier. The peak must land near +delay_ms (first leads)."""
    fs = 500.0
    rng = np.random.default_rng(seed)
    n = int(fs * 300)
    slow = signal.sosfiltfilt(signal.butter(2, 1.5, btype="low", fs=fs, output="sos"), rng.standard_normal(n + 200))
    slow = np.exp(slow / slow.std())
    d = int(round(delay_ms * fs / 1000.0))
    ai, aj = slow[100:100 + n], slow[100 - d:100 - d + n]       # aj[t] = slow[t - d]: j is later, i leads
    car = lambda: signal.sosfiltfilt(signal.butter(4, [45, 65], btype="bandpass", fs=fs, output="sos"), rng.standard_normal(n))
    xi, xj = ai * car(), aj * car()
    good = np.ones(n, dtype=bool)
    ei, ej = envelope(xi, fs, 45, 65, 4), envelope(xj, fs, 45, 65, 4)
    cfg = AxcConfig()
    out, _ = pair_stats(prep(ei, good, True), prep(ej, good, True), good, fs, cfg, np.random.default_rng(1), 50)
    assert abs(out["lag_ms"] - delay_ms) < 3.0 and out["asym"] > 0, f"amplitude xcorr self-test failed: {out}"
    return out["lag_ms"], delay_ms


def main(cfg_dict=None):
    cfg = AxcConfig.from_dict(cfg_dict)
    TH.lower_priority()
    BANDS = {kv.split("=")[0]: tuple(float(v) for v in kv.split("=")[1].split("-")) for kv in cfg.bands.split(",")}
    fs = IO.LFP_FS
    st = self_test()
    nper, nover = int(cfg.win_s * fs), int(cfg.win_s * fs) // 2
    hop = nper - nover
    run = R.Run("working", "q06_amplitude_xcorr" + cfg.run_suffix, "q06_amplitude_xcorr.py", cfg.to_dict(),
                notes=f"Q6 amplitude cross-correlation (Adhikari 2010; Catanese 2016; Carmichael 2019) on the Q5-cleaned, notched LFP. Self-test peak {st[0]:.1f} ms vs true {st[1]:.1f} ms. Surrogate = random lag shift, not Fourier-phase shuffle.")
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else None
    ck = CK.Checkpoint(run, cfg.to_dict(), "q06_amplitude_xcorr.py", mice)
    pair_rows, dire_rows, ccf_rows = ck.list(), ck.list(), ck.list()
    cks = ck.state(max_diff=0.0, n_edge=0, n_total=0)
    for m in ck.mice(IO.all_mice, cfg.fmt):
        rng = np.random.default_rng([cfg.seed, m.mouse])
        LF.use_notched(m, cfg.mains_notch)
        for w_ in m.warnings:
            run.warn(f"mouse {m.mouse}: {w_}")
        sig, nch, nkeep = {}, {}, {}
        for a in IO.AREAS:
            sig[a], nch[a], nkeep[a] = Q5.clean_signal(m.lfp[a], fs, cfg.chan_mad_z)
            if nkeep[a] < 0.75 * nch[a]:
                run.warn(f"mouse {m.mouse} region {a}: {nch[a] - nkeep[a]} of {nch[a]} channels dropped as power outliers")
        n = min(len(s) for s in sig.values())
        sig = {a: sig[a][:n] for a in IO.AREAS}
        # artifact windows: the same rule as q05_lfp_wpli (broadband power of either region more than win_mad_z robust SDs above its median window power)
        bad_w = None
        for a in IO.AREAS:
            _, _, Z = signal.stft(sig[a], fs=fs, window="hann", nperseg=nper, noverlap=nover, detrend="constant", boundary=None, padded=False)
            f_ = np.fft.rfftfreq(nper, 1 / fs)
            b = (f_ >= 1) & (f_ <= 100)
            lp = np.log10((np.abs(Z[b]) ** 2).sum(axis=0))
            bw = Q5.robust_z(lp) > cfg.win_mad_z
            bad_w = bw if bad_w is None else (bad_w | bw)
        good = np.ones(n, dtype=bool)
        for w in np.flatnonzero(bad_w):
            good[w * hop:w * hop + nper] = False
        frac_out = float(1 - good.mean())
        if frac_out > 0.20:
            run.warn(f"mouse {m.mouse}: {frac_out:.0%} of samples left out as artifacts")
        for bname, (lo, hi) in BANDS.items():
            env = {a: envelope(sig[a], fs, lo, hi, cfg.filter_order) for a in IO.AREAS}
            zr = {a: prep(env[a], good, True) for a in IO.AREAS}
            zw = {a: prep(env[a], good, False) for a in IO.AREAS}
            for (i, j) in PAIRS:
                o, (lags, r, cnt) = pair_stats(zr[i], zr[j], good, fs, cfg, rng, cfg.n_surr)
                ow, _ = pair_stats(zw[i], zw[j], good, fs, cfg, rng, 0)
                cks["n_total"] += 1
                cks["n_edge"] += int(o["edge"])
                pair_rows.append({"mouse": m.mouse, "group": f"{i}-{j}", "band": bname, "lag_ms_rank": o["lag_ms"], "peak_r_rank": o["peak_r"], "r0_rank": o["r0"],
                                  "asym_rank": o["asym"], "peak_on_edge": o["edge"], "null_mean": o["null_mean"], "null_sd": o["null_sd"], "z_peak": o["z_peak"],
                                  "p_peak": o["p_peak"], "lag_ms_raw": ow["lag_ms"], "peak_r_raw": ow["peak_r"], "frac_samples_left_out": frac_out})
                row_ij = {"mouse": m.mouse, "group": f"{i}>{j}"}
                row_ji = {"mouse": m.mouse, "group": f"{j}>{i}"}
                for col, v, vr in (("axc_lag_ms", o["lag_ms"], ow["lag_ms"]), ("axc_asym", o["asym"], None)):
                    row_ij[f"{col}_{bname}"] = v          # positive: i leads j
                    row_ji[f"{col}_{bname}"] = -v         # j > i: the same estimate seen from j
                row_ij[f"axc_lagraw_ms_{bname}"] = ow["lag_ms"]; row_ji[f"axc_lagraw_ms_{bname}"] = -ow["lag_ms"]
                row_ij[f"axc_peak_r_{bname}"] = row_ji[f"axc_peak_r_{bname}"] = o["peak_r"]
                dire_rows += [row_ij, row_ji]
                c0 = n - 1
                L = int(round(cfg.max_lag_ms * fs / 1000.0))
                ccf_rows.extend((m.mouse, f"{i}-{j}", bname, float(1000.0 * lags[k] / fs), float(r[k])) for k in range(c0 - L, c0 + L + 1))
                # second path: explicit sums (no FFT) at three lags for the first pair and band
                if (i, j) == PAIRS[0] and bname == list(BANDS)[0]:
                    for k in (0, 10, -10):
                        t = np.arange(max(0, -k), min(n, n - k))
                        v = good[t] & good[t + k]
                        r2 = float(np.mean(zr[i][t][v] * zr[j][t + k][v]))
                        cks["max_diff"] = max(cks["max_diff"], abs(r2 - float(r[c0 + k])))
        print(f"mouse {m.mouse} done", flush=True)
    P, D = pd.DataFrame(pair_rows), pd.DataFrame(dire_rows)
    run.table(P, "per_mouse_pairs.csv")
    run.table(D, "per_mouse_directed.csv")
    run.table(pd.DataFrame(ccf_rows, columns=["mouse", "pair", "band", "lag_ms", "r"]), "xcorr_functions.csv")
    summary = {}
    Doff = D[D.group.isin(OFFERED)]
    for col in [c for c in D.columns if c not in ("mouse", "group")]:
        gt = R.group_table(Doff, col, n_boot=cfg.n_boot, seed=cfg.seed)
        run.table(gt, f"groups_Q6_{col}.csv")
        run.table(R.group_table(D, col, n_boot=cfg.n_boot, seed=cfg.seed), f"groups_Q6all_{col}.csv")
        if not col.startswith("axc_peak_r"):
            R.dots_figure(Doff, col, col, f"Q6 {col} (the three offered directions)", str(run.dir / f"fig_Q6_{col}"), footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
        summary[f"Q6_{col}"] = gt[["group", "n_mice", "estimate", "lo", "hi", "n_mice_highest"]].round(4).to_dict(orient="records")
    sig_frac = P.assign(sig=P.p_peak <= 0.05).groupby(["band", "group"]).sig.mean().round(3)
    run.table(sig_frac.reset_index(), "fraction_of_mice_peak_beats_null_p05.csv")
    if cks["max_diff"] > 1e-8:
        run.warn(f"SECOND PATH MISMATCH: max abs r difference {cks['max_diff']}")
    if cks["n_total"] and cks["n_edge"] / cks["n_total"] > 0.10:
        run.warn(f"{cks['n_edge']} of {cks['n_total']} peaks sit on the edge of the +-{cfg.max_lag_ms:g} ms window")
    ck.finish()
    run.finish(second_path_max_abs_diff_r=cks["max_diff"], self_test_lag_ms=st[0], peaks_on_window_edge=f"{cks['n_edge']} of {cks['n_total']}",
               fraction_of_mice_peak_beats_null_p05={f"{b}|{g}": float(v) for (b, g), v in sig_frac.items()}, summary=summary)


if __name__ == "__main__":
    main()
