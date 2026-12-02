"""Q5 (undirected) and Q6 (directed) functional connectivity between area pairs, with Python defaults. One script because both share the cross-spectra.

Q5: LFP and spike-based measures side by side; coherence, imaginary coherence and wPLI side by side; per-band results plus a broadband 1-100 Hz average.
Q6: Granger causality is the primary measure, with the phase-slope index and a spike-based measure as checks. All six directions are computed (the
questionnaire offers 1>2, 3>2, 3>1). A time-reversal control and model-order and window sweeps are run; failures of the control are flagged, not hidden.
The script reports estimates and confidence intervals and does not pick an answer.
LFP signal per area = median across at most max_channels evenly spaced channels. Spectra: Hann 2 s windows, 50% overlap, constant detrend;
coherence = |<Sxy>|^2/(<Sxx><Syy>); imaginary coherence = |Im(<Sxy>/sqrt(<Sxx><Syy>))|;
wPLI = |<Im Sxy>| / <|Im Sxy|>; PSI = Im(sum_f conj(C(f)) C(f+df)) in a band (positive = first area leads). Bands: theta 4-10, beta 13-30, gamma 30-80, broad 1-100 Hz.
Granger: time-domain bivariate AR, GC(x->y) = ln(var(e_y | past y) / var(e_y | past y and x)), stacked 2 s windows (no window crosses a boundary), z-scored per window,
order 20 samples (40 ms) primary, 10 and 40 sweeps; max_windows random windows per mouse. Time reversal: the same GC on time-reversed windows; the NET direction
(GC(i->j) - GC(j->i)) should flip sign. flag_time_reversal_ok = sign flipped.
Spike-based undirected (Q5): mean signed r and mean |r| over all cross-area unit pairs (100 ms bins). Spike-based directed (Q6): area-population counts in 10 ms bins, mean cross-correlation
at lags 1..lead_bins where the first area leads, minus the mean at lags -lead_bins..-1 (asymmetry).
Second paths / tests: (a) coherence vs scipy.signal.coherence on the same windows; (b) built-in coupled-AR simulation must give GC(x->y) >> GC(y->x).
Mouse 2: LFP-LFP measures use one LFP clock so mouse 2 is included; spike measures use the spike clock. Raw-level output: lfp_pair_spectra.csv, granger_windows_summary.csv.
"""
import dataclasses
import itertools
import sys

import numpy as np
import pandas as pd
from scipy import signal

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_checkpoint as CK  # noqa: E402
import con2phys_io as IO  # noqa: E402
import con2phys_lfp as LF  # noqa: E402
import con2phys_results as R  # noqa: E402
import con2phys_units as UN  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402

PAIRS = [(1, 2), (1, 3), (2, 3)]
OFFERED = ["1>2", "3>2", "3>1"]
BANDS = {"theta_4_10": (4, 10), "beta_13_30": (13, 30), "gamma_30_80": (30, 80), "broad_1_100": (1, 100)}


@dataclasses.dataclass(frozen=True)
class QConnConfig(StrictConfig):
    fmt: str = "py"
    mice: str = ""
    max_channels: int = 12
    win_s: float = 2.0
    max_windows: int = 150
    gc_orders: str = "20,10,40"          # first is the primary
    bands: str = "theta_4_10=4-10,beta_13_30=13-30,gamma_30_80=30-80,broad_1_100=1-100"   # name=lo-hi (Hz); names starting 'broad' are excluded from PSI
    mains_notch: bool = True
    run_suffix: str = ""
    drop_units: str = ""
    gc_win_sweep_s: str = "1,4"          # extra window lengths (s) for Granger at the primary order (window-length sweep)
    spike_bin_s: float = 0.1
    pop_bin_s: float = 0.01
    lead_bins: int = 10
    n_boot: int = 10000
    seed: int = 0


def gc_stacked(x, y, p):
    """GC(x->y) on windows arrays (n_win x n): stacked lagged design that never crosses a window boundary."""
    nW, n = y.shape
    rows_y, Ay, Axy = [], [], []
    for lag in range(1, p + 1):
        Ay.append(y[:, p - lag:n - lag].ravel())
        Axy.append(x[:, p - lag:n - lag].ravel())
    tgt = y[:, p:].ravel()
    Ar = np.column_stack(Ay)
    Af = np.column_stack(Ay + Axy)
    er = tgt - Ar @ np.linalg.lstsq(Ar, tgt, rcond=None)[0]
    ef = tgt - Af @ np.linalg.lstsq(Af, tgt, rcond=None)[0]
    return float(np.log(er.var() / ef.var()))


def band_stats(f, Sxy, Sxx, Syy):
    """coherence, |imag coherency| and wPLI spectra from segment cross-spectra (freq x seg)."""
    mxy, mxx, myy = Sxy.mean(1), Sxx.real.mean(1), Syy.real.mean(1)
    coh = np.abs(mxy) ** 2 / (mxx * myy)
    icoh = np.abs((mxy / np.sqrt(mxx * myy)).imag)
    im = Sxy.imag
    with np.errstate(invalid="ignore", divide="ignore"):
        wpli = np.abs(im.mean(1)) / np.abs(im).mean(1)
    return coh, icoh, wpli, mxy / np.sqrt(mxx * myy)


def psi(f, C, lo, hi):
    sel = np.flatnonzero((f >= lo) & (f <= hi))
    return float(np.imag(np.sum(np.conj(C[sel[:-1]]) * C[sel[1:]])))


def self_test(seed=1):
    rng = np.random.default_rng(seed)
    n, nW = 1000, 60
    x = rng.standard_normal((nW, n)); y = np.zeros_like(x)
    for t in range(3, n):
        y[:, t] = 0.4 * y[:, t - 1] + 0.5 * x[:, t - 2] + 0.5 * rng.standard_normal(nW)
    a, b = gc_stacked(x, y, 5), gc_stacked(y, x, 5)
    assert a > 0.1 and b < 0.02, f"GC self-test failed: x->y {a}, y->x {b}"
    return a, b


def main(cfg_dict=None):
    cfg = QConnConfig.from_dict(cfg_dict)
    orders = [int(o) for o in cfg.gc_orders.split(",")]
    BANDS_CFG = {kv.split("=")[0]: tuple(float(v) for v in kv.split("=")[1].split("-")) for kv in cfg.bands.split(",")}
    fs = IO.LFP_FS
    st = self_test()
    run = R.Run("working", "q05_q06_connectivity" + cfg.run_suffix, "q05_q06_connectivity.py", cfg.to_dict(),
                notes=f"Q5 and Q6 connectivity with Python defaults; GC self-test x->y {st[0]:.3f} vs y->x {st[1]:.4f}.")
    rng = np.random.default_rng(cfg.seed)
    nper, nover = int(cfg.win_s * fs), int(cfg.win_s * fs) // 2
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else None
    ck = CK.Checkpoint(run, cfg.to_dict(), "q05_q06_connectivity.py", mice)
    und, dire, spec_rows, gcw = ck.list(), ck.list(), ck.list(), ck.list()
    cks = ck.state(max_coh_diff=0.0)
    DROP = UN.load_drop_list(cfg.drop_units, run)
    for m in ck.mice(IO.all_mice, cfg.fmt):
        UN.apply_drop_list(m, DROP, run)
        rng = np.random.default_rng([cfg.seed, m.mouse])
        LF.use_notched(m, cfg.mains_notch)
        for w in m.warnings:
            run.warn(f"mouse {m.mouse}: {w}")
        sig, Z = {}, {}
        for a in IO.AREAS:
            nch = m.lfp[a].shape[0]
            chans = np.unique(np.linspace(0, nch - 1, min(cfg.max_channels, nch)).round().astype(int))
            sig[a] = np.median(np.asarray(m.lfp[a][chans], dtype=float), axis=0)
        n_lfp = min(len(s) for s in sig.values())
        for a in IO.AREAS:
            f, _, Z[a] = signal.stft(sig[a][:n_lfp], fs=fs, window="hann", nperseg=nper, noverlap=nover, detrend="constant", boundary=None, padded=False)
        # windows for Granger (random non-overlapping 2 s windows), shared across pairs
        nwin_all = n_lfp // nper
        widx = np.sort(rng.choice(nwin_all, min(cfg.max_windows, nwin_all), replace=False))
        W = {a: np.stack([sig[a][i * nper:(i + 1) * nper] for i in widx]) for a in IO.AREAS}
        for a in IO.AREAS:
            W[a] = (W[a] - W[a].mean(1, keepdims=True)) / W[a].std(1, keepdims=True)
        Walt = {}
        for ws in [float(x) for x in cfg.gc_win_sweep_s.split(",") if x]:
            n_ = int(ws * fs)
            nw = n_lfp // n_
            ix = np.sort(rng.choice(nw, min(cfg.max_windows, nw), replace=False))
            Wa = {a: np.stack([sig[a][k * n_:(k + 1) * n_] for k in ix]) for a in IO.AREAS}
            for a in IO.AREAS:
                Wa[a] = (Wa[a] - Wa[a].mean(1, keepdims=True)) / Wa[a].std(1, keepdims=True)
            Walt[ws] = Wa
        # spike-count series
        nb = int(m.duration_s / cfg.spike_bin_s)
        cnt100 = {a: np.vstack([np.histogram(m.spikes[int(u)], bins=np.arange(nb + 1) * cfg.spike_bin_s)[0] for u in m.area_units(a)]).astype(float) for a in IO.AREAS}
        npop = int(m.duration_s / cfg.pop_bin_s)
        pop = {}
        for a in IO.AREAS:
            h = np.histogram(m.area_spikes(a), bins=np.arange(npop + 1) * cfg.pop_bin_s)[0].astype(float)
            pop[a] = (h - h.mean()) / h.std()
        for (i, j) in PAIRS:
            Sij, Sii, Sjj = Z[i] * np.conj(Z[j]), Z[i] * np.conj(Z[i]), Z[j] * np.conj(Z[j])
            coh, icoh, wpli, C = band_stats(f, Sij, Sii, Sjj)
            fs_, cs = signal.coherence(sig[i][:n_lfp], sig[j][:n_lfp], fs=fs, window="hann", nperseg=nper, noverlap=nover, detrend="constant")
            cks["max_coh_diff"] = max(cks["max_coh_diff"], float(np.max(np.abs(coh - cs))))
            keep = f <= 100
            spec_rows.extend((m.mouse, f"{i}-{j}", float(ff), float(c), float(ic), float(wp)) for ff, c, ic, wp in zip(f[keep], coh[keep], icoh[keep], wpli[keep]))
            row = {"mouse": m.mouse, "group": f"{i}-{j}"}
            for bname, (lo, hi) in BANDS_CFG.items():
                sel = (f >= lo) & (f <= hi)
                row[f"coh_{bname}"] = float(np.nanmean(coh[sel])); row[f"icoh_{bname}"] = float(np.nanmean(icoh[sel])); row[f"wpli_{bname}"] = float(np.nanmean(wpli[sel]))
            # spike-based undirected
            ru = np.corrcoef(np.vstack([cnt100[i], cnt100[j]]))[:len(cnt100[i]), len(cnt100[i]):]
            ru = ru[np.isfinite(ru)]
            row["spike_mean_r"] = float(ru.mean()); row["spike_mean_abs_r"] = float(np.abs(ru).mean()); row["n_cross_unit_pairs"] = int(ru.size)
            und.append(row)
        for (i, j) in itertools.permutations(IO.AREAS, 2):
            pair = (min(i, j), max(i, j))
            Sij = Z[i] * np.conj(Z[j]); Sii = Z[i] * np.conj(Z[i]); Sjj = Z[j] * np.conj(Z[j])
            _, _, _, C = band_stats(f, Sij, Sii, Sjj)
            row = {"mouse": m.mouse, "group": f"{i}>{j}"}
            for bname, (lo, hi) in [kv for kv in BANDS_CFG.items() if not kv[0].startswith("broad")]:
                row[f"psi_{bname}"] = psi(f, C, lo, hi)                        # positive: i leads j
            for p in orders:
                row[f"gc_order{p}"] = gc_stacked(W[i], W[j], p)                  # i -> j
                row[f"gc_order{p}_reversed_data"] = gc_stacked(W[i][:, ::-1], W[j][:, ::-1], p)
            for ws, Wa in Walt.items():
                row[f"gc_order{orders[0]}_win{ws:g}s"] = gc_stacked(Wa[i], Wa[j], orders[0])
                row[f"gc_order{orders[0]}_win{ws:g}s_reversed_data"] = gc_stacked(Wa[i][:, ::-1], Wa[j][:, ::-1], orders[0])
            # spike-based lead: mean xcorr with i leading j
            x, y = pop[i], pop[j]
            n = min(len(x), len(y))
            xc = signal.correlate(y[:n], x[:n], mode="full", method="fft") / n           # lag k>0: y(t+k) with x(t) -> i leads
            lags = signal.correlation_lags(n, n, mode="full")
            pos = xc[(lags >= 1) & (lags <= cfg.lead_bins)].mean(); neg = xc[(lags <= -1) & (lags >= -cfg.lead_bins)].mean()
            row["spike_lead_i_over_j"] = float(pos); row["spike_lead_asymmetry"] = float(pos - neg)
            dire.append(row)
            gcw.append((m.mouse, f"{i}>{j}", len(widx)))
        print(f"mouse {m.mouse} done", flush=True)
    U, D = pd.DataFrame(und), pd.DataFrame(dire)
    # net direction and time-reversal flags for the three offered pairs, per mouse
    flags = []
    gc_cols = [f"gc_order{p}" for p in orders] + [c for c in D.columns if c.startswith("gc_order") and "_win" in c and not c.endswith("_reversed_data")]
    for mouse, g in D.groupby("mouse"):
        gi = g.set_index("group")
        for (i, j) in PAIRS:
            for col in gc_cols:
                net = gi.loc[f"{i}>{j}", col] - gi.loc[f"{j}>{i}", col]
                netr = gi.loc[f"{i}>{j}", col + "_reversed_data"] - gi.loc[f"{j}>{i}", col + "_reversed_data"]
                flags.append({"mouse": mouse, "pair": f"{i}-{j}", "variant": col, "net_gc_i_to_j": float(net), "net_gc_reversed": float(netr),
                              "flag_time_reversal_ok": bool(np.sign(net) == -np.sign(netr))})
    Fl = pd.DataFrame(flags)
    run.table(U, "per_mouse_undirected.csv")
    run.table(D, "per_mouse_directed.csv")
    run.table(Fl, "time_reversal_flags.csv")
    run.table(pd.DataFrame(spec_rows, columns=["mouse", "pair", "freq_hz", "coherence", "imag_coherence", "wpli"]), "lfp_pair_spectra.csv")
    frac_ok = Fl.groupby(["variant", "pair"]).flag_time_reversal_ok.mean().round(3)
    run.table(frac_ok.reset_index(), "time_reversal_ok_fraction_by_variant_and_pair.csv")
    for (var_, pair_), v in frac_ok.items():
        if v < 0.75:
            run.warn(f"time-reversal control passes in only {v:.0%} of mice for pair {pair_}, variant {var_} (sign-only scoring): Granger direction for that pair is not trustworthy")
    summary = {"time_reversal_ok_fraction_by_variant_and_pair": {f"{a}|{b}": float(v) for (a, b), v in frac_ok.items()},
               "time_reversal_scoring": "sign of the net (i->j minus j->i) GC flips on time-reversed data; no magnitude threshold, no uncertainty"}
    for col in [c for c in U.columns if c not in ("mouse", "group", "n_cross_unit_pairs")]:
        gt = R.group_table(U, col, n_boot=cfg.n_boot, seed=cfg.seed)
        run.table(gt, f"groups_Q5_{col}.csv")
        R.dots_figure(U, col, col, f"Q5 {col}", str(run.dir / f"fig_Q5_{col}"), footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
        summary[f"Q5_{col}"] = gt[["group", "n_mice", "estimate", "lo", "hi", "n_mice_highest"]].round(4).to_dict(orient="records")
    Doff = D[D.group.isin(OFFERED)]
    for col in [c for c in D.columns if c not in ("mouse", "group")]:
        gt = R.group_table(Doff, col, n_boot=cfg.n_boot, seed=cfg.seed)
        run.table(gt, f"groups_Q6_{col}.csv")
        run.table(R.group_table(D, col, n_boot=cfg.n_boot, seed=cfg.seed), f"groups_Q6all_{col}.csv")
        if "reversed" not in col:
            R.dots_figure(Doff, col, col, f"Q6 {col} (the three offered directions)", str(run.dir / f"fig_Q6_{col}"), footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
            R.dots_figure(D, col, col, f"Q6 {col} (all six directions, context)", str(run.dir / f"fig_Q6all_{col}"), footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
        summary[f"Q6_{col}"] = gt[["group", "n_mice", "estimate", "lo", "hi", "n_mice_highest"]].round(4).to_dict(orient="records")
    run.table(pd.DataFrame(gcw, columns=["mouse", "direction", "n_granger_windows"]), "granger_windows_summary.csv")
    ck.finish()
    run.finish(second_path_max_abs_diff_coherence_stft_vs_scipy=cks["max_coh_diff"], granger_self_test={"x_to_y": st[0], "y_to_x": st[1]}, summary=summary)


if __name__ == "__main__":
    main()
