"""Q10: which area has the shortest intrinsic neuronal timescale during baseline activity?

Baseline = pre-stimulus segment (trial_start -> stim_start). Two methods: (A) per-unit autocorrelogram exponential fits and (B) across-trial
spike-count autocorrelation. A fixed fit-validity rule is applied, with the exclusion fraction reported per area. The inter-trial-interval baseline is a
sensitivity. Windows shorter than min_window_s are dropped and counted. Window lengths, lags and validity thresholds are set in Q10Config.
Second path: the pair histogram of method A is recomputed by brute force on a subset of units.
(A) per unit: pair spikes only within the same baseline window; autocorrelogram in Hz normalised by the number of spikes whose window
    still covers the lag bin; fit A*exp(-lag/tau)+B over [fit_start, max_lag].
(B) population: last window_bins*bin_s seconds of each baseline window; across-trial correlation of counts between bins, averaged by lag
    over bin pairs and units; fit exponential over lags >= bin_s.
"""
import dataclasses
import sys
import warnings as pywarnings

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_io as IO  # noqa: E402
import con2phys_results as R  # noqa: E402
import con2phys_units as UN  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Q10Config(StrictConfig):
    fmt: str = "py"
    mice: str = ""                       # comma list for testing
    run_suffix: str = ""
    drop_units: str = ""
    baselines: str = "prestim,iti,whole"   # first is the primary
    min_window_s: float = 0.5
    max_iti_s: float = 30.0              # ITI windows longer than this are not baseline (breaks)
    acg_bin_s: float = 0.005
    acg_max_lag_s: float = 0.25
    acg_fit_start_s: float = 0.01
    min_pairs_for_fit: int = 200
    r2_min: float = 0.5
    tau_min_s: float = 0.003
    tau_max_s: float = 0.9
    win_bin_s: float = 0.05              # method B bin
    win_bins: int = 10                   # method B window = last win_bins * win_bin_s of each baseline window
    min_trials_B: int = 50
    n_boot: int = 10000
    seed: int = 0


def windows(m, kind, cfg):
    tr = m.trials
    if kind == "prestim":
        w = np.column_stack([tr.trial_start.to_numpy(), tr.stim_start.to_numpy()])
    elif kind == "iti":
        s = tr.trial_end.to_numpy()[:-1]
        e = tr.trial_start.to_numpy()[1:]
        w = np.column_stack([s, e])
        w = w[(w[:, 1] - w[:, 0]) <= cfg.max_iti_s]
        consec = np.diff(tr.raw_row.to_numpy()) == 1
        w = np.column_stack([s, e])[consec & ((e - s) <= cfg.max_iti_s)]
    elif kind == "whole":
        w = np.array([[0.0, m.duration_s]])
    else:
        raise ValueError(kind)
    length = w[:, 1] - w[:, 0]
    keep = length >= cfg.min_window_s
    return w[keep], int((~keep).sum()), len(w)


MIN_FIT_POINTS = 6


def exp_fit(lags, y, cfg):
    def f(x, A, tau, B):
        return A * np.exp(-x / tau) + B
    B0 = float(np.mean(y[-max(3, len(y) // 5):]))
    A0 = float(y[0] - B0)
    try:
        with pywarnings.catch_warnings():
            pywarnings.simplefilter("ignore")
            p, _ = curve_fit(f, lags, y, p0=(A0, 0.05, B0), bounds=([-np.inf, cfg.tau_min_s / 2, -np.inf], [np.inf, cfg.tau_max_s * 2, np.inf]),
                             maxfev=5000)
    except Exception:
        return np.nan, np.nan, np.nan
    pred = f(lags, *p)
    ss_res, ss_tot = float(((y - pred) ** 2).sum()), float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return float(p[1]), float(r2), float(p[0])


def acg_unit(spk, wins, cfg):
    edges = np.arange(0, cfg.acg_max_lag_s + 1e-12, cfg.acg_bin_s)
    nb = len(edges) - 1
    pairs = np.zeros(nb)
    elig = np.zeros(nb)
    i0 = np.searchsorted(spk, wins[:, 0])
    i1 = np.searchsorted(spk, wins[:, 1])
    for (s0, e0), a, b in zip(wins, i0, i1):
        t = spk[a:b]
        if len(t) < 2:
            continue
        parts, j = [], 1
        while j < len(t):
            dj = t[j:] - t[:-j]
            keep_ = dj < cfg.acg_max_lag_s
            if not keep_.any():
                break
            parts.append(dj[keep_])
            j += 1
        d = np.concatenate(parts) if parts else np.array([])
        d = d[d > 0]
        pairs += np.histogram(d, bins=edges)[0]
        elig += (t[:, None] + edges[None, :-1] + cfg.acg_bin_s <= e0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        acg = pairs / (elig * cfg.acg_bin_s)
    return edges[:-1] + cfg.acg_bin_s / 2, acg, pairs


def acg_pairs_bruteforce(spk, wins, cfg):
    """Second path for the pair histogram: the full N x N difference matrix per window (small windows only)."""
    edges = np.arange(0, cfg.acg_max_lag_s + 1e-12, cfg.acg_bin_s)
    pairs = np.zeros(len(edges) - 1)
    for s0, e0 in wins:
        t = spk[(spk >= s0) & (spk < e0)]
        if len(t) < 2:
            continue
        d = t[None, :] - t[:, None]
        pairs += np.histogram(d[(d > 0) & (d < cfg.acg_max_lag_s)], bins=edges)[0]
    return pairs


def method_A(m, area, wins, cfg, unit_rows=None, acg_store=None, kind=""):
    taus, r2s, valid, neg_amp, too_few = [], [], [], 0, 0
    for uid in m.area_units(area):
        lags, acg, pairs = acg_unit(m.spikes[int(uid)], wins, cfg)
        if acg_store is not None:
            acg_store[f"m{m.mouse}_a{area}_{kind}_u{int(uid)}"] = np.column_stack([lags, acg, pairs])       # RAW-LEVEL save: lag, ACG (Hz), pair count per bin
        sel = (lags >= cfg.acg_fit_start_s) & np.isfinite(acg)
        if pairs[sel].sum() < cfg.min_pairs_for_fit or sel.sum() < 8:
            taus.append(np.nan); r2s.append(np.nan); valid.append(False); too_few += 1
            if unit_rows is not None:
                unit_rows.append((m.mouse, area, kind, int(uid), float(pairs[sel].sum()), np.nan, np.nan, np.nan, False, "too_few_pairs"))
            continue
        tau, r2, A = exp_fit(lags[sel], acg[sel], cfg)
        ok = np.isfinite(tau) and np.isfinite(r2) and r2 >= cfg.r2_min and cfg.tau_min_s < tau < cfg.tau_max_s
        why = "valid" if ok else "r2_or_tau_bounds"
        if ok and not A > 0:                 # a rising autocorrelogram fits A*exp(-lag/tau)+B with A < 0: not a decay, not accepted
            ok = False; neg_amp += 1; why = "negative_amplitude"
        taus.append(tau); r2s.append(r2); valid.append(bool(ok))
        if unit_rows is not None:            # RAW-LEVEL save: every unit's fit and why it was accepted or rejected
            unit_rows.append((m.mouse, area, kind, int(uid), float(pairs[sel].sum()), float(tau * 1000) if np.isfinite(tau) else np.nan, float(r2), float(A), bool(ok), why))
    taus, valid = np.array(taus), np.array(valid)
    n_u = len(taus)
    return {"n_units": n_u, "n_units_valid_fit": int(valid.sum()), "frac_units_excluded": float(1 - valid.mean()) if n_u else np.nan,
            "n_units_too_few_pairs": too_few, "n_units_rejected_negative_amplitude": neg_amp,
            "tau_ms_median_valid": float(np.median(taus[valid]) * 1000) if valid.any() else np.nan}


def method_B(m, area, wins, cfg):
    span = cfg.win_bins * cfg.win_bin_s
    ends = wins[:, 1]
    starts = ends - span
    ok = starts >= wins[:, 0]
    ends, starts = ends[ok], starts[ok]
    n_tr = len(ends)
    if n_tr < cfg.min_trials_B:
        return {"n_trials_B": n_tr, "tau_ms_B": np.nan, "tau_ms_B_unfiltered": np.nan, "r2_B": np.nan, "valid_B": False}
    edges = starts[:, None] + np.arange(cfg.win_bins + 1)[None, :] * cfg.win_bin_s
    per_lag = [[] for _ in range(cfg.win_bins)]
    n_used = n_skipped = 0
    for uid in m.area_units(area):
        spk = m.spikes[int(uid)]
        C = np.diff(np.searchsorted(spk, edges.ravel()).reshape(edges.shape), axis=1).astype(float)   # trials x bins
        if C.std(axis=0).min() == 0:
            n_skipped += 1
            continue
        n_used += 1
        cc = np.corrcoef(C.T)
        for k in range(1, cfg.win_bins):
            per_lag[k].append(np.mean(np.diag(cc, k)))
    lag_s = np.arange(1, cfg.win_bins) * cfg.win_bin_s
    ac = np.array([np.mean(v) if v else np.nan for v in per_lag[1:]])
    if not np.isfinite(ac).all():
        return {"n_trials_B": n_tr, "tau_ms_B": np.nan, "tau_ms_B_unfiltered": np.nan, "r2_B": np.nan, "valid_B": False,
                "n_units_B_used": n_used, "n_units_B_skipped_zero_variance": n_skipped}
    if len(lag_s) < MIN_FIT_POINTS:
        return {"n_trials_B": n_tr, "tau_ms_B": np.nan, "tau_ms_B_unfiltered": np.nan, "r2_B": np.nan, "valid_B": False,
                "n_units_B_used": n_used, "n_units_B_skipped_zero_variance": n_skipped}
    tau, r2, A = exp_fit(lag_s, ac, cfg)
    ok = bool(np.isfinite(tau) and np.isfinite(r2) and r2 >= cfg.r2_min and cfg.tau_min_s < tau < cfg.tau_max_s and A > 0)
    raw = tau * 1000 if np.isfinite(tau) else np.nan
    return {"n_trials_B": n_tr, "tau_ms_B": raw if ok else np.nan, "tau_ms_B_unfiltered": raw, "r2_B": r2, "valid_B": ok,
            "n_units_B_used": n_used, "n_units_B_skipped_zero_variance": n_skipped}


def main(cfg_dict=None):
    cfg = Q10Config.from_dict(cfg_dict)
    kinds = cfg.baselines.split(",")
    run = R.Run("working", "q10_intrinsic_timescale" + cfg.run_suffix, "q10_intrinsic_timescale.py", cfg.to_dict(),
                notes="Intrinsic timescale per area: per-unit autocorrelogram fits and across-trial count autocorrelation; validity rule and exclusion fractions reported.")
    rows, second_diffs, unit_rows, acg_store = [], [], [], {}
    DROP = UN.load_drop_list(cfg.drop_units, run)
    for m in IO.all_mice(cfg.fmt, [int(x) for x in cfg.mice.split(",")] if cfg.mice else None):
        UN.apply_drop_list(m, DROP, run)
        for w in m.warnings:
            run.warn(f"mouse {m.mouse}: {w}")
        for kind in kinds:
            wins, n_short, n_all = windows(m, kind, cfg)
            if kind == kinds[0]:                         # second path for the pair histogram: brute force on the first unit of each area, first 100 windows
                for a in IO.AREAS:
                    ids_ = m.area_units(a)
                    if len(ids_) and len(wins):
                        spk_ = m.spikes[int(ids_[0])]
                        w100 = wins[:100]
                        _, _, p_fast = acg_unit(spk_, w100, cfg)
                        second_diffs.append(float(np.max(np.abs(p_fast - acg_pairs_bruteforce(spk_, w100, cfg)))))
            for a in IO.AREAS:
                A = method_A(m, a, wins, cfg, unit_rows=unit_rows, acg_store=acg_store, kind=kind)
                B = method_B(m, a, wins, cfg)
                rows.append({"mouse": m.mouse, "group": a, "baseline": kind, "n_windows_used": len(wins), "n_windows_dropped_short": n_short,
                             "n_windows_total": n_all, **A, **B})
        print(f"mouse {m.mouse} done", flush=True)
    pm = pd.DataFrame(rows)
    run.table(pm, "per_mouse_all.csv")
    run.table(pd.DataFrame(unit_rows, columns=["mouse", "area", "baseline", "unit", "n_pairs_in_fit_range", "tau_ms", "r2", "amplitude", "valid", "reason"]), "unit_acg_fits.csv")
    np.savez_compressed(run.dir / "unit_acgs.npz", **acg_store)        # key m<mouse>_a<area>_<baseline>_u<unit> -> columns lag_s, acg_hz, pair_count
    summary = {}
    for kind in kinds:
        sub = pm[pm.baseline == kind]
        for col, lab in (("tau_ms_median_valid", "per-unit ACG fit: median tau (ms)"), ("tau_ms_B", "across-trial spike-count autocorrelation: tau (ms)")):
            name = f"{col}_{kind}"
            if sub.loc[sub[col].notna(), "mouse"].nunique() < 6:
                run.warn(f"{name}: fewer than 6 mice with a value; not summarised")
                continue
            gt = R.group_table(sub, col, n_boot=cfg.n_boot, seed=cfg.seed)
            run.table(gt, f"groups_{name}.csv")
            run.table(R.paired_table(sub, col, n_boot=cfg.n_boot, seed=cfg.seed), f"paired_{name}.csv")
            R.dots_figure(sub, col, "timescale tau (ms)", f"Q10 {lab} [{kind} baseline]", str(run.dir / f"fig_{name}"), footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
            summary[name] = gt[["group", "n_mice", "n_nan", "estimate", "lo", "hi", "n_mice_highest", "n_mice_lowest"]].round(3).to_dict(orient="records")
    excl = pm.groupby(["baseline", "mouse"])[["n_windows_used", "n_windows_dropped_short", "n_windows_total"]].first().reset_index()
    run.table(excl, "windows_used_per_mouse.csv")
    run.finish(second_path_max_abs_diff_acg_pairs_bruteforce=float(np.max(second_diffs)) if second_diffs else None, summary=summary)


if __name__ == "__main__":
    main()
