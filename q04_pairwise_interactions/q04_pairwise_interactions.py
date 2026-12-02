"""Q4: which region has the strongest pairwise spike-train interactions at the 100 ms timescale?

Pairwise interaction = Pearson r of the spike counts of two units. Mean signed r and mean |r| are reported side by side; 100 ms bins are the
primary, 50 and 200 ms bins a sensitivity. Raw correlations are primary; corrected versions are sensitivities: circular-shift-corrected,
jitter-corrected (+-25 ms), task-residual (trial-averaged response removed), slow-drift-removed (10 s moving average subtracted), and rate-matched
pairs (both units 1-10 Hz). The script reports estimates and confidence intervals and does not pick one version.
Pairs are within a region (cross-region pairs belong to Q5). Unit of analysis for the CI: the mouse (mean over its pairs, bootstrap over mice).
Second path: correlations recomputed from the raw arrays with different binning (np.searchsorted) and a hand-written covariance.
Writes per_mouse.csv, pair_correlations.csv, groups_*.csv, paired_*.csv and figures into the run folder.
"""
import dataclasses
import sys

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_io as IO  # noqa: E402
import con2phys_results as R  # noqa: E402
import con2phys_units as UN  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Q04Config(StrictConfig):
    fmt: str = "py"
    bin_s: float = 0.1
    sens_bins_s: str = "0.05,0.2"
    n_shift: int = 20                 # circular shifts per unit for the shift correction
    min_shift_s: float = 5.0
    drift_window_s: float = 10.0      # moving-average length removed in the drift-removed variant
    rate_match_lo_hz: float = 1.0
    rate_match_hi_hz: float = 10.0
    min_units_per_area: int = 3
    n_jitter: int = 10                # spike-time jitter repeats
    jitter_s: float = 0.025           # jitter half-width (25 ms)
    task_pre_s: float = 1.0           # task-residual window: this long before stim_start
    task_post_s: float = 3.0          # ... and this long after
    min_task_trials: int = 50
    mice: str = ""                    # comma list for testing
    run_suffix: str = ""
    drop_units: str = ""
    seed: int = 0
    n_boot: int = 10000


def bin_counts(spikes_by_unit, ids, dur, bin_s):
    n_bins = int(dur / bin_s)
    edges = np.arange(n_bins + 1) * bin_s
    return np.vstack([np.histogram(spikes_by_unit[i], bins=edges)[0] for i in ids]).astype(float)   # spikes < 0 fall outside and are dropped


def bin_counts_second_path(spikes_by_unit, ids, dur, bin_s):
    """Second-path binning: cumulative-count differences via searchsorted instead of np.histogram, so the check shares no binning code with the main path."""
    edges = np.arange(int(dur / bin_s) + 1) * bin_s
    return np.vstack([np.diff(np.searchsorted(spikes_by_unit[int(i)], edges, side="left")) for i in ids]).astype(float)


def pair_r(X):
    """Pearson r for all unit pairs (rows). Zero-variance rows give NaN and are ignored by the caller."""
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(X)
    iu = np.triu_indices(X.shape[0], k=1)
    return C[iu], iu


def pair_r_manual(X):
    Xc = X - X.mean(axis=1, keepdims=True)
    n = X.shape[1]
    cov = Xc @ Xc.T / (n - 1)
    sd = np.sqrt(np.diag(cov))
    with np.errstate(invalid="ignore", divide="ignore"):
        C = cov / np.outer(sd, sd)
    iu = np.triu_indices(X.shape[0], k=1)
    return C[iu]


def summarize(r):
    r = r[np.isfinite(r)]
    return (float(r.mean()), float(np.abs(r).mean()), int(len(r))) if len(r) else (np.nan, np.nan, 0)


def main(cfg_dict=None):
    cfg = Q04Config.from_dict(cfg_dict)
    sens_bins = [float(x) for x in cfg.sens_bins_s.split(",")]
    run = R.Run("working", "q04_pairwise_interactions" + cfg.run_suffix, "q04_pairwise_interactions.py", cfg.to_dict(),
                notes="Pairwise spike-count correlation within region; mean signed r and mean |r| reported side by side.")
    rng = np.random.default_rng(cfg.seed)
    rows, max_manual_diff, pair_rows = [], 0.0, []
    DROP = UN.load_drop_list(cfg.drop_units, run)
    for m in IO.all_mice(cfg.fmt, [int(x) for x in cfg.mice.split(",")] if cfg.mice else None):
        UN.apply_drop_list(m, DROP, run)
        rng = np.random.default_rng([cfg.seed, m.mouse])
        for w in m.warnings:
            run.warn(f"mouse {m.mouse}: {w}")
        for a in IO.AREAS:
            ids = m.area_units(a)
            if len(ids) < cfg.min_units_per_area:
                run.warn(f"mouse {m.mouse} area {a}: {len(ids)} units < {cfg.min_units_per_area}; skipped")
                continue
            rate = m.units.set_index("cluster_id").loc[ids, "rate_hz"].to_numpy()
            row = {"mouse": m.mouse, "group": a, "n_units": len(ids)}
            X = bin_counts(m.spikes, ids, m.duration_s, cfg.bin_s)
            r, iu = pair_r(X)
            row["mean_r"], row["mean_abs_r"], row["n_pairs_valid"] = summarize(r)
            pair_rows.append(pd.DataFrame({"mouse": m.mouse, "area": a, "unit_i": ids[iu[0]], "unit_j": ids[iu[1]], "rate_i_hz": rate[iu[0]], "rate_j_hz": rate[iu[1]],
                                           "r_primary_bin": r}))
            row["n_pairs_total"] = len(r)
            man = pair_r_manual(bin_counts_second_path(m.spikes, ids, m.duration_s, cfg.bin_s))   # second path: independent binning AND hand-written covariance
            ok = np.isfinite(r) & np.isfinite(man)
            max_manual_diff = max(max_manual_diff, float(np.max(np.abs(r[ok] - man[ok]))) if ok.any() else 0.0)
            for b in sens_bins:
                rb, _ = pair_r(bin_counts(m.spikes, ids, m.duration_s, b))
                row[f"mean_r_bin{int(b * 1000)}ms"], row[f"mean_abs_r_bin{int(b * 1000)}ms"], _ = summarize(rb)
            # circular-shift correction: subtract the mean r after independently shifting each unit's counts
            nb = X.shape[1]
            shuf = []
            for _ in range(cfg.n_shift):
                Xs = np.vstack([np.roll(X[i], int(rng.integers(int(cfg.min_shift_s / cfg.bin_s), nb - int(cfg.min_shift_s / cfg.bin_s))))
                                for i in range(X.shape[0])])
                rs, _ = pair_r(Xs)
                shuf.append(summarize(rs)[:2])
            shuf = np.array(shuf)
            row["mean_r_shift_corrected"] = row["mean_r"] - float(np.nanmean(shuf[:, 0]))
            row["mean_abs_r_shift_corrected"] = row["mean_abs_r"] - float(np.nanmean(shuf[:, 1]))
            jit = []
            for _ in range(cfg.n_jitter):
                sp_j = {int(i): np.sort(m.spikes[int(i)] + rng.uniform(-cfg.jitter_s, cfg.jitter_s, len(m.spikes[int(i)]))) for i in ids}
                rj, _ = pair_r(bin_counts(sp_j, ids, m.duration_s, cfg.bin_s))
                jit.append(summarize(rj)[:2])
            jit = np.array(jit)
            row["mean_r_jitter_corrected"] = row["mean_r"] - float(np.nanmean(jit[:, 0]))
            row["mean_abs_r_jitter_corrected"] = row["mean_abs_r"] - float(np.nanmean(jit[:, 1]))
            # task residual: within [-task_pre_s, +task_post_s] of each stim_start, subtract each unit's trial-averaged response (PETH, same bin size) and
            # correlate the residuals; the raw r over the SAME bins is given for a like-for-like comparison.
            tr_ = m.trials
            lagbins = np.arange(-int(cfg.task_pre_s / cfg.bin_s), int(cfg.task_post_s / cfg.bin_s))
            idxmat = np.floor(tr_.stim_start.to_numpy()[:, None] / cfg.bin_s).astype(int) + lagbins[None, :]
            idxmat = idxmat[(idxmat.min(axis=1) >= 0) & (idxmat.max(axis=1) < X.shape[1])]
            if len(idxmat) >= cfg.min_task_trials:
                T3 = X[:, idxmat]                                  # units x trials x lag bins
                Tres = T3 - T3.mean(axis=1, keepdims=True)
                rt, _ = pair_r(T3.reshape(X.shape[0], -1))
                rr, _ = pair_r(Tres.reshape(X.shape[0], -1))
                row["mean_r_task_window_raw"], row["mean_abs_r_task_window_raw"], _ = summarize(rt)
                row["mean_r_task_residual"], row["mean_abs_r_task_residual"], _ = summarize(rr)
                row["n_task_trials"] = int(len(idxmat))
            else:
                run.warn(f"mouse {m.mouse} area {a}: only {len(idxmat)} trials with a full task window; task-residual version skipped")
            # slow-drift removed
            w_ = int(cfg.drift_window_s / cfg.bin_s)
            ker = np.ones(w_) / w_
            Xd = X - np.vstack([np.convolve(X[i], ker, mode="same") for i in range(X.shape[0])])
            rd, _ = pair_r(Xd)
            row["mean_r_drift_removed"], row["mean_abs_r_drift_removed"], _ = summarize(rd)
            # rate-matched pairs
            okrate = (rate >= cfg.rate_match_lo_hz) & (rate <= cfg.rate_match_hi_hz)
            sel = okrate[iu[0]] & okrate[iu[1]]
            row["mean_r_rate_matched"], row["mean_abs_r_rate_matched"], row["n_pairs_rate_matched"] = summarize(r[sel])
            rows.append(row)
        print(f"mouse {m.mouse} done", flush=True)
    pm = pd.DataFrame(rows)
    run.table(pm, "per_mouse.csv")
    if pair_rows:
        run.table(pd.concat(pair_rows, ignore_index=True), "pair_correlations.csv")
    measures = {"mean_r": "mean signed r (100 ms bins, within-area pairs)", "mean_abs_r": "mean |r| (100 ms bins, within-area pairs)"}
    for b in sens_bins:
        k = int(b * 1000)
        measures[f"mean_r_bin{k}ms"] = f"mean signed r, {k} ms bins"
        measures[f"mean_abs_r_bin{k}ms"] = f"mean |r|, {k} ms bins"
    for k, lab in (("shift_corrected", "shift-corrected"), ("jitter_corrected", "spike-time-jitter corrected"), ("task_window_raw", "raw r over the task window"),
                   ("task_residual", "task-residual (trial-average removed)"), ("drift_removed", "slow-drift removed"), ("rate_matched", "rate-matched pairs")):
        measures[f"mean_r_{k}"] = f"mean signed r, {lab}"
        measures[f"mean_abs_r_{k}"] = f"mean |r|, {lab}"
    summary = {}
    for col, label in measures.items():
        gt = R.group_table(pm, col, n_boot=cfg.n_boot, seed=cfg.seed)
        run.table(gt, f"groups_{col}.csv")
        run.table(R.paired_table(pm, col, n_boot=cfg.n_boot, seed=cfg.seed), f"paired_{col}.csv")
        R.dots_figure(pm, col, "correlation coefficient", f"Q4 {label}", str(run.dir / f"fig_{col}"), footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
        summary[col] = gt[["group", "n_mice", "estimate", "lo", "hi", "n_mice_highest", "n_mice_lowest"]].round(4).to_dict(orient="records")
    run.finish(second_path_max_abs_diff_corrcoef_vs_manual=max_manual_diff, summary=summary)


if __name__ == "__main__":
    main()
