"""Q4 sensitivity: the +-100 ms spike-train cross-correlation of every within-region unit pair (Wilson and McNaughton 1994 measure).

The cross-correlogram measure is run beside the primary count correlation (Kudrimoti et al. 1999; q04_pairwise_interactions.py). Pairs are within
a region (cross-region pairs belong to Q5 and Q6). Unit of analysis for the CI: the mouse (mean over a mouse's pairs, then bootstrap over mice, as in the primary run).

Cross-correlogram at 10 ms resolution (the bin Wilson and McNaughton plot): c_i[t] = spikes of unit i in 10 ms bin t. For a pair (i, j) the count at lag k
is C_ij(k) = sum_t c_i[t] * c_j[t+k] (number of spike pairs with the j spike k bins after the i spike).
  obs   = C_ij summed over lags -10..9 (the +-100 ms window; a spike pair in the same 10 ms bin counts as lag 0).
  indep = expected pairs if the two trains were independent and stationary: n_i * n_j * (n_window_bins) / n_bins.
  flank = the same two trains' counts in the flanking windows (lags 10..29 and -30..-11, each as wide as the centre), averaged: follows slow
          co-fluctuation of rate, so it keeps only the fast (<= 100 ms) structure.
Strength = (obs - expected) / sqrt(n_i * n_j) (spike-count normalisation as in Perkel et al. 1967, which Wilson and McNaughton cite; units: excess spike
pairs per sqrt(n_i n_j)). Units with fewer than min_spikes spikes are left out of pairs (warned). All lags for all pairs of a region come from one matrix
product per lag. Second path: np.correlate-free FFT convolution (scipy.signal.fftconvolve) on random pairs, compared to the matrix result.
"""
import dataclasses
import sys

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_io as IO  # noqa: E402
import con2phys_results as R  # noqa: E402
import con2phys_throttle as TH  # noqa: E402
import con2phys_units as UN  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Q04CCConfig(StrictConfig):
    fmt: str = "py"
    bin_s: float = 0.01               # correlogram bin (Wilson and McNaughton plot 10 ms bins)
    window_bins: int = 10             # half-width of the correlation window in bins (10 bins = 100 ms)
    min_spikes: int = 50
    min_units_per_area: int = 3
    n_check_pairs: int = 20           # random pairs per mouse and region for the FFT second path
    mice: str = ""
    run_suffix: str = ""
    drop_units: str = ""
    seed: int = 0
    n_boot: int = 10000


def lag_counts(X, lags):
    """C[lag] = X[:, :T-lag] @ X[:, lag:].T  for lag >= 0, and the transpose for lag < 0. X: units x bins (float32). Returns dict lag -> n x n matrix."""
    T = X.shape[1]
    out = {}
    for k in lags:
        if k >= 0:
            out[k] = (X[:, :T - k] @ X[:, k:].T).astype(np.float64)
        else:
            out[k] = (X[:, -k:] @ X[:, :T + k].T).astype(np.float64)
    return out


def main(cfg_dict=None):
    cfg = Q04CCConfig.from_dict(cfg_dict)
    TH.lower_priority()
    w = cfg.window_bins
    centre = list(range(-w, w))
    flank_r = list(range(w, 3 * w))
    flank_l = list(range(-3 * w, -w))
    run = R.Run("working", "q04_alt_crosscorr" + cfg.run_suffix, "q04_alt_crosscorr.py", cfg.to_dict(),
                notes="Sensitivity for Q4: +-100 ms cross-correlation strength (Wilson and McNaughton 1994), within-region pairs, 10 ms bins.")
    DROP = UN.load_drop_list(cfg.drop_units, run)
    rows, pair_rows, max_diff = [], [], 0.0
    for m in IO.all_mice(cfg.fmt, [int(x) for x in cfg.mice.split(",")] if cfg.mice else None):
        UN.apply_drop_list(m, DROP, run)
        rng = np.random.default_rng([cfg.seed, m.mouse])
        for w_ in m.warnings:
            run.warn(f"mouse {m.mouse}: {w_}")
        n_bins = int(m.duration_s / cfg.bin_s)
        edges = np.arange(n_bins + 1) * cfg.bin_s
        for a in IO.AREAS:
            ids = [int(i) for i in m.area_units(a)]
            if len(ids) < cfg.min_units_per_area:
                run.warn(f"mouse {m.mouse} area {a}: {len(ids)} units < {cfg.min_units_per_area}; skipped")
                continue
            X = np.vstack([np.histogram(m.spikes[i], bins=edges)[0] for i in ids]).astype(np.float32)
            n_sp = X.sum(axis=1).astype(np.float64)
            keep = n_sp >= cfg.min_spikes
            if not keep.all():
                run.warn(f"mouse {m.mouse} area {a}: {int((~keep).sum())} of {len(ids)} units under {cfg.min_spikes} spikes left out of pairs")
            X, n_sp = X[keep], n_sp[keep]
            ids = [i for i, k in zip(ids, keep) if k]
            if len(ids) < 2:
                run.warn(f"mouse {m.mouse} area {a}: fewer than 2 usable units; skipped")
                continue
            C = lag_counts(X, centre + flank_r + flank_l)
            obs = sum(C[k] for k in centre)
            fl = 0.5 * (sum(C[k] for k in flank_r) + sum(C[k] for k in flank_l))
            ind = np.outer(n_sp, n_sp) * len(centre) / n_bins
            norm = np.sqrt(np.outer(n_sp, n_sp))
            iu = np.triu_indices(len(ids), k=1)
            s_ind, s_fl = ((obs - ind) / norm)[iu], ((obs - fl) / norm)[iu]
            pair_rows.append(pd.DataFrame({"mouse": m.mouse, "area": a, "unit_i": np.array(ids)[iu[0]], "unit_j": np.array(ids)[iu[1]], "obs_pairs": obs[iu],
                                           "flank_expected": fl[iu], "indep_expected": ind[iu], "strength_indep": s_ind, "strength_flank": s_fl}))
            sel = rng.choice(len(s_ind), size=min(cfg.n_check_pairs, len(s_ind)), replace=False)
            for k in sel:       # second path: FFT convolution of the two count vectors, no shared matrix-product code
                i, j = int(iu[0][k]), int(iu[1][k])
                full = fftconvolve(X[j].astype(np.float64), X[i][::-1].astype(np.float64), mode="full")   # full[n_bins-1+lag] = sum_t c_i[t] c_j[t+lag]
                o2 = float(full[n_bins - 1 - w: n_bins - 1 + w].sum())
                max_diff = max(max_diff, abs(o2 - obs[i, j]))
            rows.append({"mouse": m.mouse, "group": a, "n_units": len(ids), "n_pairs": len(s_ind), "mean_strength_indep": float(np.nanmean(s_ind)),
                         "mean_strength_flank": float(np.nanmean(s_fl)), "mean_obs_pairs": float(obs[iu].mean())})
        print(f"mouse {m.mouse} done", flush=True)
    if max_diff > 1e-3:
        run.warn(f"SECOND PATH MISMATCH: max abs difference in pair counts {max_diff}")
    pm = pd.DataFrame(rows)
    run.table(pm, "per_mouse.csv")
    if pair_rows:
        run.table(pd.concat(pair_rows, ignore_index=True), "pair_crosscorr.csv")
    summary = {}
    for col, label in (("mean_strength_indep", "cross-correlation strength, independent-train baseline"),
                       ("mean_strength_flank", "cross-correlation strength, flank baseline (fast structure only)")):
        gt = R.group_table(pm, col, n_boot=cfg.n_boot, seed=cfg.seed)
        run.table(gt, f"groups_{col}.csv")
        run.table(R.paired_table(pm, col, n_boot=cfg.n_boot, seed=cfg.seed), f"paired_{col}.csv")
        R.dots_figure(pm, col, "excess spike pairs per sqrt(n_i n_j)", f"Q4 {label}", str(run.dir / f"fig_{col}"), footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
        summary[col] = gt[["group", "n_mice", "estimate", "lo", "hi", "n_mice_highest", "n_mice_lowest"]].round(5).to_dict(orient="records")
    run.finish(second_path_max_abs_diff_pair_counts=max_diff, summary=summary)


if __name__ == "__main__":
    main()
