"""Q13: which area has the highest dimensionality of neural activity (stimulus presentation to outcome segments)?

Primary measure is the participation ratio (PR) of the unit covariance; the number of PCs needed for a variance fraction and factor analysis are checks.
Unit counts are matched across areas within a mouse (minimum-unit rule; unmatched is a sensitivity analysis); single-trial binned activity is primary,
trial-averaged activity is a sensitivity analysis. Mice below the minimum unit count are excluded from the matched variant and counted.
Choices: 50 ms bins; each stimulus-to-outcome segment capped at max_seg_s (the table has intervals up to 60 s); covariance of raw counts is primary
and z-scored counts are a sensitivity analysis (PR on raw counts is dominated by high-rate units).
Second path: PR from the singular values of the centred data matrix instead of the covariance eigenvalues.
Writes per-mouse tables, group and paired tables with bootstrap CIs over mice, dot figures, and eigenvalue_spectra.csv (normalised eigenvalues per mouse,
area, variant, draw 0) for plotting. The script reports estimates and confidence intervals and does not pick an answer.
"""
import dataclasses
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis
from sklearn.model_selection import cross_val_score

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_checkpoint as CK  # noqa: E402
import con2phys_io as IO  # noqa: E402
import con2phys_results as R  # noqa: E402
import con2phys_units as UN  # noqa: E402
import trial_common as T  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Q13Config(StrictConfig):
    fmt: str = "py"
    mice: str = ""
    bin_s: float = 0.05
    max_seg_s: float = 3.0
    min_seg_s: float = 0.1
    min_units: int = 8                 # minimum units in the smallest area for the matched variant
    n_draws: int = 10
    var_fraction: float = 0.8
    fa_max_factors: int = 10
    fa_draws: int = 3                  # factor analysis is slow: only the first fa_draws draws
    fa_max_bins: int = 20000
    peth_len_s: float = 0.4            # trial-averaged variant: bins from stim_start to stim_start + peth_len_s
    peth_min_trial_frac: float = 0.5
    n_boot: int = 10000
    seed: int = 0
    run_suffix: str = ""               # non-empty writes to its own folder (alternative runs)
    drop_units: str = ""


def binned_matrix(m, ids, cfg):
    """units x bins, single-trial bins from stim_start to min(outcome, stim_start+max_seg_s), concatenated across trials (full bins only)."""
    tr = m.trials
    t0 = tr.stim_start.to_numpy()
    t1 = np.minimum(tr.outcome.to_numpy(), t0 + cfg.max_seg_s)
    cols = []
    for a, b in zip(t0, t1):
        nb = int((b - a) / cfg.bin_s)
        if b - a < cfg.min_seg_s or nb < 1:
            continue
        edges = a + np.arange(nb + 1) * cfg.bin_s
        cols.append(np.vstack([np.diff(np.searchsorted(m.spikes[int(i)], edges)) for i in ids]))
    return np.hstack(cols).astype(float) if cols else np.zeros((len(ids), 0))


def peth_matrix(m, ids, cfg):
    """units x lag-bins, mean over trials of counts in bins aligned to stim_start; a bin needs >= peth_min_trial_frac of trials still in the segment."""
    tr = m.trials
    t0, t1 = tr.stim_start.to_numpy(), tr.outcome.to_numpy()
    nb = int(cfg.peth_len_s / cfg.bin_s)
    edges = t0[:, None] + np.arange(nb + 1)[None, :] * cfg.bin_s
    inside = edges[:, 1:] <= t1[:, None]
    good = inside.mean(axis=0) >= cfg.peth_min_trial_frac
    M = np.full((len(ids), nb), np.nan)
    for k, i in enumerate(ids):
        C = np.diff(np.searchsorted(m.spikes[int(i)], edges.ravel()).reshape(edges.shape), axis=1).astype(float)
        C[~inside] = np.nan
        M[k] = np.nanmean(C, axis=0)
    return M[:, good], int(good.sum()), nb


def pr_eig(X):
    """participation ratio from covariance eigenvalues (units x samples input); also returns normalised spectrum."""
    Xc = X - X.mean(axis=1, keepdims=True)
    lam = np.clip(np.linalg.eigvalsh(Xc @ Xc.T / max(Xc.shape[1] - 1, 1)), 0, None)[::-1]
    return float(lam.sum() ** 2 / (lam ** 2).sum()) if (lam ** 2).sum() > 0 else np.nan, lam


def pr_svd(X):
    """Second path: PR from singular values of the centred data matrix (lambda_i = s_i^2 / (n-1))."""
    Xc = X - X.mean(axis=1, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    lam = s ** 2 / max(Xc.shape[1] - 1, 1)
    return float(lam.sum() ** 2 / (lam ** 2).sum()) if (lam ** 2).sum() > 0 else np.nan


def n_pcs(lam, frac):
    c = np.cumsum(lam) / lam.sum()
    return int(np.searchsorted(c, frac) + 1)


def fa_dim(X, cfg, rng):
    B = X.T
    if B.shape[0] > cfg.fa_max_bins:
        B = B[rng.choice(B.shape[0], cfg.fa_max_bins, replace=False)]
    B = B[:, B.std(axis=0) > 0]
    if B.shape[1] < 3:
        return np.nan, np.nan
    K = B.shape[1]
    qmax = max(q for q in range(1, K) if (K - q) ** 2 >= K + q) if K > 3 else 1
    qmax = min(qmax, cfg.fa_max_factors)
    scores = [cross_val_score(FactorAnalysis(n_components=q, random_state=0), B, cv=3).mean() for q in range(1, qmax + 1)]
    best = int(np.argmax(scores) + 1)
    return best, float(best == qmax)


def main(cfg_dict=None):
    cfg = Q13Config.from_dict(cfg_dict)
    run = R.Run("working", "q13_dimensionality" + cfg.run_suffix, "q13_dimensionality.py", cfg.to_dict(),
                notes="Participation ratio per area and mouse; matched and unmatched unit counts; second path PR via SVD.")
    rng = np.random.default_rng(cfg.seed)
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else None
    ck = CK.Checkpoint(run, cfg.to_dict(), "q13_dimensionality.py", mice)
    rows, spectra = ck.list(), ck.list()
    st = ck.state(max_pr_diff=0.0)
    DROP = UN.load_drop_list(cfg.drop_units, run)
    for m in ck.mice(IO.all_mice, cfg.fmt):
        UN.apply_drop_list(m, DROP, run)
        rng = np.random.default_rng([cfg.seed, m.mouse])
        for w in m.warnings:
            run.warn(f"mouse {m.mouse}: {w}")
        counts = {a: len(m.area_units(a)) for a in IO.AREAS}
        K = min(counts.values())
        for variant in ("matched", "unmatched"):
            if variant == "matched" and K < cfg.min_units:
                run.warn(f"mouse {m.mouse}: smallest area has {K} units < min_units {cfg.min_units}; excluded from the matched variant")
                continue
            n_draw = cfg.n_draws if variant == "matched" else 1
            for a in IO.AREAS:
                acc = []
                for d in range(n_draw):
                    ids = T.match_units(m, K, rng)[a] if variant == "matched" else m.area_units(a)
                    X = binned_matrix(m, ids, cfg)
                    if X.shape[1] < 100:
                        run.warn(f"mouse {m.mouse} area {a}: only {X.shape[1]} bins; skipped")
                        continue
                    r = {}
                    r["pr_raw"], lam = pr_eig(X)
                    r["n_bins"] = X.shape[1]
                    if d == 0:
                        spectra.append((m.mouse, a, variant, "raw", ";".join(f"{v:.6g}" for v in lam / lam.sum())))
                    r["pcs_to_frac"] = n_pcs(lam, cfg.var_fraction)
                    sd = X.std(axis=1)
                    Xz = X[sd > 0] / sd[sd > 0, None]
                    r["pr_zscored"], _ = pr_eig(Xz) if len(Xz) > 1 else (np.nan, None)
                    r["pr_second_path_svd"] = pr_svd(X)
                    st["max_pr_diff"] = max(st["max_pr_diff"], abs(r["pr_raw"] - r["pr_second_path_svd"]))
                    Mp, nbins_used, nb = peth_matrix(m, ids, cfg)
                    r["pr_trial_averaged"] = pr_eig(Mp)[0] if Mp.shape[1] >= 3 else np.nan
                    r["n_peth_bins_used"] = nbins_used
                    if d < cfg.fa_draws:
                        r["fa_dim"], r["fa_dim_at_top_of_range"] = fa_dim(X, cfg, rng)
                    acc.append(r)
                if acc:
                    df = pd.DataFrame(acc)
                    rows.append({"mouse": m.mouse, "group": a, "variant": variant, "n_units_used": K if variant == "matched" else counts[a],
                                 "n_draws": len(acc), **df.mean(numeric_only=True).to_dict()})
        print(f"mouse {m.mouse} done", flush=True)
    pm = pd.DataFrame(rows)
    run.table(pm, "per_mouse_all.csv")
    run.table(pd.DataFrame(spectra, columns=["mouse", "area", "variant", "kind", "normalised_eigenvalues"]), "eigenvalue_spectra.csv")
    summary = {}
    for variant in ("matched", "unmatched"):
        sub = pm[pm.variant == variant]
        for col, lab in (("pr_raw", "participation ratio (raw counts)"), ("pr_zscored", "participation ratio (z-scored)"),
                         ("pcs_to_frac", f"PCs to {int(cfg.var_fraction * 100)}% variance"), ("fa_dim", "factor-analysis dimension (CV likelihood)"),
                         ("pr_trial_averaged", "participation ratio (trial-averaged PETH)")):
            if col not in sub or sub.loc[sub[col].notna(), "mouse"].nunique() < 6:
                run.warn(f"{col}_{variant}: fewer than 6 mice with a value; group table and figure not produced")
                continue
            name = f"{col}_{variant}"
            gt = R.group_table(sub, col, n_boot=cfg.n_boot, seed=cfg.seed)
            run.table(gt, f"groups_{name}.csv")
            run.table(R.paired_table(sub, col, n_boot=cfg.n_boot, seed=cfg.seed), f"paired_{name}.csv")
            R.dots_figure(sub, col, lab, f"Q13 {lab}, {variant} units", str(run.dir / f"fig_{name}"), footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
            summary[name] = gt[["group", "n_mice", "estimate", "lo", "hi", "n_mice_highest"]].round(4).to_dict(orient="records")
    ck.finish()
    run.finish(second_path_max_abs_diff_pr_eig_vs_svd=st["max_pr_diff"], summary=summary)


if __name__ == "__main__":
    main()
