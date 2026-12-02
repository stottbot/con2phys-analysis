"""Q4 sensitivity: 100 ms spike-count correlation after removing each unit's slow rate changes, for several definitions of "slow".

Slow shared rate changes are removed following Mizuseki and Buzsaki (2014), who measure the count correlation against an instantaneous mean rate
so that covariation slower than the timescale of interest does not count; their instantaneous mean is the spike train smoothed with a Gaussian of
s.d. sqrt(T^2 + J^2), J = 5T, i.e. about 0.5 s for T = 100 ms.
Here: counts in 100 ms bins (the primary run's bins); each unit's slow rate = its own binned counts smoothed with a Gaussian of s.d. slow_sd_s; the
residual (count - slow rate) is correlated for every within-region pair (Pearson), averaged over pairs per mouse, then mean and CI over mice.
One column per slow_sd_s in slow_sds_s; "inf" = nothing removed (must reproduce the primary's mean_r).
Edges: the smoothing averages only real bins (normalised convolution), never zero padding. Second path: hand-written covariance on the residuals.
"""
import dataclasses
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_io as IO  # noqa: E402
import con2phys_results as R  # noqa: E402
import con2phys_throttle as TH  # noqa: E402
import con2phys_units as UN  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Q04SlowConfig(StrictConfig):
    fmt: str = "py"
    bin_s: float = 0.1
    slow_sds_s: str = "0.5,1,2,5,10,inf"   # Gaussian s.d. of the slow-rate estimate; 0.5 s is the Mizuseki and Buzsaki (2014) value for T = 100 ms
    min_units_per_area: int = 3
    mice: str = ""
    run_suffix: str = ""
    drop_units: str = ""
    seed: int = 0
    n_boot: int = 10000


def slow_rate(X, sd_bins):
    """Gaussian-smoothed counts per unit; edges use only real bins (smoothed data / smoothed ones)."""
    num = gaussian_filter1d(X, sd_bins, axis=1, mode="constant", cval=0.0, truncate=4.0)
    den = gaussian_filter1d(np.ones(X.shape[1]), sd_bins, mode="constant", cval=0.0, truncate=4.0)
    return num / den[None, :]


def pair_r(X):
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(X)
    return C[np.triu_indices(X.shape[0], k=1)]


def pair_r_manual(X):
    Xc = X - X.mean(axis=1, keepdims=True)
    cov = Xc @ Xc.T / (X.shape[1] - 1)
    sd = np.sqrt(np.diag(cov))
    with np.errstate(invalid="ignore", divide="ignore"):
        C = cov / np.outer(sd, sd)
    return C[np.triu_indices(X.shape[0], k=1)]


def tag(s):
    return "none" if s == "inf" else s.replace(".", "p") + "s"


def main(cfg_dict=None):
    cfg = Q04SlowConfig.from_dict(cfg_dict)
    TH.lower_priority()
    sds = [s.strip() for s in cfg.slow_sds_s.split(",")]
    run = R.Run("working", "q04_alt_slow_removed" + cfg.run_suffix, "q04_alt_slow_removed.py", cfg.to_dict(),
                notes="Sensitivity for Q4: 100 ms count correlation after subtracting each unit's Gaussian-smoothed rate, several s.d.")
    DROP = UN.load_drop_list(cfg.drop_units, run)
    rows, max_diff = [], 0.0
    for m in IO.all_mice(cfg.fmt, [int(x) for x in cfg.mice.split(",")] if cfg.mice else None):
        UN.apply_drop_list(m, DROP, run)
        for w_ in m.warnings:
            run.warn(f"mouse {m.mouse}: {w_}")
        n_bins = int(m.duration_s / cfg.bin_s)
        edges = np.arange(n_bins + 1) * cfg.bin_s
        for a in IO.AREAS:
            ids = m.area_units(a)
            if len(ids) < cfg.min_units_per_area:
                run.warn(f"mouse {m.mouse} area {a}: {len(ids)} units < {cfg.min_units_per_area}; skipped")
                continue
            X = np.vstack([np.histogram(m.spikes[i], bins=edges)[0] for i in ids]).astype(float)
            row = {"mouse": m.mouse, "group": a, "n_units": len(ids)}
            for s in sds:
                Xr = X if s == "inf" else X - slow_rate(X, float(s) / cfg.bin_s)
                r = pair_r(Xr)
                man = pair_r_manual(Xr)
                ok = np.isfinite(r) & np.isfinite(man)
                if ok.any():
                    max_diff = max(max_diff, float(np.max(np.abs(r[ok] - man[ok]))))
                n_nan = int((~np.isfinite(r)).sum())
                if n_nan:
                    run.warn(f"mouse {m.mouse} area {a} slow_sd {s}: {n_nan} of {len(r)} pairs have no defined correlation (a unit with zero variance); left out of the mean")
                row[f"mean_r_slow_{tag(s)}"] = float(np.nanmean(r)) if np.isfinite(r).any() else np.nan
            rows.append(row)
        print(f"mouse {m.mouse} done", flush=True)
    pm = pd.DataFrame(rows)
    run.table(pm, "per_mouse.csv")
    summary = {}
    for s in sds:
        col = f"mean_r_slow_{tag(s)}"
        gt = R.group_table(pm, col, n_boot=cfg.n_boot, seed=cfg.seed)
        run.table(gt, f"groups_{col}.csv")
        run.table(R.paired_table(pm, col, n_boot=cfg.n_boot, seed=cfg.seed), f"paired_{col}.csv")
        R.dots_figure(pm, col, "mean pairwise r", f"Q4 100 ms count correlation, slow rate (s.d. {s} s) removed", str(run.dir / f"fig_{col}"), footer=run.footer(),
                      n_boot=cfg.n_boot, seed=cfg.seed)
        summary[col] = gt[["group", "n_mice", "estimate", "lo", "hi", "n_mice_highest", "n_mice_lowest"]].round(5).to_dict(orient="records")
    run.finish(second_path_max_abs_diff_corrcoef_vs_manual=max_diff, summary=summary)


if __name__ == "__main__":
    main()
