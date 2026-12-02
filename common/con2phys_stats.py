"""Shared statistics for the per-question scripts.

Default unit of analysis is the MOUSE (units within a mouse are not independent), so
CIs come from resampling mice. Every choice is an argument, none is hard-coded, so
each question's config block can expose it and the sensitivity sweeps can vary it.
"""
import numpy as np

# ---- defaults (each question's config block may override these) ------------
N_BOOT = 10000
CI = 95.0
SEED = 0
# ---------------------------------------------------------------------------


def bootstrap_mice(per_mouse, stat=np.nanmean, n_boot=N_BOOT, ci=CI, seed=SEED):
    """Mouse-level bootstrap of `stat` over a 1-D array of per-mouse values.

    Returns dict(estimate, lo, hi, n_mice, n_nan). Mice with NaN (missing) are dropped
    and COUNTED in n_nan so the caller can put it in the receipt (no silent drops).
    """
    x = np.asarray(per_mouse, dtype=float)
    n_nan = int(np.isnan(x).sum())
    x = x[~np.isnan(x)]
    if x.size == 0:
        return dict(estimate=np.nan, lo=np.nan, hi=np.nan, n_mice=0, n_nan=n_nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    boots = np.apply_along_axis(stat, 1, x[idx])
    a = (100.0 - ci) / 2.0
    lo, hi = np.percentile(boots, [a, 100.0 - a])
    return dict(estimate=float(stat(x)), lo=float(lo), hi=float(hi),
                n_mice=int(x.size), n_nan=n_nan)


def paired_difference_ci(a, b, n_boot=N_BOOT, ci=CI, seed=SEED):
    """Mouse-level bootstrap CI of mean(a - b) for two per-mouse arrays (same mice)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return bootstrap_mice(d, np.nanmean, n_boot, ci, seed)


def paired_percent_difference_ci(a, b, n_boot=N_BOOT, ci=CI, seed=SEED):
    """Mouse-level bootstrap CI of how many percent a is above b WITHIN each mouse, averaged over mice as a GEOMETRIC mean of the per-mouse ratios a/b:
    100 * (exp(mean(log(a / b))) - 1). Percentages are used because absolute values change units between
    questions. The geometric mean is used because a plain mean of per-mouse percentages is pulled up by mice whose reference value is small (Q5: 48%
    against 24% for the ratio of the group means). a and b must be positive in every mouse."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.nanmin(a) <= 0 or np.nanmin(b) <= 0:
        raise ValueError("percent difference needs positive values in every mouse")
    out = bootstrap_mice(np.log(a / b), np.nanmean, n_boot, ci, seed)
    for k in ("estimate", "lo", "hi"):
        out[k] = 100.0 * (float(np.exp(out[k])) - 1.0)
    return out


def winner_by_pairwise(values_by_area, higher_is_winner=True, n_boot=N_BOOT, ci=CI,
                       seed=SEED, no_diff_label="Not enough data / no differences"):
    """Optional pairwise rule for naming a winner; the question scripts do not use it. They report estimates and confidence intervals and do not pick an answer.

    values_by_area: {area_label: per-mouse array}, same mice in the same order.
    An area wins only if its paired difference to EVERY other area has a CI that
    excludes zero in the winning direction. Otherwise returns no_diff_label.
    Returns (label, detail) where detail holds every pairwise CI for the receipt.
    """
    areas = list(values_by_area)
    detail = {}
    for a in areas:
        for b in areas:
            if a == b:
                continue
            detail[f"{a} - {b}"] = paired_difference_ci(
                values_by_area[a], values_by_area[b], n_boot, ci, seed)
    for a in areas:
        wins = []
        for b in areas:
            if a == b:
                continue
            r = detail[f"{a} - {b}"]
            wins.append(r["lo"] > 0 if higher_is_winner else r["hi"] < 0)
        if all(wins):
            return a, detail
    return no_diff_label, detail
