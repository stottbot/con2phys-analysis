"""Q7 exploration: the best separating line or plane between narrow- and wide-spiking units, per region, and the narrow fraction it gives.

There are no cell-type labels, so "best" here means: a two-component Gaussian mixture with a shared covariance, fitted per region. With a shared
covariance the boundary where the two posteriors are equal is exactly a point (1 measure), a line (2) or a plane (3). Fitted on z-scored measures,
reported back in the measures' own units. Measures: trough-to-peak (ms), half-width (ms), log10 firing rate (Hz), from the saved Q7 unit table
(no recomputation of waveforms). Units with an inverted (positive-going) waveform are left out of the fit and counted.
Reported per Region and per set of measures: the boundary, BIC of one against two components (is there a second group at all), the share of units
the mixture cannot place (posterior between 0.1 and 0.9), the narrow fraction pooled and as the mean over mice with a bootstrap 95% CI over mice,
and agreement with the plain trough-to-peak cut at the 1-D boundary.
Second path: the 1-D boundary is also found as the lowest point of a kernel density estimate between the two component means.
The script reports estimates and confidence intervals and does not pick an answer.
Run: python q07_separating_plane.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.mixture import GaussianMixture

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_paths as P  # noqa: E402

SRC = Path("D:/analysis/con2phys/working/q07_fast_spiking_density/20261018_131747/unit_table.csv")
SETS = {"t2p": ["t2p_ms"], "t2p+halfwidth": ["t2p_ms", "halfwidth_ms"], "t2p+halfwidth+rate": ["t2p_ms", "halfwidth_ms", "log_rate"]}
N_INIT, SEED, N_BOOT = 20, 0, 10000
MIN_UNITS_PER_MOUSE = 5        # a mouse with fewer units in a Region gives no fraction for it (NaN, counted)


def fit(X):
    mu, sd = X.mean(0), X.std(0)
    Z = (X - mu) / sd
    g2 = GaussianMixture(2, covariance_type="tied", n_init=N_INIT, random_state=SEED).fit(Z)
    g1 = GaussianMixture(1, covariance_type="tied", random_state=SEED).fit(Z)
    nar = int(np.argmin(g2.means_[:, 0]))                       # the narrow component = the lower trough-to-peak mean
    wid = 1 - nar
    Si = np.linalg.inv(np.atleast_2d(g2.covariances_))
    w = Si @ (g2.means_[nar] - g2.means_[wid])                  # in z units: w.z + b > 0 means narrow
    b = -0.5 * (g2.means_[nar] + g2.means_[wid]) @ w + np.log(g2.weights_[nar] / g2.weights_[wid])
    w_raw = w / sd                                              # back to the measures' own units
    b_raw = b - (w * mu / sd).sum()
    post = g2.predict_proba(Z)[:, nar]
    return w_raw, b_raw, post, g1.bic(Z) - g2.bic(Z)


def main():
    U = pd.read_csv(SRC)
    n_all = len(U)
    ok = U[["t2p_ms", "halfwidth_ms", "rate_hz"]].notna().all(axis=1) & (U.rate_hz > 0)
    inv = U.inverted.astype(bool)
    U["log_rate"] = np.log10(U.rate_hz.where(U.rate_hz > 0))
    D = U[ok & ~inv].copy()
    out = P.make_run_dir("working", "q07_separating_plane")
    rng = np.random.default_rng(SEED)
    rows, per_mouse = [], []
    for reg, d in D.groupby("area"):
        cut1 = None
        for name, cols in SETS.items():
            w, b, post, dbic = fit(d[cols].to_numpy(float))
            narrow = post > 0.5
            if name == "t2p":
                cut1 = -b / w[0]
                x = d.t2p_ms.to_numpy()
                lo_m, hi_m = np.sort([x[narrow].mean(), x[~narrow].mean()])
                grid = np.linspace(lo_m, hi_m, 400)
                kde_valley = float(grid[np.argmin(gaussian_kde(x)(grid))])          # second path for the 1-D boundary
            fr = []
            for m, dm in d.assign(narrow=narrow).groupby("mouse"):
                f = float(dm.narrow.mean()) if len(dm) >= MIN_UNITS_PER_MOUSE else np.nan
                fr.append(f)
                per_mouse.append({"region": reg, "measures": name, "mouse": m, "n_units": len(dm), "frac_narrow": f})
            fr = np.array(fr)
            v = fr[np.isfinite(fr)]
            boot = v[rng.integers(0, len(v), size=(N_BOOT, len(v)))].mean(1)
            rows.append({"region": reg, "measures": name, "n_units": len(d),
                         "boundary": " + ".join(f"{wi:+.3f}*{c}" for wi, c in zip(w, cols)) + f" {b:+.3f} > 0 = narrow",
                         "t2p_cut_ms_1d": cut1, "kde_valley_ms_1d": kde_valley, "bic_gain_2_vs_1": float(dbic),
                         "frac_unplaced_post_0p1_0p9": float(((post > 0.1) & (post < 0.9)).mean()),
                         "frac_narrow_pooled": float(narrow.mean()), "frac_narrow_mouse_mean": float(v.mean()),
                         "ci_lo": float(np.percentile(boot, 2.5)), "ci_hi": float(np.percentile(boot, 97.5)), "n_mice": int(len(v)), "n_mice_nan": int((~np.isfinite(fr)).sum()),
                         "agree_with_1d_cut": float((narrow == (d.t2p_ms.to_numpy() < cut1)).mean())})
    T = pd.DataFrame(rows)
    T.to_csv(out / "separating_boundary_by_region.csv", index=False)
    PM = pd.DataFrame(per_mouse)
    PM.to_csv(out / "per_mouse_narrow_fraction.csv", index=False)
    # which Region is highest within each mouse (mice with all three Regions), per set of measures
    top = []
    for name, g in PM.groupby("measures"):
        W = g.pivot(index="mouse", columns="region", values="frac_narrow").dropna()
        top.append({"measures": name, "n_mice_complete": len(W), **{f"n_mice_region{r}_highest": int((W.idxmax(axis=1) == r).sum()) for r in W.columns}})
    TP = pd.DataFrame(top)
    TP.to_csv(out / "highest_region_per_mouse.csv", index=False)
    (out / "receipt.json").write_text(json.dumps({"script": "q07_separating_plane.py", "source": str(SRC), "n_units_table": n_all, "n_left_out_nan_or_zero_rate": int((~ok).sum()),
                                                  "n_left_out_inverted": int((ok & inv).sum()), "n_fitted": len(D), "model": "2-component Gaussian mixture, tied covariance, z-scored measures, per Region",
                                                  "n_init": N_INIT, "seed": SEED, "n_boot": N_BOOT, "min_units_per_mouse": MIN_UNITS_PER_MOUSE, "status": "exploration, not a decision"}, indent=1), encoding="utf-8")
    pd.set_option("display.width", 320); pd.set_option("display.max_colwidth", 90)
    print("OUT", out, "| fitted", len(D), "of", n_all, "| inverted left out", int((ok & inv).sum()), "| NaN or zero rate", int((~ok).sum()))
    print(T.drop(columns=["boundary"]).round(3).to_string(index=False))
    for _, r in T.iterrows():
        print(r.region, r.measures, "::", r.boundary)
    print(TP.to_string(index=False))


if __name__ == "__main__":
    main()
