"""Q6: Wilcoxon signed-rank test of the envelope cross-correlation peak lags against zero, per band and region pair (no recomputation of lags).

Tests the distribution of peak lags against zero with the Wilcoxon signed-rank test, as in Adhikari, Sigurdsson, Topiwala and Gordon 2010.
The unit is the mouse (one lag per mouse, band and pair; n = 18).
Reads per_mouse_pairs.csv of a q06_amplitude_xcorr.py run (path set in SRC). Positive lag = the first region of the pair leads.
Two-sided exact test (scipy.stats.wilcoxon); Holm correction across the 15 band-by-pair tests is given beside the raw p.
Second path: the sign test (binomial on the count of positive lags) is reported beside it as an independent check on the direction.
Writes wilcoxon_lag_vs_zero.csv and a receipt.json into a new run folder.
Run: python q06_axc_lag_stats.py
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_paths as P  # noqa: E402

SRC = "D:/analysis/con2phys/working/q06_amplitude_xcorr/20261201_195729/per_mouse_pairs.csv"
BANDS = ["theta_4_10", "theta_7_10", "beta_15_25", "lowgamma_45_65", "highgamma_70_90"]
PAIRS = ["1-2", "1-3", "2-3"]
COL = "lag_ms_rank"          # the run's primary lag (rank-transformed envelopes, parabolic peak); lag_ms_raw is tested too


def main():
    d = pd.read_csv(SRC)
    rows = []
    for col in (COL, "lag_ms_raw"):
        for b in BANDS:
            for p in PAIRS:
                x = d[(d.band == b) & (d.group == p)][col].to_numpy(float)
                assert len(x) == 18 and np.isfinite(x).all(), (b, p, len(x))
                w = stats.wilcoxon(x, alternative="two-sided", method="exact" if len(np.unique(np.abs(x))) == len(x) else "auto")
                npos = int((x > 0).sum())
                sign_p = float(stats.binomtest(npos, len(x), 0.5).pvalue)
                rows.append({"lag_column": col, "band": b, "pair": p, "direction": p.replace("-", ">"), "n_mice": len(x), "median_lag_ms": float(np.median(x)), "mean_lag_ms": float(x.mean()),
                             "n_mice_positive": npos, "wilcoxon_W": float(w.statistic), "wilcoxon_p": float(w.pvalue), "sign_test_p": sign_p})
    T = pd.DataFrame(rows)
    for col, g in T.groupby("lag_column"):                         # Holm step-down within each lag column (15 tests)
        o = g.sort_values("wilcoxon_p")
        m = len(o)
        adj = np.maximum.accumulate([min(1.0, (m - i) * pv) for i, pv in enumerate(o.wilcoxon_p)])
        T.loc[o.index, "wilcoxon_p_holm"] = adj
    out = P.make_run_dir("working", "q06_axc_lag_stats")
    T.to_csv(out / "wilcoxon_lag_vs_zero.csv", index=False)
    (out / "receipt.json").write_text(json.dumps({"script": "q06_axc_lag_stats.py", "source": SRC, "test": "Wilcoxon signed-rank vs 0, two-sided, unit = mouse (n 18)",
                                                  "correction": "Holm across the 15 band-by-pair tests, per lag column", "second_path": "sign test (binomial on count of positive lags)"}, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    print("OUT", out)
    print(T[T.lag_column == COL].drop(columns="lag_column").round(4).to_string(index=False))
    print("raw-lag column: Holm p below 0.05 in", int((T[T.lag_column == "lag_ms_raw"].wilcoxon_p_holm < 0.05).sum()), "of 15; rank column:", int((T[T.lag_column == COL].wilcoxon_p_holm < 0.05).sum()))
    a = T[T.lag_column == COL].set_index(["band", "pair"]); r = T[T.lag_column == "lag_ms_raw"].set_index(["band", "pair"])
    print("cells where the two lag columns disagree on Holm p < 0.05:", [k for k in a.index if (a.loc[k, "wilcoxon_p_holm"] < 0.05) != (r.loc[k, "wilcoxon_p_holm"] < 0.05)])


if __name__ == "__main__":
    main()
