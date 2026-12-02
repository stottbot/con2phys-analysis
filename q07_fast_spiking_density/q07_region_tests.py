"""Q7: formal tests on the per-mouse narrow-unit percentages, with the cuts in q07_answer_table.CUTS_MS and with one 0.40 ms cut for all regions.

Unit = the mouse (18 values per region, the same table as the answer). Friedman test across the three regions (repeated measures over mice), then
two-sided Wilcoxon signed-rank tests on each pair of regions with Holm correction over the three pairs; a sign test beside each as a second path.
Run: python q07_region_tests.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_paths as P  # noqa: E402
import q07_answer_table as QA  # noqa: E402


def tests(W, label):
    fr = stats.friedmanchisquare(W[1], W[2], W[3])
    rows = []
    for a, b in ((3, 2), (3, 1), (2, 1)):
        d = (W[a] - W[b]).to_numpy()
        w = stats.wilcoxon(d, alternative="two-sided", method="auto")
        npos, nneg = int((d > 0).sum()), int((d < 0).sum())
        sp = float(stats.binomtest(npos, npos + nneg, 0.5).pvalue)
        rows.append({"cuts": label, "pair": f"{a} vs {b}", "mean_diff_pct_points": float(d.mean() * 100), "n_mice_first_higher": npos, "n_mice_second_higher": nneg,
                     "wilcoxon_p": float(w.pvalue), "sign_test_p": sp})
    T = pd.DataFrame(rows)
    o = T.sort_values("wilcoxon_p")
    T.loc[o.index, "wilcoxon_p_holm"] = np.maximum.accumulate([min(1.0, (3 - i) * p) for i, p in enumerate(o.wilcoxon_p)])
    return float(fr.statistic), float(fr.pvalue), T


def main():
    U = pd.read_csv(QA.UT)
    D = U[~U.inverted.astype(bool)]
    out = P.make_run_dir("working", "q07_region_tests")
    allT = []
    for label, cuts in (("per-Region cuts", QA.CUTS_MS), ("one 0.40 ms cut", {1: 0.4, 2: 0.4, 3: 0.4})):
        W = QA.per_mouse(D, cuts)
        chi, p, T = tests(W, label)
        print(f"{label}: Friedman chi2(2) = {chi:.2f}, p = {p:.4g}, n mice = {len(W)}")
        allT.append(T)
    T = pd.concat(allT)
    T.to_csv(out / "region_tests.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.round(4).to_string(index=False))
    print("OUT", out)


if __name__ == "__main__":
    main()
