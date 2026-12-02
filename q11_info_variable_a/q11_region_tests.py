"""Q11: formal tests of whether the regions differ in decoding of variable A, from the saved Q11 run (no recomputation).

For each measure (balanced accuracy, AUC, mutual information in bits), fold type (blocked, random) and unit matching (matched, unmatched), best segment
chosen without the held-out trials: Friedman across the three regions on the mice with all three, then paired Wilcoxon signed-rank tests on each pair
with Holm correction over the three pairs.
The mouse is the unit. Writes region_tests.csv and receipt.json.
Run: python q11_region_tests.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_paths as P  # noqa: E402

SRC = Path("D:/analysis/con2phys/working/q11_info_variable_a/20261018_132554")


def main():
    pm = pd.read_csv(SRC / "per_mouse_all.csv")
    out = Path(P.make_run_dir("working", "q11_region_tests"))
    rows = []
    for variant in ("matched", "unmatched"):
        for cv in ("blocked", "random"):
            for col in ("bal_acc", "auc", "mi_bits"):
                d = pm[(pm.variant == variant) & (pm.cv == cv) & (pm.segment == "best_nested")]
                W = d.pivot(index="mouse", columns="group", values=col).dropna()
                fr = stats.friedmanchisquare(W[1], W[2], W[3])
                ps, pr = [], [(1, 2), (1, 3), (2, 3)]
                for a, b in pr:
                    ps.append(float(stats.wilcoxon(W[a] - W[b]).pvalue))
                o = sorted(range(3), key=lambda i: ps[i])
                ph, run = [None] * 3, 0.0
                for rank, i in enumerate(o):
                    run = max(run, min(1.0, (3 - rank) * ps[i]))
                    ph[i] = run
                r = {"variant": variant, "cv": cv, "measure": col, "n_mice": len(W), "mean_1": W[1].mean(), "mean_2": W[2].mean(), "mean_3": W[3].mean(),
                     "top_1": int((W.idxmax(axis=1) == 1).sum()), "top_2": int((W.idxmax(axis=1) == 2).sum()), "top_3": int((W.idxmax(axis=1) == 3).sum()),
                     "friedman_chi2": float(fr.statistic), "friedman_p": float(fr.pvalue)}
                for (a, b), p, h in zip(pr, ps, ph):
                    r[f"wilcoxon_p_{a}v{b}"], r[f"holm_p_{a}v{b}"] = p, h
                rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(out / "region_tests.csv", index=False)
    (out / "receipt.json").write_text(json.dumps({"script": "q11_region_tests.py", "source": str(SRC), "rows": rows}, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(T[["variant", "cv", "measure", "n_mice", "mean_1", "mean_2", "mean_3", "top_1", "top_2", "top_3", "friedman_p", "holm_p_1v2", "holm_p_1v3", "holm_p_2v3"]].round(3).to_string(index=False))
    print("OUT", out)


if __name__ == "__main__":
    main()
