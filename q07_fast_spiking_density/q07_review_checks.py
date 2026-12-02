"""Q7 robustness checks: does the Region 3 result survive the choices that could change it.

Reads the saved Q7 unit table (no recomputation of waveforms). Checks:
 A. the tests (Friedman; Wilcoxon 3 vs 2 with Holm over three pairs) at a range of single cuts, with and without the inverted units,
    and with the trough-to-peak time measured without interpolation;
 B. where the 42 inverted units are (per region) and what their trough-to-peak times look like;
 C. units per mouse and region (small denominators), and the result when mice with few units in a region are left out;
 D. pooled over units instead of mouse means (unit-level view);
 E. do narrow units fire faster than wide ones in each region (the "fast-spiking" part of the name);
 F. which mouse drives Region 1's wide CI.
Run: python q07_review_checks.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_paths as P  # noqa: E402
import q07_answer_table as QA  # noqa: E402


def frac(D, cut, col="t2p_ms"):
    return D.assign(n=D[col] < cut).groupby(["mouse", "area"]).n.mean().unstack()


def line(W):
    W = W.dropna()
    chi, pf, tt = QA.region_tests(W)
    by = {t["pair"]: t for t in tt}
    m = W.mean() * 100
    return {"n_mice": len(W), "r1": m[1], "r2": m[2], "r3": m[3], "friedman_p": pf, "p32_holm": by[(3, 2)]["p_holm"], "p32_raw": by[(3, 2)]["p"],
            "n_3_above_2": by[(3, 2)]["n_up"], "n_3_below_2": by[(3, 2)]["n_down"], "n_mice_r3_top": int((W.idxmax(axis=1) == 3).sum())}


def main():
    U = pd.read_csv(QA.UT)
    inv = U.inverted.astype(bool)
    D = U[~inv]
    out = P.make_run_dir("working", "q07_review_checks")
    pd.set_option("display.width", 260)
    rows = []
    for cut in (0.30, 0.33, 0.35, 0.36, 0.38, 0.40, 0.41, 0.42, 0.45, 0.50):
        rows.append({"check": "single cut", "cut_ms": cut, **line(frac(D, cut))})
    rows.append({"check": "inverted units kept in", "cut_ms": 0.40, **line(frac(U, 0.40))})
    rows.append({"check": "no interpolation", "cut_ms": 0.40, **line(frac(D, 0.40, "t2p_ms_no_upsample"))})
    n = D.groupby(["mouse", "area"]).size().unstack()
    for k in (5, 10):
        W = frac(D, 0.40).where(n >= k)
        rows.append({"check": f"mice with >= {k} units in every Region", "cut_ms": 0.40, **line(W)})
    A = pd.DataFrame(rows)
    A.to_csv(out / "A_tests_by_choice.csv", index=False)
    print("A. tests by choice"); print(A.round(4).to_string(index=False))
    # B. inverted units
    B = U.assign(inv=inv).groupby("area").agg(n_units=("inv", "size"), n_inverted=("inv", "sum")).assign(frac_inverted=lambda t: t.n_inverted / t.n_units)
    B["inverted_narrow_at_0p40"] = U[inv].assign(n=U[inv].t2p_ms < 0.40).groupby("area").n.sum()
    B["inverted_t2p_median_ms"] = U[inv].groupby("area").t2p_ms.median()
    B.to_csv(out / "B_inverted_units.csv"); print("B. inverted units"); print(B.round(3).to_string())
    # C. units per mouse and Region
    print("C. units per mouse and Region (inverted left out): min", n.min().to_dict(), "median", n.median().to_dict())
    print("   mice with fewer than 10 units:", {int(a): n.index[n[a] < 10].tolist() for a in n.columns})
    n.to_csv(out / "C_units_per_mouse_region.csv")
    # D. pooled over units
    Dp = D.assign(n=D.t2p_ms < 0.40).groupby("area").n.agg(["sum", "size"])
    ct = np.array([[Dp.loc[a, "sum"], Dp.loc[a, "size"] - Dp.loc[a, "sum"]] for a in (2, 3)])
    print("D. pooled over units at 0.40 ms:", (Dp["sum"] / Dp["size"]).round(3).to_dict(), "| Fisher exact 3 vs 2 p =", round(float(stats.fisher_exact(ct)[1]), 5), "(units are not independent within a mouse)")
    # E. rates of narrow against wide units
    E = []
    for a, d in D.groupby("area"):
        nar, wid = d[d.t2p_ms < 0.40].rate_hz, d[d.t2p_ms >= 0.40].rate_hz
        E.append({"region": a, "n_narrow": len(nar), "n_wide": len(wid), "median_rate_narrow_hz": nar.median(), "median_rate_wide_hz": wid.median(),
                  "mannwhitney_p": float(stats.mannwhitneyu(nar, wid, alternative="two-sided").pvalue), "frac_narrow_above_5hz": float((nar > 5).mean()), "frac_narrow_below_1hz": float((nar < 1).mean())})
    E = pd.DataFrame(E); E.to_csv(out / "E_rates_narrow_vs_wide.csv", index=False); print("E. firing rate, narrow against wide (unit level)"); print(E.round(4).to_string(index=False))
    # F. Region 1 per mouse
    W = frac(D, 0.40)
    print("F. Region 1 per mouse, % narrow (n units):", {int(m): f"{100 * W.loc[m, 1]:.0f} ({int(n.loc[m, 1])})" for m in W.index})
    print("   Region 3 per mouse:", {int(m): f"{100 * W.loc[m, 3]:.0f} ({int(n.loc[m, 3])})" for m in W.index})
    print("OUT", out)


if __name__ == "__main__":
    main()
