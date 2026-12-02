"""Compare FieldTrip and Python connectivity results for Q5 and Q6 (step 3 of 3 of the FieldTrip cross-check).

Reads <python run>/per_mouse_undirected.csv and per_mouse_directed.csv (written by q05_q06_connectivity.py) and the FieldTrip CSV from fieldtrip_xcheck_q5q6.m.
Reports, per measure and band: number of mouse x pair values compared, max and mean absolute difference, Pearson r, and for the signed measures (PSI, Granger)
how often the two methods give the same sign and the same net direction per mouse and pair.
Differences are described only; no threshold is applied and neither method is declared correct.
Writes fieldtrip_vs_python_summary.csv, fieldtrip_vs_python_values.csv and fieldtrip_vs_python_summary.txt into the output folder.
Run: python compare_fieldtrip_q5q6.py <python_run_folder> <fieldtrip_results.csv> <out_folder>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

py_run, ft_csv, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
U = pd.read_csv(py_run / "per_mouse_undirected.csv")
D = pd.read_csv(py_run / "per_mouse_directed.csv")
F = pd.read_csv(ft_csv)
mice = sorted(set(F.mouse))
rows = []
for meas in ("coh", "icoh", "wpli"):
    for band in ("theta_4_10", "beta_13_30", "gamma_30_80", "broad_1_100"):
        py = U[U.mouse.isin(mice)][["mouse", "group", f"{meas}_{band}"]].rename(columns={"group": "pair", f"{meas}_{band}": "python"})
        ft = F[(F.measure == meas) & (F.band == band)][["mouse", "pair", "value"]].rename(columns={"value": "fieldtrip"})
        rows.append((meas, band, py.merge(ft, on=["mouse", "pair"], how="outer", indicator=True)))
for band in ("theta_4_10", "beta_13_30", "gamma_30_80"):
    py = D[D.mouse.isin(mice)][["mouse", "group", f"psi_{band}"]].rename(columns={"group": "pair", f"psi_{band}": "python"})
    ft = F[(F.measure == "psi") & (F.band == band)][["mouse", "pair", "value"]].rename(columns={"value": "fieldtrip"})
    rows.append(("psi", band, py.merge(ft, on=["mouse", "pair"], how="outer", indicator=True)))
py = D[D.mouse.isin(mice)][["mouse", "group", "gc_order20"]].rename(columns={"group": "pair", "gc_order20": "python"})
ft = F[F.measure == "gc_order20"][["mouse", "pair", "value"]].rename(columns={"value": "fieldtrip"})
rows.append(("gc_order20", "broad", py.merge(ft, on=["mouse", "pair"], how="outer", indicator=True)))

summ, lines = [], []
for meas, band, m in rows:
    miss = int((m._merge != "both").sum())
    b = m[m._merge == "both"]
    d = (b.python - b.fieldtrip).abs()
    r = float(np.corrcoef(b.python, b.fieldtrip)[0, 1]) if len(b) > 2 else np.nan
    rec = {"measure": meas, "band": band, "n_compared": len(b), "n_unmatched": miss, "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
           "mean_abs_python": float(b.python.abs().mean()), "pearson_r": r}
    if meas in ("psi", "gc_order20"):
        rec["same_sign_frac"] = float((np.sign(b.python) == np.sign(b.fieldtrip)).mean())
        if meas == "gc_order20":
            # net direction per mouse and unordered pair: sign of GC(i>j) - GC(j>i)
            pv, fv = b.set_index(["mouse", "pair"]).python, b.set_index(["mouse", "pair"]).fieldtrip
            agree = []
            for (mo, pr) in pv.index:
                i, j = pr.split(">")
                rev = f"{j}>{i}"
                if (mo, rev) in pv.index and int(i) < int(j):
                    agree.append(np.sign(pv[(mo, pr)] - pv[(mo, rev)]) == np.sign(fv[(mo, pr)] - fv[(mo, rev)]))
            rec["net_direction_agree_frac"] = float(np.mean(agree)) if agree else np.nan
            rec["n_net_direction_pairs"] = len(agree)
    summ.append(rec)
S = pd.DataFrame(summ)
out.mkdir(parents=True, exist_ok=True)
S.to_csv(out / "fieldtrip_vs_python_summary.csv", index=False)
pd.concat([m.assign(measure=meas, band=band) for meas, band, m in rows]).to_csv(out / "fieldtrip_vs_python_values.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", lambda v: f"{v:.5g}"):
    txt = S.to_string(index=False)
(out / "fieldtrip_vs_python_summary.txt").write_text(f"Python run: {py_run}\nFieldTrip csv: {ft_csv}\nmice: {mice}\n\n{txt}\n")
print(f"Python run {py_run.name}; mice {mice}\n{txt}")
