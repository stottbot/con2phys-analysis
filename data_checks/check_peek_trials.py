"""Prints a quick look at the trial table of mice 1, 7 and 12.

For each mouse: raw trial count, trial count after the loader's exclusions, the column names, min/median/max of the three trial segments
(pre, stimulus-to-outcome, post), the value counts and run counts of variables A, B and C, the inter-trial interval, and the units per region.
Nothing is written to disk.
"""
import sys
sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import numpy as np, pandas as pd
import con2phys_io as IO
for mm in (1, 7, 12):
    m = IO.load_mouse(mm)
    import con2phys_paths as P
    t = pd.read_csv(P.mouse_data_dir(mm, "py") / "trial_data.csv")
    print("mouse", mm, "n trials (raw csv)", len(t), "after loader exclusions", len(m.trials), "cols", list(t.columns))
    seg = pd.DataFrame({"pre": t.stim_start - t.trial_start, "stim2out": t.outcome - t.stim_start, "post": t.trial_end - t.outcome})
    print(seg.describe().loc[["min", "50%", "max"]].round(3))
    for v in ("variable_A", "variable_B", "variable_C"):
        c = t[v]
        runs = (c != c.shift()).sum()
        print(v, c.value_counts().to_dict(), "runs", int(runs), "first half mean", round(float(c[: len(c)//2].mean()), 3), "second", round(float(c[len(c)//2:].mean()), 3))
    iti = (t.trial_start.shift(-1) - t.trial_end).dropna()
    print("ITI min/med/max", iti.min().round(3), iti.median().round(3), iti.max().round(3))
    print("units per area", m.units.groupby("area").size().to_dict())
