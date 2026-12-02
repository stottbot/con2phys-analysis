"""Counts trial segments longer than 30, 60 and 100 s in every mouse and prints the maximum segment length.

Segments are pre (trial_start to stim_start), stim_outcome (stim_start to outcome) and post (outcome to trial_end).
The 100 s threshold is the loader's implausible-segment limit (con2phys_io.MAX_PLAUSIBLE_SEGMENT_S). Reads the trial tables only; nothing is written to disk.
"""
import sys
sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import numpy as np, pandas as pd
import con2phys_paths as P
rows = []
for mouse in range(1, P.N_MICE + 1):
    t = pd.read_csv(P.mouse_data_dir(mouse, "py") / "trial_data.csv")
    class m:   # stand-in object that holds only the mouse number
        pass
    m.mouse = mouse
    seg = {"pre": t.stim_start - t.trial_start, "stim_outcome": t.outcome - t.stim_start, "post": t.trial_end - t.outcome}
    for k, v in seg.items():
        for thr in (30, 60, 100):
            rows.append((m.mouse, k, thr, int((v > thr).sum()), float(v.max())))
d = pd.DataFrame(rows, columns=["mouse", "segment", "thr_s", "n_over", "max_s"])
p = d[d.thr_s == 30].pivot(index="mouse", columns="segment", values="n_over")
mx = d[d.thr_s == 30].pivot(index="mouse", columns="segment", values="max_s").round(1)
print("n segments > 30 s"); print(p.T.to_string())
print("max segment (s)"); print(mx.T.to_string())
print("total >30:", d[d.thr_s == 30].groupby("segment").n_over.sum().to_dict(), " >60:", d[d.thr_s == 60].groupby("segment").n_over.sum().to_dict(), " >100:", d[d.thr_s == 100].groupby("segment").n_over.sum().to_dict())
