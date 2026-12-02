"""Figure for Q3: does the event-triggered LFP change sign across depth in every mouse? Region 3, all 18 mice (reads the saved q03_laminar run only).

One small panel per mouse: event-triggered average LFP, depth (shallowest channel at the top, 20 um per channel, index 0 = deepest) by time
(+-150 ms around the Q3 detector's events), each panel on its own symmetric colour scale (the size differs a lot between mice; the shape is what is read).
Also writes flip_summary.csv: per mouse, the value at time 0 at each depth, the number of sign changes along depth
(counting only channels whose size at time 0 is at least 20% of that mouse's largest), and the depth of the largest positive and negative values.
Run: python fig_q03_laminar_all_mice.py [--run <q03_laminar run folder>]
"""
import argparse
import datetime
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_figstyle as FS  # noqa: E402
import con2phys_paths as P  # noqa: E402

DEFAULT_RUN = "D:/analysis/con2phys/working/q03_laminar/20261201_164705"
SPACING_UM = 20.0
MIN_FRAC = 0.2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=DEFAULT_RUN)
    a = ap.parse_args()
    run = Path(a.run)
    FS.apply_style()
    fig, axes = plt.subplots(3, 6, figsize=(26, 12.5), sharex=True)
    rows = []
    for mo, ax in zip(range(1, 19), axes.ravel()):
        z = np.load(run / f"laminar_m{mo}.npz")
        t, eta = z["t"], z["eta_event"]                # already in microvolts (q03_laminar.py saves uV, volts assumed)
        t_ms = t * 1000 if np.abs(t).max() < 5 else t
        depth = np.arange(eta.shape[0]) * SPACING_UM
        v = float(np.abs(eta).max())
        ax.imshow(eta, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-v, vmax=v, extent=[t_ms[0], t_ms[-1], depth[0], depth[-1] + SPACING_UM])
        ax.axvline(0, color="#555555", lw=0.8, ls=":")
        ax.set_title(f"mouse {mo}", fontsize=FS.FONT - 2)
        i0 = int(np.argmin(np.abs(t_ms)))
        prof = eta[:, i0]
        big = np.abs(prof) >= MIN_FRAC * np.abs(prof).max()
        s = np.sign(prof[big])
        n_flip = int((np.diff(s) != 0).sum())
        rows.append({"mouse": mo, "n_channels": eta.shape[0], "max_abs_uV": v, "n_sign_changes_at_t0": n_flip,
                     "depth_of_max_positive_um": float(depth[int(np.argmax(prof))]), "depth_of_max_negative_um": float(depth[int(np.argmin(prof))]),
                     "max_positive_uV": float(prof.max()), "max_negative_uV": float(prof.min())})
    for ax in axes[-1]:
        ax.set_xlabel("time from event (ms)")
    for ax in axes[:, 0]:
        ax.set_ylabel("depth (µm)")
    fig.suptitle("Region 3: average LFP around the detected events, by depth (red positive, blue negative; own colour scale per mouse)", fontsize=FS.FONT)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.92, bottom=0.07, hspace=0.3, wspace=0.25)
    out = Path(P.make_run_dir("working", "figure_iteration_q03_laminar"))
    df = pd.DataFrame(rows)
    df.to_csv(out / "flip_summary.csv", index=False)
    prov = ["script: fig_q03_laminar_all_mice.py", f"made: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}", f"source run: {run} (eta_event of each laminar_m*.npz)",
            "each panel has its own symmetric colour scale (max |value| of that mouse); values in microvolts assuming the data are volts",
            f"flip_summary.csv: sign changes at time 0 along depth, counting channels with |value| >= {MIN_FRAC} of the mouse's largest"]
    png = FS.save_figure(fig, out / "q03_laminar_region3_all_mice", prov)
    FS.write_live_page(png, FS.SCRATCHPAD_LIVE_DIR, [])
    print("OUT", out)
    print(df.round(0).to_string(index=False))


if __name__ == "__main__":
    main()
