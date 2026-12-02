"""Figure for q03_laminar.py (Q3): depth profile of the Region 3 LFP and of the ripple-band events. Style: con2phys_figstyle.py.

Example mouse = the one with the most Region 3 channels (ties: lowest mouse number). Depth axis: shallowest channel at the top (channel index 0 = deepest).
  a  log10 PSD, each frequency z-scored across depth          b  channel x channel correlation (first corr_s s)
  c  event-triggered LFP (depth x time)                        d  its CSD (event)
  e  control-time LFP and CSD on the SAME colour scales as c and d
  f  all mice: band power vs relative depth, each mouse's log10 band power minus its own mean over depth (thin), mean over mice (bold)
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_figstyle as FS  # noqa: E402
import con2phys_paths as P  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

BANDS = ["delta", "theta", "beta", "gamma"]
BAND_LABEL = {"delta": "delta 1-4 Hz", "theta": "theta 6-10 Hz", "beta": "beta 15-30 Hz", "gamma": "gamma 30-80 Hz"}
GRID = np.linspace(0, 1, 21)


def latest_run():
    runs = sorted((P.ANALYSIS_ROOT / "working" / "q03_laminar").iterdir())
    return str([r for r in runs if (r / "receipt.json").exists()][-1])


def sym_lim(*arrs):
    v = max(float(np.nanmax(np.abs(a))) for a in arrs)
    return -v, v


def build(run_dir):
    run_dir = Path(run_dir)
    rec = json.load(open(run_dir / "receipt.json"))
    cfg = rec["config"]
    spacing = float(cfg["spacing_um"])
    pm = pd.read_csv(run_dir / "per_mouse.csv")
    pc = pd.read_csv(run_dir / "per_channel.csv")
    ex = int(pm.sort_values(["n_channels", "mouse"], ascending=[False, True]).iloc[0]["mouse"])
    d = np.load(run_dir / f"laminar_m{ex}.npz")
    nch = d["psd"].shape[0]
    depth = np.arange(nch) * spacing                      # um above the deepest channel
    depth_csd = depth[1:-1]
    t_ms = d["t"] * 1000
    warnings = list(rec.get("warnings", []))[:0]          # warnings go to the provenance file, not onto the page
    FS.apply_style()
    fig = plt.figure(figsize=(26, 17))
    gs = fig.add_gridspec(2, 4, left=0.05, right=0.97, top=0.95, bottom=0.07, wspace=0.42, hspace=0.32)
    # a: PSD z-scored across depth per frequency
    ax = fig.add_subplot(gs[0, 0])
    L = np.log10(d["psd"])
    Z = (L - L.mean(axis=0, keepdims=True)) / L.std(axis=0, keepdims=True)
    zl = np.nanmax(np.abs(Z))
    im = ax.pcolormesh(d["freq"], depth, Z, cmap="RdBu_r", vmin=-zl, vmax=zl, shading="nearest")
    ax.set_xscale("log")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("depth above deepest channel (µm)")
    ax.set_title(f"a  power, z across depth")
    fig.colorbar(im, ax=ax, label="z")
    # b: correlation
    ax = fig.add_subplot(gs[0, 1])
    C = d["corr"]
    im = ax.pcolormesh(depth, depth, C, cmap="viridis", vmin=float(np.nanmin(C)), vmax=1.0, shading="nearest")
    ax.set_aspect("equal")
    ax.set_xlabel("depth (µm)")
    ax.set_ylabel("depth (µm)")
    ax.set_title("b  LFP correlation")
    fig.colorbar(im, ax=ax, label="r")
    # c-e: ETA and CSD, event and control on shared scales
    vl = sym_lim(d["eta_event"], d["eta_control"])
    ce, cc = d["csd_event"] / 1000.0, d["csd_control"] / 1000.0     # uV/mm^2 -> mV/mm^2 for readable colour-bar numbers
    cl = sym_lim(ce, cc)
    panels = [(gs[0, 2], d["eta_event"], depth, vl, "c  LFP at events", "µV"),
              (gs[0, 3], ce, depth_csd, cl, "d  CSD at events", "mV/mm²"),
              (gs[1, 0], d["eta_control"], depth, vl, "e  LFP at control times", "µV"),
              (gs[1, 1], cc, depth_csd, cl, "e  CSD at control times", "mV/mm²")]
    for g, A, yy, lim, title, unit in panels:
        ax = fig.add_subplot(g)
        im = ax.pcolormesh(t_ms, yy, A, cmap="RdBu_r", vmin=lim[0], vmax=lim[1], shading="nearest")
        ax.set_xlabel("time from event (ms)")
        ax.set_ylabel("depth (µm)")
        ax.set_ylim(depth[0] - spacing / 2, depth[-1] + spacing / 2)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label=unit)
    # f: band power vs relative depth, all mice
    sub = gs[1, 2:].subgridspec(1, 5, wspace=0.15, width_ratios=[0.45, 1, 1, 1, 1])   # column 0 = spacer for panel e's colour-bar label
    col = FS.REGION_COLORS[int(cfg["area"])]
    f_check = {}
    for i, b in enumerate(BANDS):
        ax = fig.add_subplot(sub[0, i + 1])
        key = f"log10_{b}_uV2"
        curves, xs = [], []
        for mid, g in pc.groupby("mouse"):
            y = g["rel_depth"].to_numpy()
            x = g[key].to_numpy() - g[key].mean()
            ax.plot(x, y, color=col, lw=1, alpha=0.6)
            curves.append(np.interp(GRID, y, x))
            xs.append(x)
        mean = np.mean(curves, axis=0)
        ax.plot(mean, GRID, color="black", lw=4)
        allx = np.concatenate(xs + [mean])
        pad = (allx.max() - allx.min()) * FS.PAD_FRAC
        ax.set_xlim(allx.min() - pad, allx.max() + pad)
        ax.set_ylim(-0.02, 1.02)
        ax.axvline(0, color="#999999", lw=1)
        ax.set_title(BAND_LABEL[b].replace(" ", "\n", 1))
        ax.set_xlabel("Δ log10 power" if i == 0 else "")
        if i == 0:
            ax.set_ylabel("relative depth (1 = superficial)")
        else:
            ax.set_yticklabels([])
        f_check[b] = {"mean_top_minus_bottom": float(mean[-1] - mean[0]), "n_mice": len(curves)}
    return fig, ex, nch, rec, warnings, f_check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    a = ap.parse_args()
    run = a.run or latest_run()
    fig, ex, nch, rec, warnings, f_check = build(run)
    full = rec["config"].get("run_suffix", "") == "" and rec["config"].get("mice", "") == ""
    out = Path(P.make_run_dir("working", "figure_iteration_q03_laminar"))
    prov = ["script: fig_q03_laminar.py (style: con2phys_figstyle.py)", f"made: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
            f"source run: {run} (question script {rec.get('question_script')}, code git {rec.get('code_git_hash')}, full run: {full})",
            f"example mouse (panels a-e): mouse {ex}, Region {rec['config']['area']}, {nch} channels, {rec['config']['spacing_um']} um apart; depth 0 = deepest channel (index 0)",
            "a: log10 Welch PSD (2 s Hann, 50% overlap, whole recording) 1-100 Hz; each frequency z-scored across channels",
            f"b: Pearson correlation of the raw LFP, first {rec['config']['corr_s']} s",
            "c, e: event-triggered mean LFP (uV, volts assumed) at the primary Q3 events (100-200 Hz, 3 SD) and at control times (each event shifted by a random +-5..60 s); same colour scale",
            f"d, e: CSD = -(second spatial difference)/h^2, h = 20 um, ends dropped, conductivity not applied (uV/mm^2); 3-channel Hamming smoothing: {rec['config']['csd_hamming3']}; same colour scale",
            "f: all mice, per channel log10 band power (uV^2) minus that mouse's mean over channels; thin = one mouse, bold black = mean over mice after interpolation to 21 relative depths; grey line = 0",
            f"f check: {json.dumps(f_check)}", f"source run warnings: {rec.get('warnings')}"]
    png = FS.save_figure(fig, out / "q03_laminar_region3", prov)
    FS.write_live_page(png, FS.SCRATCHPAD_LIVE_DIR, warnings, title=FS.SCRATCHPAD_TITLE)
    print("OUT", png)
    print("EXAMPLE MOUSE", ex, nch)
    print("F_CHECK", json.dumps(f_check))


if __name__ == "__main__":
    main()
