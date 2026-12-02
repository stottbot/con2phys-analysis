"""Main figure for Q3: ripple-band event density by region, with the spectra shown first (LFP sampled at 500 Hz).

Spectra panel: the mean log10 power spectrum of each mouse and region, 1-250 Hz (250 Hz is the Nyquist frequency of the 500 Hz LFP),
  one thin line per mouse (18 per region), bold line = mean over mice; the grey band marks the detector band (100-200 Hz).
Event panel (events per minute, primary detector settings band 100-200 Hz, threshold 3.0 SD): detected-event density per region and the same detector
  on a phase-randomised copy of each channel (the noise floor). One dot per mouse (best channel), black square and bar =
  mean and 95% CI over the 18 mice from the saved groups tables.
Event/control power spectra, peri-event spiking and example events are read from the saved q03_event_checks run.
Reads saved outputs only; the only computation is the dot check (mean of the dots reproduces the saved estimate) and the mean of the spectra.

Each run writes a new folder (png, pdf, svg, provenance.txt) and refreshes the live page (FS.PRIMARY_LIVE_DIR).
Run: python fig_q03_ripples.py [--run <q03_ripples run folder>]
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_figstyle as FS  # noqa: E402
import con2phys_paths as P  # noqa: E402

DEFAULT_RUN = "D:/analysis/con2phys/working/q03_ripples/20261018_143448"   # full run with the primary detector settings
BAND, THR = "100-200", 3.0
PANELS = [("density_per_min", "detected events"),
          ("noise_floor_per_min", "same detector on\nphase-randomised\ncopies (noise floor)"),
          ("density_minus_floor", "detected events\nminus noise floor")]
SEED = 0
SPECTRUM_LW = 1.0
SPECTRUM_ALPHA = 0.35


CHECKS_RUN = Path("D:/analysis/con2phys/working/q03_event_checks/20261201_162433")   # q03_event_checks.py: event/control spectrum and peri-event spiking
EXAMPLE_MOUSE = 1          # example traces: the first mouse (no clock offset); events drawn at random with a fixed seed, not picked by eye
N_EXAMPLES = 3
TRACE_HALF_S = 0.25
MAX_CHANNELS = 12          # same channel subset as q03_ripples.py


def add_right_column(fig, spec, ax_s, ax_p, pm, warnings):
    """Draw (a) example events, 3 regions x N_EXAMPLES: LFP of the detection channel (median of the region's analysed channels subtracted, as in the detector),
    its 100-200 Hz filtered version, and a raster of the region's units; (b) event / control power spectrum (log10 ratio) per mouse and mean;
    (c) spiking of the region's units around events divided by control times (mean over mice)."""
    from scipy import signal
    import con2phys_io as IO
    # (a) example traces
    m = IO.load_mouse(EXAMPLE_MOUSE)
    ev_all = np.load(Path(DEFAULT_RUN) / "event_times_primary.npz")
    fs = IO.LFP_FS
    sos = signal.butter(4, [100, 200], btype="bandpass", fs=fs, output="sos")
    rng = np.random.default_rng(SEED)
    grid = spec.subgridspec(3, N_EXAMPLES, hspace=0.25, wspace=0.10)
    half = int(TRACE_HALF_S * fs)
    for r, a in enumerate((1, 2, 3)):
        lf = m.lfp[a]
        chans = np.unique(np.linspace(0, lf.shape[0] - 1, min(MAX_CHANNELS, lf.shape[0])).round().astype(int))
        best = int(pm.set_index(["mouse", "group"]).loc[(EXAMPLE_MOUSE, a), "best_channel"])
        X = np.asarray(lf[chans], dtype=float)
        x = X[list(chans).index(best)] - np.median(X, axis=0)
        del X
        xf = signal.sosfiltfilt(sos, x)
        ev = np.asarray(ev_all[f"m{EXAMPLE_MOUSE}_a{a}"])
        ev = ev[(ev > 1) & (ev < len(x) / fs - 1)]
        env = np.abs(signal.hilbert(xf))
        w = int(0.01 * fs)
        strength = np.array([env[max(int(round(t * fs)) - w, 0):int(round(t * fs)) + w + 1].max() for t in ev])
        top = ev[np.argsort(strength)[::-1][:N_EXAMPLES - 1]]
        rest = np.setdiff1d(ev, top)
        pick = list(top) + [float(rng.choice(rest))]
        spk = {u: m.spikes[u] for u in m.area_units(a)}
        for c, t in enumerate(pick):
            cell = grid[r, c].subgridspec(3, 1, height_ratios=[1.6, 1, 1.1], hspace=0.08)
            ax = fig.add_subplot(cell[0])
            axf = fig.add_subplot(cell[1], sharex=ax)
            i = int(round(t * fs))
            tt = (np.arange(i - half, i + half) / fs - t) * 1000
            raw, flt = x[i - half:i + half], xf[i - half:i + half]
            ax.plot(tt, raw, color=FS.REGION_COLORS[a], lw=1.3)
            axf.plot(tt, flt, color="black", lw=1.0)
            for axx in (ax, axf):
                axx.axvline(0, color="#999999", lw=1, ls=":")
                axx.set_yticks([])
                axx.tick_params(labelbottom=False, bottom=False)
                for s in ("left", "bottom"):
                    axx.spines[s].set_visible(False)
            ax.set_xlim(tt[0], tt[-1])
            if r == 0:
                ax.set_title(["strongest event", "second strongest", "random event"][c] if N_EXAMPLES == 3 else f"event {c + 1}", fontsize=FS.FONT - 2)
            axr = fig.add_subplot(cell[2], sharex=ax)
            for k, u in enumerate(spk):
                st = spk[u]
                w = st[(st > t - TRACE_HALF_S) & (st < t + TRACE_HALF_S)]
                axr.vlines((w - t) * 1000, k, k + 0.8, color="black", lw=0.8)
            axr.axvline(0, color="#999999", lw=1, ls=":")
            axr.set_yticks([])
            axr.set_ylim(0, max(len(spk), 1))
            axr.spines["left"].set_visible(False)
            axr.set_xticks([-200, 0, 200])
            if r == 2:
                axr.set_xlabel("time from event (ms)")
            else:
                axr.tick_params(labelbottom=False)
    # (b) event / control spectrum
    zs = np.load(CHECKS_RUN / "event_over_control_spectrum.npz")
    f = zs["freq"]
    ax_s.axvspan(110, 180, color="#dddddd", zorder=0, linewidth=0)
    ax_s.axhline(0, color="#999999", lw=1)
    for a in (1, 2, 3):
        rows = [zs[k] for k in zs.files if k.endswith(f"_a{a}_log10_ratio")]
        for rr in rows:
            ax_s.plot(f, rr, color=FS.REGION_COLORS[a], lw=0.8, alpha=0.3)
        ax_s.plot(f, np.mean(rows, axis=0), color=FS.REGION_COLORS[a], lw=3)
        if len(rows) != 18:
            warnings.append(f"event spectrum: region {a} has {len(rows)} mice")
    ax_s.set_xlim(0, 250)
    ax_s.set_xlabel("frequency (Hz)")
    ax_s.set_ylabel("log10 ratio")
    ax_s.set_title("power at events vs control times (ripple band 110-180 Hz shaded)")
    # (c) peri-event spiking
    zp = np.load(CHECKS_RUN / "peth_spikes_per_s.npz")
    e = zp["edges"]
    centres = (e[:-1] + e[1:]) / 2 * 1000
    ax_p.axhline(1, color="#999999", lw=1)
    for a in (1, 2, 3):
        rr = [zp[f"m{mo}_a{a}_event"] / zp[f"m{mo}_a{a}_control"] for mo in range(1, 19) if f"m{mo}_a{a}_event" in zp.files]
        ax_p.plot(centres, np.nanmean(rr, axis=0), color=FS.REGION_COLORS[a], lw=3)
    ax_p.set_xlim(centres[0], centres[-1])
    ax_p.set_xlabel("time from event (ms)")
    ax_p.set_ylabel("ratio")
    ax_p.set_title("spiking around events vs control times (all units in the region)")


def build(run_dir):
    run_dir = Path(run_dir)
    FS.apply_style()
    pm = pd.read_csv(run_dir / "per_mouse_all.csv")
    pm = pm[(pm["band"] == BAND) & (np.isclose(pm["thr"], THR))]
    sp = pd.read_csv(run_dir / "spectra_by_mouse_area.csv")
    warnings, checks = [], {}
    fig = plt.figure(figsize=(27, 12.5))
    outer = fig.add_gridspec(1, 2, width_ratios=[1, 1.25], wspace=0.18)
    left = outer[0].subgridspec(4, 1, height_ratios=[1.2, 1.2, 0.8, 0.8], hspace=0.75)
    ax_sp = fig.add_subplot(left[0])
    ax_ev = fig.add_subplot(left[1])
    add_right_column(fig, outer[1], fig.add_subplot(left[2]), fig.add_subplot(left[3]), pm, warnings)
    # ---- spectra ----
    ax_sp.axvspan(100, 200, color="#dddddd", zorder=0, linewidth=0)
    for a in (1, 2, 3):
        piv = sp[sp["area"] == a].pivot(index="freq_hz", columns="mouse", values="mean_log10_psd_over_channels")
        piv = piv[piv.index >= 1.0]
        for mo in piv.columns:
            ax_sp.plot(piv.index, piv[mo], color=FS.REGION_COLORS[a], lw=SPECTRUM_LW, alpha=SPECTRUM_ALPHA, zorder=2)
        ax_sp.plot(piv.index, piv.mean(axis=1), color=FS.REGION_COLORS[a], lw=3.5, zorder=3)
        if piv.shape[1] != 18:
            warnings.append(f"spectra: region {a} has {piv.shape[1]} mice, not 18")
    ax_sp.set_xscale("log")
    ax_sp.set_xlim(1, 250)
    ax_sp.set_xticks([1, 10, 100, 250], ["1", "10", "100", "250"])
    ax_sp.set_ylabel("log10 power ((data units)²/Hz)")
    ax_sp.set_xlabel("frequency (Hz)")
    ax_sp.set_title("power spectrum of each mouse (thin) and the mean (bold)")
    # ---- detector panels ----
    # detected events (filled dots) and the noise floor (hollow dots) side by side per region, same axes (events per minute)
    rng = np.random.default_rng(SEED)
    lows, highs = [], []
    OFF, JIT, SQ = 0.24, 0.12, 0.17          # pair offset from the region tick, jitter within a cloud, square offset from its cloud
    for measure, label, off, hollow in (("density_per_min", "detected events", -OFF, False), ("noise_floor_per_min", "noise floor", OFF, True)):
        g = pd.read_csv(run_dir / f"groups_{measure}.csv").set_index("group")
        wide = pm.pivot(index="mouse", columns="group", values=measure)
        for a in (1, 2, 3):
            vals = wide[a].to_numpy()
            mean_dots = float(np.nanmean(vals))
            checks[f"{measure}_region{a}"] = (mean_dots, float(g.loc[a, "estimate"]))
            if not np.isclose(mean_dots, g.loc[a, "estimate"], rtol=1e-9):
                warnings.append(f"{measure} region {a}: mean of dots {mean_dots} != saved estimate {g.loc[a, 'estimate']} (saved table may use a different band/threshold)")
            lows += [np.nanmin(vals), g.loc[a, "lo"]]
            highs += [np.nanmax(vals), g.loc[a, "hi"]]
            x = a + off + rng.uniform(-JIT, JIT, len(vals))
            if hollow:
                ax_ev.scatter(x, vals, s=FS.DOT_SIZE, facecolors="none", edgecolors=FS.REGION_COLORS[a], linewidths=2, zorder=2)
            else:
                ax_ev.scatter(x, vals, s=FS.DOT_SIZE, color=FS.REGION_COLORS[a], alpha=FS.DOT_ALPHA, zorder=2, linewidths=0)
            ax_ev.errorbar([a + off + SQ], [g.loc[a, "estimate"]], yerr=[[g.loc[a, "estimate"] - g.loc[a, "lo"]], [g.loc[a, "hi"] - g.loc[a, "estimate"]]],
                           fmt="s", color="black", markersize=FS.SUMMARY_MARKER_SIZE, elinewidth=FS.SUMMARY_BAR_WIDTH, capsize=0, zorder=3)
    ax_ev.set_xlim(0.4, 3.8)
    ax_ev.set_xticks([1, 2, 3], ["", "", ""])
    lo, hi = min(lows), max(highs)
    pad = (hi - lo) * FS.PAD_FRAC
    ax_ev.set_ylim(min(lo, 0) - pad, hi + pad)
    ax_ev.set_ylabel("events per minute")
    ax_ev.set_title("detected events (filled) and noise floor (hollow)")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.96, bottom=0.06)
    return fig, warnings, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=DEFAULT_RUN)
    a = ap.parse_args()
    rec = json.load(open(Path(a.run) / "receipt.json"))
    full = rec.get("config", {}).get("run_suffix", "") == "" and rec.get("config", {}).get("mice", "") == ""
    fig, warnings, checks = build(a.run)
    if not full:
        warnings.append("source run is not the full primary run (suffix or mouse subset set)")
    out = Path(P.make_run_dir("working", "figure_iteration_q03"))
    prov = ["script: fig_q03_ripples.py (style: con2phys_figstyle.py)", f"made: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
            f"source run: {a.run} (question script {rec.get('question_script')}, code git {rec.get('code_git_hash')})",
            "tables read: spectra_by_mouse_area.csv; per_mouse_all.csv (band 100-200, threshold 3.0); groups_density_per_min.csv; groups_noise_floor_per_min.csv; groups_density_minus_floor.csv",
            "panel 1: one thin line per mouse (mean over the channels analysed of log10 PSD), bold = mean over mice, per region; x log scale 1-250 Hz; grey band = detector band",
            "panels 2-4: dots = mice (best channel; grey line joins a mouse), black square and bar = mean and 95% CI over mice from the saved groups table (percentile bootstrap over mice)",
            f"jitter {FS.JITTER}, seed {SEED}; dot check (mean of dots vs saved estimate): {json.dumps(checks)}", f"warnings: {warnings}"]
    png = FS.save_figure(fig, out / "q03_ripples_by_region", prov)
    FS.write_live_page(png, FS.PRIMARY_LIVE_DIR, warnings)
    print("OUT", out)
    print("WARNINGS", warnings)


if __name__ == "__main__":
    main()
