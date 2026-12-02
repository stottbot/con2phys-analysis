"""fig_q05_wpli.py

Plots the LFP weighted phase-lag index between the three region pairs (supports Q5) from the full 18-mouse run of q05_lfp_wpli.py (channels with outlier
power dropped and averaged, artifact windows left out, mains notched). One panel per band: broadband 1-100 Hz first, then theta 7-10, beta 15-25,
low gamma 45-65, high gamma 70-90 Hz (the van der Meer lab's band definitions). With --measure icoh the same panels show imaginary coherence.
One dot per mouse, grey line joins a mouse, black square and bar = mean and 95% CI over the 18 mice (saved groups tables). All panels share the y axis.
Pair colours (purple, brown, grey) are imported from fig_q05_undirected.py.
Reads saved outputs only; the only computation is a check that each mean of the dots equals the saved estimate (via fig_q05_undirected.dots_panel).
Run: python fig_q05_wpli.py [--run <q05_lfp_wpli run folder>] [--measure wpli|icoh]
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
from fig_q05_undirected import PAIR_COLORS, dots_panel  # noqa: E402

DEFAULT_RUN = "D:/analysis/con2phys/working/q05_lfp_wpli/20261201_190937"
BANDS = [("broad_1_100", "broadband\n1-100 Hz"), ("theta_7_10", "theta\n7-10 Hz"), ("beta_15_25", "beta\n15-25 Hz"),
         ("lowgamma_45_65", "low gamma\n45-65 Hz"), ("highgamma_70_90", "high gamma\n70-90 Hz")]
MEASURES = {"wpli": "weighted phase-lag index", "icoh": "imaginary coherence"}
PANELS = [(f"wpli_{b}", t) for b, t in BANDS]      # reassigned in main() when --measure icoh
SEED = 0
YLABEL = MEASURES["wpli"]


def build(run_dir):
    run_dir = Path(run_dir)
    FS.apply_style()
    pm = pd.read_csv(run_dir / "per_mouse.csv")
    warnings, checks = [], {}
    fig, axes = plt.subplots(1, len(PANELS), figsize=(24, 8.0))
    rng = np.random.default_rng(SEED)
    lows, highs = [], []
    for ax, (measure, title) in zip(axes, PANELS):
        g = pd.read_csv(run_dir / f"groups_{measure}.csv").set_index("group")
        l_, h_ = dots_panel(ax, pm, g, measure, rng, warnings, checks)
        lows.append(l_); highs.append(h_)
        ax.set_title(title)
    lo, hi = min(lows), max(highs)
    for ax in axes:
        ax.set_ylim(lo - (hi - lo) * FS.PAD_FRAC, hi + (hi - lo) * FS.PAD_FRAC)
    axes[0].set_ylabel(YLABEL)
    for ax in axes[1:]:
        plt.setp(ax.get_yticklabels(), visible=False)
    fig.legend(handles=[Line2D([0], [0], color="black", linewidth=FS.SUMMARY_BAR_WIDTH, label="mean and 95% CI over mice")], loc="lower left",
               bbox_to_anchor=(0.01, 0.0), ncol=1, frameon=False, fontsize=FS.FONT)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.16, wspace=0.12)
    return fig, warnings, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=DEFAULT_RUN)
    ap.add_argument("--measure", default="wpli", choices=list(MEASURES))
    a = ap.parse_args()
    global PANELS, YLABEL
    PANELS = [(f"{a.measure}_{b}", t) for b, t in BANDS]
    YLABEL = MEASURES[a.measure]
    rec = json.load(open(Path(a.run) / "receipt.json"))
    fig, warnings, checks = build(a.run)
    cfg = rec.get("config", {})
    if cfg.get("run_suffix", "") or cfg.get("mice", ""):
        warnings.append("source run is not the full run (suffix or mouse subset set)")
    out = Path(P.make_run_dir("working", "figure_iteration_q05"))
    prov = ["script: fig_q05_wpli.py (style: con2phys_figstyle.py)", f"made: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
            f"source run: {a.run} (script {rec.get('question_script')}, code git {rec.get('code_git_hash')})",
            "tables read: per_mouse.csv; " + "; ".join(f"groups_{m}.csv" for m, _ in PANELS),
            "wPLI = |mean Im(Sxy)| / mean |Im(Sxy)| over kept 2 s windows, per frequency, then the mean over the band's bins (Vinck et al. 2011)",
            "region LFP = mean of channels without outlier 1-100 Hz power (robust z <= 3); windows with broadband power z > 5 in either region left out; mains notched",
            "dots = mice, grey line joins a mouse, black square and bar = mean and 95% CI over mice (percentile bootstrap, from the run)",
            f"pair colours are a proposal, not yet in con2phys_figstyle.py: {PAIR_COLORS}", f"jitter {FS.JITTER}, seed {SEED}; dot check: {json.dumps(checks)}", f"warnings: {warnings}"]
    if a.measure == "icoh":
        prov.insert(4, "imaginary coherence = |Im( mean Sxy / sqrt(mean Sii mean Sjj) )| over the kept windows, per frequency, then the mean over the band's bins (Nolte et al. 2004)")
    png = FS.save_figure(fig, out / f"q05_{a.measure}_by_region_pair_bands", prov)
    # the wPLI figure goes to the primary page; the imaginary-coherence figure goes to the scratchpad page so the primary page is not overwritten
    FS.write_live_page(png, FS.PRIMARY_LIVE_DIR if a.measure == "wpli" else FS.SCRATCHPAD_LIVE_DIR, warnings,
                       **({} if a.measure == "wpli" else {"title": FS.SCRATCHPAD_TITLE}))
    print("OUT", out)
    print("WARNINGS", warnings)


if __name__ == "__main__":
    main()
