"""fig_q01_methods_compare.py

Q1: what two statistical approaches say about the differences between regions, on one scale (ratio of geometric-mean firing rates; 1 = no difference).
  (a) paired within mouse: for every mouse, ratio of its geometric-mean rate in region A to region B (one dot per mouse); mean log ratio over the 18 mice,
      95% CI by a mouse-level percentile bootstrap (con2phys_stats.bootstrap_mice), shown back on the ratio scale.
  (b) mixed model on log rate: every unit, log(rate) ~ region, random intercept per mouse plus a mouse-by-region variance component (units nested in
      mouse-region); contrasts between regions with Wald 95% CI, shown as ratios.
The script reports both estimates and their confidence intervals and does not pick one.
Reads saved Q1 tables only (per_mouse.csv, per_unit_rates.csv); fits the model here. Style from con2phys_figstyle.py. Each run writes a new folder.

Run: python fig_q01_methods_compare.py [--run <q01 run folder>]
"""
import argparse
import datetime
import json
import sys
import warnings as pywarnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.lines import Line2D

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_figstyle as FS  # noqa: E402
import con2phys_paths as P  # noqa: E402
import con2phys_stats as S  # noqa: E402

DEFAULT_RUN = "D:/analysis/con2phys/working/q01_firing_rate/20261018_131745"
CONTRASTS = [(1, 2), (3, 2), (1, 3)]      # first region divided by second; Region 2 is the lowest on the group means
SEED = 0
N_BOOT = 10000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=DEFAULT_RUN)
    a = ap.parse_args()
    FS.apply_style()
    run = Path(a.run)
    pm = pd.read_csv(run / "per_mouse.csv")
    ur = pd.read_csv(run / "per_unit_rates.csv")
    warns = []
    # ---- (a) paired within mouse, on the log scale ----
    wide = np.log(pm.pivot(index="mouse", columns="group", values="geo_mean_hz"))
    paired = {}
    for (i, j) in CONTRASTS:
        d = (wide[i] - wide[j]).to_numpy()
        b = S.bootstrap_mice(d, np.nanmean, n_boot=N_BOOT, seed=SEED)
        paired[(i, j)] = dict(per_mouse=np.exp(d), est=np.exp(b["estimate"]), lo=np.exp(b["lo"]), hi=np.exp(b["hi"]), n=b["n_mice"])
    # ---- (b) mixed model on log rate ----
    pos = ur[ur["rate_hz"] > 0].copy()
    if len(pos) != len(ur):
        warns.append(f"{len(ur) - len(pos)} units with rate 0 left out of the mixed model (log undefined)")
    pos["log_rate"] = np.log(pos["rate_hz"])
    pos["mouse_region"] = pos["mouse"].astype(str) + "_" + pos["group"].astype(str)
    with pywarnings.catch_warnings(record=True) as caught:
        pywarnings.simplefilter("always")
        model = smf.mixedlm("log_rate ~ C(group)", pos, groups="mouse", re_formula="1", vc_formula={"mouse_region": "0 + C(mouse_region)"})
        fit = model.fit(reml=True)
    if not fit.converged:
        warns.append("mixed model did not report convergence")
    warns += [f"statsmodels: {str(w.message)[:120]}" for w in caught]
    names = list(fit.fe_params.index)            # Intercept, C(group)[T.2], C(group)[T.3]
    cov = fit.cov_params().loc[names, names].to_numpy()
    beta = fit.fe_params.to_numpy()

    def vec(r):                                  # coefficient vector for the mean log rate of region r
        v = np.zeros(len(names)); v[0] = 1
        if r != 1:
            v[names.index(f"C(group)[T.{r}]")] = 1
        return v
    mixed = {}
    for (i, j) in CONTRASTS:
        c = vec(i) - vec(j)
        est, se = float(c @ beta), float(np.sqrt(c @ cov @ c))
        mixed[(i, j)] = dict(est=np.exp(est), lo=np.exp(est - 1.96 * se), hi=np.exp(est + 1.96 * se))
    # ---- figure ----
    fig, ax = plt.subplots(figsize=(13, 6.5))
    rows = {c: len(CONTRASTS) - k for k, c in enumerate(CONTRASTS)}
    rng = np.random.default_rng(SEED)
    for c in CONTRASTS:
        y = rows[c]
        p, m = paired[c], mixed[c]
        ax.scatter(p["per_mouse"], y + 0.2 + rng.uniform(-0.07, 0.07, len(p["per_mouse"])), s=FS.DOT_SIZE, color="#999999", alpha=0.7, linewidths=0, zorder=2)
        ax.errorbar([p["est"]], [y + 0.2], xerr=[[p["est"] - p["lo"]], [p["hi"] - p["est"]]], fmt="s", color="black", markersize=FS.SUMMARY_MARKER_SIZE,
                    elinewidth=FS.SUMMARY_BAR_WIDTH, capsize=0, zorder=4)
        ax.errorbar([m["est"]], [y - 0.2], xerr=[[m["est"] - m["lo"]], [m["hi"] - m["est"]]], fmt="D", color="black", markersize=FS.SUMMARY_MARKER_SIZE,
                    elinewidth=FS.SUMMARY_BAR_WIDTH, capsize=0, zorder=4)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=2, zorder=1)
    ax.set_xscale("log")
    allv = np.concatenate([paired[c]["per_mouse"] for c in CONTRASTS] + [[paired[c]["lo"] for c in CONTRASTS], [paired[c]["hi"] for c in CONTRASTS],
                                                                          [mixed[c]["lo"] for c in CONTRASTS], [mixed[c]["hi"] for c in CONTRASTS], [1.0]])
    ax.set_xlim(allv.min() / 1.15, allv.max() * 1.15)      # from every dot and CI end; never hard-coded
    ticks = [t for t in (0.5, 0.7, 1, 1.5, 2, 3, 4, 6, 8) if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_yticks([rows[c] for c in CONTRASTS], [f"Region {i} ÷ Region {j}" for i, j in CONTRASTS])
    ax.set_ylim(0.4, len(CONTRASTS) + 0.7)
    ax.set_xlabel("ratio of geometric-mean firing rates (1 = no difference)")
    fig.tight_layout()
    fig.legend(handles=[Line2D([0], [0], marker="o", linestyle="", color="#999999", markersize=12, label="one mouse (paired, within mouse)"),
                        Line2D([0], [0], marker="s", linestyle="", color="black", markersize=FS.SUMMARY_MARKER_SIZE, label="paired: mean over mice, 95% CI by bootstrap over mice"),
                        Line2D([0], [0], marker="D", linestyle="", color="black", markersize=FS.SUMMARY_MARKER_SIZE, label="mixed model on log rate of every neuron, 95% CI")],
               loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=1, frameon=False, fontsize=FS.FONT, labelspacing=0.3)
    fig.subplots_adjust(bottom=0.32)
    out = Path(P.make_run_dir("working", "figure_iteration_q01"))
    rows_tsv = []
    for (i, j) in CONTRASTS:
        p, m = paired[(i, j)], mixed[(i, j)]
        rows_tsv.append(dict(contrast=f"R{i}/R{j}", paired_ratio=p["est"], paired_lo=p["lo"], paired_hi=p["hi"], paired_n_mice=p["n"],
                             mixed_ratio=m["est"], mixed_lo=m["lo"], mixed_hi=m["hi"]))
    pd.DataFrame(rows_tsv).to_csv(out / "q01_methods_compare_values.tsv", sep="\t", index=False)
    prov = ["script: fig_q01_methods_compare.py (style: con2phys_figstyle.py)", f"made: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
            f"source run: {a.run}; tables read: per_mouse.csv (geo_mean_hz), per_unit_rates.csv",
            f"paired: log ratio of geometric-mean rate per mouse, mean over mice, percentile bootstrap {N_BOOT} resamples seed {SEED} (con2phys_stats.bootstrap_mice), exponentiated",
            "mixed model: statsmodels MixedLM, log(rate) ~ C(region), random intercept per mouse + variance component mouse x region, REML, Wald 95% CI, exponentiated; every unit with rate > 0",
            f"mixed model converged: {fit.converged}; fixed effects: {json.dumps(dict(zip(names, map(float, beta))))}",
            f"values: {json.dumps(rows_tsv)}", f"warnings: {warns}"]
    png = FS.save_figure(fig, out / "q01_methods_compare", prov)
    print("OUT", out)
    print(pd.DataFrame(rows_tsv).round(3).to_string(index=False))
    print("WARNINGS", warns)


if __name__ == "__main__":
    main()
