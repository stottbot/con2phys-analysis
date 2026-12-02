"""Q6 summary figure: phase lag against frequency (top) and the time delay its slope implies (bottom), per direction, from the saved PSI run.

A directed link with a fixed delay gives a phase lag that rises steadily with frequency, i.e. a constant, non-zero implied delay.
Top: phase lag of the first region relative to the second, minus its value at 20 Hz (so the three directions share one axis); grey = one mouse, black = mean.
Bottom: implied delay = (slope of the phase lag in degrees per Hz) / 360 * 1000 ms, slope by central difference over +-1 Hz within each mouse (NaN at the ends
and next to missing bins, never zero-padded); black = mean over mice, band = 95% bootstrap CI over mice (10,000 resamples, seed 0). Positive = the first region leads.
Red blocks mark frequencies where the implied delay differs from zero (Wilcoxon signed-rank test across mice, Holm-corrected over all tested frequencies).
Layout after Catanese, Carmichael and van der Meer 2016, Fig. 5B (phase lag above, phase slope below).
Reads coherency_spectra.csv of a q06_lfp_psi.py run (path set in SRC; no recomputation from the LFP). Writes the figure and summary_curves.csv.
Run: python fig_q06_summary.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_figstyle as FS  # noqa: E402
import con2phys_paths as P  # noqa: E402

SRC = "D:/analysis/con2phys/working/q06_lfp_psi/20261201_200320/coherency_spectra.csv"
FMIN, FMAX = 1.0, 40.0
HALF_HZ = 1.0            # the slope at f uses the phase at f - 1 Hz and f + 1 Hz
N_BOOT, SEED = 10000, 0
ALPHA = 0.05             # Holm-corrected level for the significance bar
DIRECTIONS = [(1, 2), (3, 2), (3, 1)]


def main():
    d = pd.read_csv(SRC)
    d = d[(d.freq_hz >= FMIN) & (d.freq_hz <= FMAX) & d.bin_used]
    freqs = np.arange(FMIN, FMAX + 1e-9, 0.5)
    k = int(round(HALF_HZ / 0.5))
    rng = np.random.default_rng(SEED)
    out = P.make_run_dir("working", "fig_q06_summary")
    fig, axs = plt.subplots(2, 3, figsize=(20, 11), sharex=True, sharey="row", layout="constrained")
    rows, tests = [], []
    for c, (a, b) in enumerate(DIRECTIONS):
        pair = f"{min(a, b)}-{max(a, b)}"
        sgn = 1.0 if a < b else -1.0
        g = d[d.pair == pair]
        ph, dl = [], []
        for m, s in g.groupby("mouse"):
            s = s.set_index("freq_hz").reindex(freqs)                                       # missing bins stay NaN
            z = np.exp(1j * s.phase_rad_i_minus_j.to_numpy())
            ok = np.isfinite(z)
            u = np.full(len(freqs), np.nan)
            u[ok] = np.degrees(np.unwrap(np.angle(z[ok])))
            u = sgn * (u - u[np.isclose(freqs, 20.0)][0])                                   # relative to the 20 Hz value; sign set by the direction shown
            sl = np.full(len(freqs), np.nan)
            sl[k:-k] = (u[2 * k:] - u[:-2 * k]) / (2 * HALF_HZ)                             # degrees per Hz; NaN at the ends and where either neighbour is missing
            ph.append(u)
            dl.append(sl / 360.0 * 1000.0)
            axs[0, c].plot(freqs, u, color="0.65", lw=1.2)
        ph, dl = np.array(ph), np.array(dl)
        assert ph.shape[0] == 18
        axs[0, c].plot(freqs, np.nanmean(ph, axis=0), color="black", lw=4)
        mean_d = np.nanmean(dl, axis=0)
        idx = rng.integers(0, 18, size=(N_BOOT, 18))
        boot = np.nanmean(dl[idx], axis=1)
        lo, hi = np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0)
        axs[1, c].fill_between(freqs, lo, hi, color="0.75", lw=0)
        axs[1, c].plot(freqs, mean_d, color="black", lw=4)
        pv = np.full(len(freqs), np.nan)
        for j in range(len(freqs)):
            x = dl[:, j]
            x = x[np.isfinite(x)]
            if len(x) >= 10 and np.any(x != 0):
                pv[j] = stats.wilcoxon(x, alternative="two-sided").pvalue
        tests.append((c, pv, mean_d))
        for r in (0, 1):
            axs[r, c].axhline(0, color="black", lw=1.5, ls="--")
        axs[0, c].set_title(f"{FS.REGION_WORD} {a} \u2192 {b}", fontweight="bold", fontsize=FS.FONT + 4)
        axs[1, c].set_xlabel("frequency (Hz)", fontsize=FS.FONT + 2)
        rows += [{"direction": f"{a}>{b}", "freq_hz": f, "mean_phase_lag_rel20_deg": p_, "mean_implied_delay_ms": m_, "ci_lo_ms": l_, "ci_hi_ms": h_, "n_mice": int(n_), "wilcoxon_p": w_}
                 for f, p_, m_, l_, h_, n_, w_ in zip(freqs, np.nanmean(ph, axis=0), mean_d, lo, hi, np.isfinite(dl).sum(axis=0), pv)]
    # Holm step-down across every tested frequency of all three directions; a bar under each bottom panel marks the frequencies that pass at 0.05
    T = pd.DataFrame(rows)
    okp = T.wilcoxon_p.notna()
    o = T[okp].sort_values("wilcoxon_p")
    mtests = len(o)
    T.loc[o.index, "wilcoxon_p_holm"] = np.maximum.accumulate([min(1.0, (mtests - i) * p_) for i, p_ in enumerate(o.wilcoxon_p)])
    ybar = axs[1, 0].get_ylim()[0]
    for c, pv, mean_d in tests:
        dname = "{}>{}".format(*DIRECTIONS[c])
        t = T[T.direction == dname].set_index("freq_hz").reindex(freqs)
        sig = (t.wilcoxon_p_holm < ALPHA).to_numpy()
        hgt = 0.03 * (axs[1, 0].get_ylim()[1] - ybar)
        h = axs[1, c].broken_barh([(f - 0.25, 0.5) for f in freqs[sig]], (ybar - hgt, hgt), facecolors="crimson")      # one 0.5 Hz block per significant bin, so a lone bin still shows
    axs[1, 0].set_ylim(ybar - hgt, None)
    fig.legend([h], ["implied delay differs from zero (Wilcoxon signed-rank test across mice, Holm-corrected)"], loc="outside lower center", frameon=False,
               prop={"weight": "bold", "size": FS.FONT + 2})
    axs[0, 0].set_ylabel("phase lag (degrees)", fontsize=FS.FONT + 2)
    axs[1, 0].set_ylabel("implied delay (ms)\nabove zero: first region leads", fontsize=FS.FONT + 2)
    for ax in axs.ravel():
        ax.tick_params(labelsize=FS.FONT)
        ax.spines[["top", "right"]].set_visible(False)
    png = FS.save_figure(fig, str(out / "fig_q06_summary"), [f"fig_q06_summary.py; source {SRC}; red blocks: Wilcoxon signed-rank test of the implied delay against zero across mice per frequency, Holm across all tested frequencies of the three directions, alpha {ALPHA}",
                         f"top: phase lag minus its 20 Hz value, grey = one mouse, black = mean over 18 mice; bottom: implied delay from the slope over +-{HALF_HZ} Hz, mean and 95% bootstrap CI over mice ({N_BOOT} resamples, seed {SEED}); {FMIN:g} to {FMAX:g} Hz"])
    png = png if png else str(out / "fig_q06_summary.png")
    T.to_csv(out / "summary_curves.csv", index=False)
    for dname, t in T.groupby("direction"):
        s = t[t.wilcoxon_p_holm < ALPHA]
        print(dname, "tests", int(t.wilcoxon_p.notna().sum()), "pass", len(s), "| positive at Hz:", [f for f in s[s.mean_implied_delay_ms > 0].freq_hz], "| negative at Hz:", [f for f in s[s.mean_implied_delay_ms < 0].freq_hz])
    print("tests in the Holm family:", mtests)
    FS.write_live_page(png, Path("D:/analysis/con2phys/working/figure_iteration/q06_summary_live"), title="CON2PHYS Q6 summary")
    print("OUT", out)


if __name__ == "__main__":
    main()
