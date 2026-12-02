"""Review pages, one PDF per question, built only from files the analysis scripts saved (no recomputation of results).

For each question the latest full run folder under D:/analysis/con2phys/working/<script>/ is used (test runs are skipped, see con2phys_results.is_full_run).
Pages show the raw-level view first (per unit / per channel / per trial / per window), then the per-mouse view, then the sensitivity and second-path views where the
run saved them. Every raw point is drawn and axes fit the data; the pages describe the results and do not pick an answer. A panel whose input file is missing
(an older run that predates the raw-level save) says so on the page. A question whose section raises an error gets a FAILED page and a warning, so nothing is skipped silently.

Output: D:/analysis/con2phys/working/review_question_pages/<timestamp>/review_QNN.pdf  (+ review_all_questions.pdf, receipt.json)
Run: python review_question_pages.py
"""
import dataclasses
import glob
import json
import os
import sys
import traceback

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_paths as P  # noqa: E402
import con2phys_results as R  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402

WORK = "D:/analysis/con2phys/working"
AC = {1: "C0", 2: "C1", 3: "C2"}
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11})


@dataclasses.dataclass(frozen=True)
class PagesConfig(StrictConfig):
    questions: str = "1,2,3,4,5,7,8,9,10,11,12,13,14,15"   # 5 also covers Q6 (same script)
    max_example_units: int = 6
    example_mouse: int = 5
    seed: int = 0


def latest_full(folder):
    runs = sorted(d for d in glob.glob(f"{WORK}/{folder}/2*/") if os.path.exists(os.path.join(d, "receipt.json")))
    runs = [r for r in runs if R.is_full_run(json.load(open(os.path.join(r, "receipt.json"))))]
    return runs[-1].rstrip("/\\") if runs else None


def cfg_of(run):
    """The run's own config from its receipt, so page labels and reference lines follow the run instead of hard-coded defaults."""
    return json.load(open(os.path.join(run, "receipt.json"))).get("config", {})


def rd(run, name, **kw):
    p = os.path.join(run, name)
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p, **kw)
    return df.rename(columns={"trial_row": "raw_trial_row"}) if "trial_row" in df.columns else df


class Doc:
    """Collects pages for one question. Provenance is one sidecar text file beside the PDF (<pdf name>.provenance.txt), never drawn on a page."""

    def __init__(self, pdf_path, run, qname):
        self.pdf = PdfPages(pdf_path)
        self.run, self.qname = run, qname
        self.n = 0

    def add(self, fig, title):
        fig.suptitle(f"{self.qname}: {title}", x=0.01, ha="left", fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        self.pdf.savefig(fig)
        plt.close(fig)
        self.n += 1

    def note_page(self, title, text):
        fig = plt.figure(figsize=(15, 6))
        fig.text(0.02, 0.8, text, va="top", fontsize=12, family="monospace", wrap=True)
        self.add(fig, title)

    def close(self):
        self.pdf.close()


def missing(ax, what):
    ax.axis("off")
    ax.text(0.02, 0.5, f"NOT AVAILABLE: {what}\n(the source run predates this raw-level save, or the file is absent)", fontsize=11, va="center")


def dots(ax, df, col, group="group", title="", ylabel="", order=None, logy=False):
    """Every mouse-group value drawn, a line per mouse, group mean."""
    w = df.pivot_table(index="mouse", columns=group, values=col, aggfunc="mean", dropna=False)
    cols = list(order) if order else list(w.columns)
    w = w[[c for c in cols if c in w.columns]]
    x = np.arange(w.shape[1])
    for _, row in w.iterrows():
        ax.plot(x, row.to_numpy(), "-", color="0.8", lw=0.8, zorder=1)
        ax.plot(x, row.to_numpy(), "o", color="0.35", ms=4, zorder=2)
    ax.plot(x, np.nanmean(w.to_numpy(), axis=0), "s", color="C3", ms=8, zorder=3, label="mean over mice")
    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in w.columns], rotation=0)
    ax.set_title(title, loc="left")
    ax.set_ylabel(ylabel or col)
    if logy:
        ax.set_yscale("log")
    v = w.to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    if len(v) and not logy:
        pad = 0.05 * ((v.max() - v.min()) or abs(v.max()) or 1)
        ax.set_ylim(v.min() - pad, v.max() + pad)
    ax.set_xlim(-0.5, w.shape[1] - 0.5)


def ecdf(ax, v, **kw):
    v = np.sort(v[np.isfinite(v)])
    ax.step(v, np.arange(1, len(v) + 1) / max(len(v), 1), where="post", **kw)


# --------------------------------------------------------------------------------------------------------------------------------- questions
def q01(run, d):
    u = rd(run, "per_unit_rates.csv")
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))
    for a in (1, 2, 3):
        ua = u[u.group == a]
        ecdf(ax[0, 0], ua.rate_hz.to_numpy(), color=AC[a], lw=2, label=f"area {a}: {len(ua)} units")
        for m_, g in ua.groupby("mouse"):
            ecdf(ax[0, 0], g.rate_hz.to_numpy(), color=AC[a], lw=0.4, alpha=0.4)
        ax[0, 1].hist(np.log10(ua.rate_hz.clip(lower=1e-3)), bins=40, histtype="step", color=AC[a], lw=2, label=f"area {a}")
    ax[0, 0].set_xscale("log"); ax[0, 0].set_xlabel("unit firing rate (Hz)"); ax[0, 0].set_ylabel("cumulative fraction"); ax[0, 0].legend()
    ax[0, 0].set_title("ECDF of every unit (thick: pooled; thin: each mouse)", loc="left")
    ax[0, 1].set_xlabel("log10 rate (Hz)"); ax[0, 1].set_ylabel("units"); ax[0, 1].legend(); ax[0, 1].set_title("histogram, all units", loc="left")
    med = u.groupby(["mouse", "group"]).rate_hz.median().reset_index()
    dots(ax[1, 0], med, "rate_hz", title="per-mouse MEDIAN unit rate", ylabel="Hz", logy=True)
    geo = u.assign(l=np.log10(u.rate_hz.clip(lower=1e-3))).groupby(["mouse", "group"]).l.mean().reset_index()
    geo["geo_mean_hz"] = 10 ** geo.l
    dots(ax[1, 1], geo, "geo_mean_hz", title="per-mouse GEOMETRIC mean unit rate", ylabel="Hz", logy=True)
    d.add(fig, "firing rate: unit level to mouse level")


def q02(run, d):
    pm = rd(run, "per_mouse.csv")
    cp, seg = rd(run, "channel_power.csv"), rd(run, "segment_flags.csv")
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    if cp is not None:
        for a in (1, 2, 3):
            s = cp[cp.area == a]
            ax[0, 0].plot(s.mouse + (a - 2) * 0.22 + np.random.default_rng(0).uniform(-0.05, 0.05, len(s)), s.welch_band_power_log10, ".", ms=4, color=AC[a], label=f"area {a}")
        ax[0, 0].set_xlabel("mouse"); ax[0, 0].set_ylabel("log10 band power"); ax[0, 0].legend(); ax[0, 0].set_title("EVERY channel (Welch 1-100 Hz power)", loc="left")
    else:
        missing(ax[0, 0], "channel_power.csv")
    z = None
    zp = os.path.join(run, "channel_psd_0_250Hz.npz")
    if os.path.exists(zp):
        z = np.load(zp)
        for a in (1, 2, 3):
            for m_ in range(1, 19):
                k = f"m{m_}_a{a}_psd"
                if k in z:
                    f = z[f"m{m_}_a{a}_freq"]
                    ax[0, 1].loglog(f[1:], z[k].mean(0)[1:], color=AC[a], lw=0.6, alpha=0.6)
        ax[0, 1].set_xlabel("Hz"); ax[0, 1].set_ylabel("PSD (mean over channels)"); ax[0, 1].axvline(100, color="k", ls=":"); ax[0, 1].axvline(250, color="k", ls="--")
        ax[0, 1].set_title("PSD per mouse and area (dotted: 100 Hz band edge; dashed: Nyquist)", loc="left")
    else:
        missing(ax[0, 1], "channel_psd_0_250Hz.npz")
    if seg is not None:
        fr = seg.groupby(["mouse", "area"]).flagged_artefact.mean().reset_index().rename(columns={"area": "group"})
        dots(ax[0, 2], fr, "flagged_artefact", title="fraction of Welch segments flagged as artefact", ylabel="fraction")
    else:
        missing(ax[0, 2], "segment_flags.csv")
    for k, (col, lab) in enumerate((("m1_welch_log10", "Welch per channel"), ("m2_median_channel_first_log10", "median channel first"), ("m3_hilbert_log10", "band-pass + Hilbert"))):
        dots(ax[1, k], pm, col, title=f"method: {lab}", ylabel="log10 power")
    d.add(fig, "broadband LFP power: channels, spectra, artefacts, and the three methods")
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.5))
    for k, (col, lab) in enumerate((("m1_bipolar_log10", "bipolar (index-adjacent) Welch"), ("m1_artefact_segments_removed_log10", "Welch, artefact segments removed"),
                                    ("bipolar_adjacent_mean_r", "mean r of index-adjacent channel pairs"))):
        if col in pm:
            dots(ax[k], pm, col, title=lab)
        else:
            missing(ax[k], col)
    d.add(fig, "sensitivity: bipolar, artefact removal, and whether the bipolar assumption holds")


def q03(run, d):
    pm = rd(run, "per_mouse_all.csv")
    sp = rd(run, "spectra_by_mouse_area.csv")
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    for a in (1, 2, 3):
        for m_, g in sp[sp.area == a].groupby("mouse"):
            ax[0, 0].plot(g.freq_hz, g.mean_log10_psd_over_channels, color=AC[a], lw=0.6, alpha=0.6)
    c3 = cfg_of(run)
    band0 = c3.get("bands", "100-200").split(",")[0]
    thr0 = float(c3.get("thresholds", "3.0").split(",")[0])
    blo, bhi = (float(v) for v in band0.split("-"))
    ax[0, 0].axvspan(blo, bhi, color="0.9"); ax[0, 0].axvline(250, color="k", ls="--")
    ax[0, 0].set_xlabel("Hz"); ax[0, 0].set_ylabel("mean log10 PSD over channels"); ax[0, 0].set_title(f"spectra to Nyquist (grey: detector band {band0} Hz)", loc="left")
    prim = pm[(pm.band == f"{blo:g}-{bhi:g}") & (pm.thr == thr0)]
    for a in (1, 2, 3):
        s = prim[prim.group == a]
        ax[0, 1].plot(s.noise_floor_per_min, s.density_per_min, "o", color=AC[a], label=f"area {a}")
    lim = [0, float(np.nanmax(prim[["noise_floor_per_min", "density_per_min"]].to_numpy())) * 1.05]
    ax[0, 1].plot(lim, lim, "k:"); ax[0, 1].set_xlabel("phase-randomised noise-floor density (/min)"); ax[0, 1].set_ylabel("real density (/min)")
    ax[0, 1].legend(); ax[0, 1].set_title("every mouse-area: real vs noise floor (dotted: equal)", loc="left")
    dots(ax[0, 2], prim, "density_minus_floor", title="density minus noise floor (/min)")
    for k, col in enumerate(("psd_high_over_low", "psd_240_250_over_200_210")):
        dots(ax[1, k], prim, col, title=col, logy=(col == "psd_high_over_low"))
    if "frac_shared_minus_chance" in prim:
        dots(ax[1, 2], prim, "frac_shared_minus_chance", title="fraction of events shared by all 3 areas, minus shifted-events chance")
    else:
        dots(ax[1, 2], prim, "frac_events_shared_all_areas", title="fraction of events shared by all 3 areas (no chance baseline in this run)")
    d.add(fig, "ripple band: spectra first, then detector density against its noise floor")
    fig, ax = plt.subplots(1, 2, figsize=(16, 6))
    pm["variant"] = pm.band.astype(str) + " Hz, z>" + pm.thr.astype(str)
    for a in (1, 2, 3):
        s = pm[pm.group == a].groupby("variant").density_per_min.mean()
        ax[0].plot(range(len(s)), s.values, "o-", color=AC[a], label=f"area {a}")
    ax[0].set_xticks(range(len(s))); ax[0].set_xticklabels(s.index, rotation=25, ha="right"); ax[0].set_ylabel("mean density over mice (/min)"); ax[0].legend()
    ax[0].set_title("sensitivity: does the order of areas depend on band and threshold?", loc="left")
    wcols = [c for c in pm.columns if c.startswith("frac_shared_win")]
    if wcols:
        cols = sorted(wcols)
        for a in (1, 2, 3):
            ax[1].plot(range(len(cols)), [prim[prim.group == a][c].mean() for c in cols], "o-", color=AC[a], label=f"area {a}")
        ax[1].set_xticks(range(len(cols))); ax[1].set_xticklabels(cols, rotation=25, ha="right"); ax[1].legend(); ax[1].set_ylabel("mean fraction shared")
        ax[1].set_title("shared-event fraction: coincidence windows and shifted chance", loc="left")
    else:
        missing(ax[1], "coincidence-window columns")
    d.add(fig, "ripple band: sensitivity")


def q04(run, d):
    pm = rd(run, "per_mouse.csv")
    pr = rd(run, "pair_correlations.csv")
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    if pr is not None:
        for a in (1, 2, 3):
            s = pr[pr.area == a]
            ax[0, 0].hist(s.r_primary_bin.dropna(), bins=np.linspace(-0.2, 0.6, 81), histtype="step", color=AC[a], lw=2, label=f"area {a}: {len(s)} pairs")
            gm = np.sqrt(s.rate_i_hz * s.rate_j_hz)
            ax[0, 1].plot(gm, s.r_primary_bin, ".", ms=2, color=AC[a], alpha=0.3)
        ax[0, 0].legend(); ax[0, 0].set_xlabel("pairwise r (primary bin)"); ax[0, 0].set_ylabel("pairs"); ax[0, 0].set_title("every within-area pair (x clipped to -0.2..0.6 for display only)", loc="left")
        ax[0, 1].set_xscale("log"); ax[0, 1].set_xlabel("geometric mean rate of the pair (Hz)"); ax[0, 1].set_ylabel("r"); ax[0, 1].set_title("r vs pair rate, every pair", loc="left")
    else:
        missing(ax[0, 0], "pair_correlations.csv"); missing(ax[0, 1], "pair_correlations.csv")
    dots(ax[0, 2], pm, "mean_r", title="mean signed r (primary)"); dots(ax[1, 0], pm, "mean_abs_r", title="mean |r| (primary)")
    variants = [c for c in pm.columns if c.startswith("mean_r_") and pm[c].notna().sum() > 5]
    for a in (1, 2, 3):
        ax[1, 1].plot(range(len(variants) + 1), [pm[pm.group == a].mean_r.mean()] + [pm[pm.group == a][c].mean() for c in variants], "o-", color=AC[a], label=f"area {a}")
    ax[1, 1].set_xticks(range(len(variants) + 1)); ax[1, 1].set_xticklabels(["mean_r"] + [v[7:] for v in variants], rotation=45, ha="right"); ax[1, 1].legend()
    ax[1, 1].set_ylabel("mean over mice"); ax[1, 1].set_title("signed r: raw and every correction", loc="left")
    absv = [c for c in pm.columns if c.startswith("mean_abs_r_") and pm[c].notna().sum() > 5]
    for a in (1, 2, 3):
        ax[1, 2].plot(range(len(absv) + 1), [pm[pm.group == a].mean_abs_r.mean()] + [pm[pm.group == a][c].mean() for c in absv], "o-", color=AC[a])
    ax[1, 2].set_xticks(range(len(absv) + 1)); ax[1, 2].set_xticklabels(["mean_abs_r"] + [v[11:] for v in absv], rotation=45, ha="right")
    ax[1, 2].set_title("|r|: raw and every correction", loc="left")
    d.add(fig, "pairwise spike-train interactions")


def q05(run, d):
    U, Dd = rd(run, "per_mouse_undirected.csv"), rd(run, "per_mouse_directed.csv")
    sp = rd(run, "lfp_pair_spectra.csv")
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    for k, (col, lab) in enumerate((("coherence", "coherence"), ("imag_coherence", "imaginary coherence"), ("wpli", "wPLI"))):
        for pair, c in zip(("1-2", "1-3", "2-3"), ("C0", "C1", "C2")):
            s = sp[sp.pair == pair]
            for m_, g in s.groupby("mouse"):
                ax[0, k].plot(g.freq_hz, g[col], color=c, lw=0.4, alpha=0.35)
            ax[0, k].plot(s.groupby("freq_hz")[col].mean(), color=c, lw=2.2, label=f"pair {pair}")
        ax[0, k].set_xlabel("Hz"); ax[0, k].set_title(f"{lab} spectrum (thin: mice; thick: mean)", loc="left")
    ax[0, 0].legend()
    for k, col in enumerate(("coh_broad_1_100", "icoh_broad_1_100", "wpli_broad_1_100")):
        dots(ax[1, k], U, col, title=col + "  (Q5)")
    d.add(fig, "Q5 undirected connectivity: LFP spectra and broadband values")
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    bands = [c for c in U.columns if c.startswith("coh_") and "broad" not in c]
    for k, (col, lab) in enumerate((("spike_mean_r", "spike cross-area mean r"), ("spike_mean_abs_r", "spike cross-area mean |r|"))):
        dots(ax[0, k], U, col, title=lab + "  (Q5)")
    ax[0, 2].axis("off")
    for k, col in enumerate(("icoh_theta_4_10", "icoh_beta_13_30", "icoh_gamma_30_80")):
        dots(ax[1, k], U, col, title=col)
    d.add(fig, "Q5 undirected connectivity: spikes and bands")
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    order = ["1>2", "3>2", "3>1", "2>1", "2>3", "1>3"]
    for k, col in enumerate(("gc_order20", "gc_order20_reversed_data", "spike_lead_asymmetry")):
        dots(ax[0, k], Dd, col, order=order, title=col + "  (Q6; first three = the offered directions)")
    for k, col in enumerate(("psi_theta_4_10", "psi_beta_13_30", "psi_gamma_30_80")):
        dots(ax[1, k], Dd, col, order=order, title=col + "  (positive = first area leads)")
    d.add(fig, "Q6 directed connectivity: Granger, its time-reversed control, spike lead, phase slope")
    tr = rd(run, "time_reversal_ok_fraction_by_variant_and_pair.csv")
    fig, ax = plt.subplots(1, 2, figsize=(16, 6))
    if tr is not None:
        pv = tr.pivot(index="variant", columns="pair", values="flag_time_reversal_ok")
        im = ax[0].imshow(pv.to_numpy(), vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
        ax[0].set_xticks(range(pv.shape[1])); ax[0].set_xticklabels(pv.columns); ax[0].set_yticks(range(pv.shape[0])); ax[0].set_yticklabels(pv.index)
        for i in range(pv.shape[0]):
            for j in range(pv.shape[1]):
                ax[0].text(j, i, f"{pv.iloc[i, j]:.2f}", ha="center", va="center")
        fig.colorbar(im, ax=ax[0]); ax[0].set_title("fraction of mice where the time-reversal control passes (sign-only)", loc="left")
    else:
        missing(ax[0], "time_reversal_ok_fraction_by_variant_and_pair.csv")
    fl = rd(run, "time_reversal_flags.csv")
    if fl is not None:
        for pair, c in zip(("1-2", "1-3", "2-3"), ("C0", "C1", "C2")):
            vcol = (fl["variant"] if "variant" in fl.columns else fl["order"]).astype(str)
            s = fl[(fl.pair == pair) & vcol.isin(["gc_order20", "20"])]
            ax[1].plot(s.net_gc_i_to_j, s.net_gc_reversed, "o", color=c, label=f"pair {pair}")
        ax[1].axhline(0, color="k", lw=0.5); ax[1].axvline(0, color="k", lw=0.5); ax[1].legend()
        ax[1].set_xlabel("net GC (i->j minus j->i), data"); ax[1].set_ylabel("net GC, time-reversed data"); ax[1].set_title("control: points should fall in the upper-left / lower-right quadrants", loc="left")
    d.add(fig, "Q6 time-reversal control")


def q07(run, d):
    u = rd(run, "unit_table.csv")
    c7 = cfg_of(run)
    cut = float(c7.get("cutoff_ms", 0.4))
    sens7 = [float(x) for x in str(c7.get("sens_cutoffs_ms", "0.35,0.45")).split(",")]
    t2p_max = float(np.nanmax(u.t2p_ms.to_numpy(float)))
    edges7 = np.arange(0, max(1.6, np.ceil(t2p_max / 0.025) * 0.025 + 0.025), 0.025)
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    for a in (1, 2, 3):
        s = u[u.area == a]
        ax[0, a - 1].hist(s.t2p_ms.dropna(), bins=edges7, color=AC[a])
        ax[0, a - 1].axvline(cut, color="k", ls="--")
        for sc in sens7:
            ax[0, a - 1].axvline(sc, color="k", ls=":")
        ax[0, a - 1].set_xlabel("trough-to-peak (ms), upsampled"); ax[0, a - 1].set_ylabel("units"); ax[0, a - 1].set_title(f"area {a}: {len(s)} units", loc="left")
        ax[1, 0].plot(s.t2p_ms, s.halfwidth_ms, ".", color=AC[a], ms=4, alpha=0.6)
        ax[1, 1].plot(s.t2p_ms, s.rate_hz, ".", color=AC[a], ms=4, alpha=0.6)
    ax[1, 0].set_xlabel("trough-to-peak (ms)"); ax[1, 0].set_ylabel("half-width (ms)"); ax[1, 0].set_title("every unit", loc="left")
    ax[1, 1].set_yscale("log"); ax[1, 1].set_xlabel("trough-to-peak (ms)"); ax[1, 1].set_ylabel("rate (Hz)"); ax[1, 1].set_title("every unit", loc="left")
    fr = u.groupby(["mouse", "area"]).is_narrow_cutoff.mean().reset_index().rename(columns={"area": "group"})
    dots(ax[1, 2], fr, "is_narrow_cutoff", title=f"fraction of units narrow ({cut:g} ms cut-off)", ylabel="fraction")
    d.add(fig, "putative fast-spiking units: waveform width histograms with the cut-offs")
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.5))
    for k, col in enumerate(("is_narrow_gmm", "is_narrow_cutoff_and_rate", "is_narrow_cutoff_no_upsample")):
        if col in u:
            f2 = u.groupby(["mouse", "area"])[col].mean().reset_index().rename(columns={"area": "group"})
            dots(ax[k], f2, col, title=f"fraction narrow: {col}", ylabel="fraction")
    d.add(fig, "putative fast-spiking units: classifier variants")


def q08(run, d):
    u = rd(run, "unit_phase_locking.csv")
    prim = u[(u.reference == "strongest_channel") & (u.variant == u[u.reference == "strongest_channel"].variant.iloc[0])]
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    rng = np.random.default_rng(0)
    for a in (1, 2, 3):
        s = prim[(prim.area == a) & prim.ppc.notna()]
        ax[0, 0].plot(a + rng.uniform(-0.25, 0.25, len(s)), s.ppc, ".", ms=4, color=AC[a], alpha=0.6)
        ax[0, 1].plot(s.n, s.ppc, ".", ms=4, color=AC[a], alpha=0.6, label=f"area {a}")
    ax[0, 0].axhline(0, color="k", lw=0.5); ax[0, 0].set_xticks([1, 2, 3]); ax[0, 0].set_ylabel("PPC"); ax[0, 0].set_title(f"EVERY unit, {prim.variant.iloc[0]}, strongest-channel reference", loc="left")
    ax[0, 1].set_xscale("log"); ax[0, 1].axhline(0, color="k", lw=0.5); ax[0, 1].set_xlabel("spikes in the epochs"); ax[0, 1].set_ylabel("PPC"); ax[0, 1].legend()
    ax[0, 1].set_title("PPC is unbiased by spike count: no trend expected", loc="left")
    pm = u[np.isfinite(u.ppc)].groupby(["mouse", "area", "reference", "variant"]).ppc.mean().reset_index().rename(columns={"area": "group"})
    for k, (ref, var) in enumerate((("strongest_channel", prim.variant.iloc[0]), ("strongest_channel", "all_data"), ("area_median", prim.variant.iloc[0]))):
        s = pm[(pm.reference == ref) & (pm.variant == var)]
        if len(s):
            dots(ax[[0, 1, 1][k], [2, 0, 1][k]], s, "ppc", title=f"mouse-mean PPC: {ref}, {var}")
    ef = prim.groupby(["mouse", "area"]).epoch_fraction_of_recording.first().reset_index().rename(columns={"area": "group"})
    dots(ax[1, 2], ef, "epoch_fraction_of_recording", title="fraction of recording inside high-power epochs")
    d.add(fig, "spike-LFP phase locking 4-10 Hz: every unit, then mouse level and variants")
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.5), subplot_kw={"projection": "polar"})
    for a in (1, 2, 3):
        s = prim[(prim.area == a) & prim.ppc.notna() & (prim.p < 0.05)]
        ax[a - 1].hist(s.mean_phase, bins=24, color=AC[a])
        ax[a - 1].set_title(f"area {a}: preferred phase of {len(s)} significant units", loc="left")
    d.add(fig, "preferred phase of significantly locked units")


def q09(run, d):
    pm = rd(run, "per_mouse.csv")
    ce = rd(run, "channel_exponents.csv")
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    for k, col in enumerate(("log10_count_ratio_cutoff", "log10_count_ratio_cutoff_pseudo", "log10_spike_ratio_cutoff")):
        if col in pm:
            dots(ax[0, k], pm, col, title=col + " (higher = more excitation)")
    dots(ax[1, 0], pm, "lfp_exponent", title="LFP exponent (LOWER = more excitation)")
    if ce is not None:
        rng = np.random.default_rng(0)
        for a in (1, 2, 3):
            s = ce[ce.area == a]
            ax[1, 1].plot(s.mouse + (a - 2) * 0.22 + rng.uniform(-0.05, 0.05, len(s)), s.lfp_exponent_main_fit, ".", ms=4, color=AC[a], label=f"area {a}")
        ax[1, 1].set_xlabel("mouse"); ax[1, 1].set_ylabel("exponent"); ax[1, 1].legend(); ax[1, 1].set_title("EVERY channel's exponent", loc="left")
    else:
        missing(ax[1, 1], "channel_exponents.csv")
    fits = [c for c in pm.columns if c.startswith("lfp_exponent_fit_")]
    for a in (1, 2, 3):
        ax[1, 2].plot(range(len(fits) + 1), [pm[pm.group == a].lfp_exponent.mean()] + [pm[pm.group == a][c].mean() for c in fits], "o-", color=AC[a], label=f"area {a}")
    ax[1, 2].set_xticks(range(len(fits) + 1)); ax[1, 2].set_xticklabels([f"{cfg_of(run).get('fit_lo_hz', 30.0):g}-{cfg_of(run).get('fit_hi_hz', 70.0):g} (main)"] + [c[len("lfp_exponent_fit_"):] for c in fits]); ax[1, 2].legend()
    ax[1, 2].set_title("exponent vs fit range (mean over mice)", loc="left")
    d.add(fig, "E/I proxies: unit-count ratios and LFP exponent")


def q10(run, d):
    pm = rd(run, "per_mouse_all.csv")
    fits, acg = rd(run, "unit_acg_fits.csv"), None
    zp = os.path.join(run, "unit_acgs.npz")
    if os.path.exists(zp):
        acg = np.load(zp)
    prim = pm[pm.baseline == pm.baseline.iloc[0]]
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    dots(ax[0, 0], prim, "tau_ms_median_valid", title=f"method A: median valid tau (ms), {prim.baseline.iloc[0]} baseline")
    dots(ax[0, 1], prim, "tau_ms_B", title="method B: across-trial tau (ms), valid fits only")
    dots(ax[0, 2], prim, "frac_units_excluded", title="fraction of units excluded by the validity rule")
    if fits is not None:
        f0 = fits[fits.baseline == fits.baseline.iloc[0]]
        rng = np.random.default_rng(0)
        for a in (1, 2, 3):
            s = f0[(f0.area == a) & f0.valid]
            ax[1, 0].plot(a + rng.uniform(-0.25, 0.25, len(s)), s.tau_ms, ".", ms=4, color=AC[a], alpha=0.6)
        ax[1, 0].set_yscale("log"); ax[1, 0].set_xticks([1, 2, 3]); ax[1, 0].set_ylabel("tau (ms)"); ax[1, 0].set_title("EVERY valid unit fit", loc="left")
        cnt = f0.groupby(["area", "reason"]).size().unstack(fill_value=0)
        cnt = cnt.div(cnt.sum(axis=1), axis=0)
        bottom = np.zeros(len(cnt))
        for r_ in cnt.columns:
            ax[1, 1].bar(cnt.index, cnt[r_], bottom=bottom, label=r_); bottom += cnt[r_].to_numpy()
        ax[1, 1].set_ylim(0, 1.45); ax[1, 1].set_yticks(np.arange(0, 1.01, 0.2))
        ax[1, 1].set_xticks([1, 2, 3]); ax[1, 1].legend(loc="upper center", ncol=2); ax[1, 1].set_ylabel("fraction of units"); ax[1, 1].set_title("fit outcome per area", loc="left")
        ax[1, 2].plot(f0.r2, f0.tau_ms.clip(lower=1), ".", ms=2, alpha=0.4); ax[1, 2].set_yscale("log"); ax[1, 2].set_xlabel("R^2"); ax[1, 2].set_ylabel("tau (ms)")
        ax[1, 2].set_title(f"every fit: R^2 vs tau (validity needs R^2 >= {cfg_of(run).get('r2_min', 0.5):g})", loc="left")
    else:
        for c in range(3):
            missing(ax[1, c], "unit_acg_fits.csv")
    d.add(fig, "intrinsic timescale: mouse level and every unit's fit")
    if acg is not None and fits is not None:
        fig, ax = plt.subplots(3, 3, figsize=(16, 12))
        b0 = fits.baseline.iloc[0]
        rng = np.random.default_rng(0)
        for a in (1, 2, 3):
            ex = fits[(fits.baseline == b0) & (fits.area == a) & (fits.mouse == fits.mouse.value_counts().index[0])].head(3)
            for r_, (_, row) in enumerate(ex.iterrows()):
                key = f"m{int(row.mouse)}_a{a}_{b0}_u{int(row.unit)}"
                if key in acg:
                    arr = acg[key]
                    axx = ax[r_, a - 1]
                    axx.plot(arr[:, 0] * 1000, arr[:, 1], ".", color=AC[a])
                    if np.isfinite(row.tau_ms):
                        xs = arr[:, 0]
                        axx.plot(xs * 1000, row.amplitude * np.exp(-xs / (row.tau_ms / 1000)) + np.nanmean(arr[-5:, 1]), "k-", lw=1)
                    axx.set_title(f"m{int(row.mouse)} area {a} unit {int(row.unit)}: {row.reason}, tau {row.tau_ms:.1f} ms, R2 {row.r2:.2f}", fontsize=9, loc="left")
                    axx.set_xlabel("lag (ms)")
        d.add(fig, "example autocorrelograms with fits (line: fit curve with the tail level as offset; drawn for orientation only)")


def q11(run, d):
    pm = rd(run, "per_mouse_all.csv")
    tp = rd(run, "trial_predictions.csv")
    segs = ["pre", "stim_outcome", "post", "best_nested"]
    fig, ax = plt.subplots(2, 4, figsize=(17, 9))
    for r_, kind in enumerate(("blocked", "random")):
        for k, s in enumerate(segs):
            sub = pm[(pm.variant == "matched") & (pm.cv == kind) & (pm.segment == s)]
            if len(sub):
                dots(ax[r_, k], sub, "bal_acc", title=f"{kind} folds, {s}", ylabel="balanced accuracy")
                ax[r_, k].axhline(0.5, color="k", ls=":")
    d.add(fig, "information about variable A: balanced accuracy by segment, blocked vs random folds (matched units)")
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    for k, col in enumerate(("auc", "mi_bits", "bal_acc")):
        sub = pm[(pm.variant == "unmatched") & (pm.cv == "blocked") & (pm.segment == "best_nested")]
        if len(sub) and col in sub:
            dots(ax[0, k], sub, col, title=f"UNMATCHED units, blocked, best segment: {col}")
    if tp is not None:
        m_ = int(tp.mouse.value_counts().index[0]) if not (tp.mouse == 5).any() else 5
        tr = pd.read_csv(P.mouse_data_dir(m_, "py") / "trial_data.csv")
        for k, a in enumerate((1, 2, 3)):
            s = tp[(tp.mouse == m_) & (tp.area == a) & (tp.cv == "blocked") & (tp.segment == "stim_outcome")].sort_values("raw_trial_row")
            y = tr.loc[s.raw_trial_row.to_numpy(), "variable_A"].to_numpy()
            for lab, c in ((1, "C3"), (0, "C0")):
                ax[1, k].plot(s.raw_trial_row.to_numpy()[y == lab], s.p_A1_out_of_fold.to_numpy()[y == lab], ".", ms=3, color=c, label=f"A={lab}")
            ax[1, k].set_xlabel("trial (raw row)"); ax[1, k].set_ylabel("out-of-fold P(A=1)"); ax[1, k].legend()
            ax[1, k].set_title(f"mouse {m_}, area {a}, stim->outcome, blocked: EVERY trial", loc="left")
    else:
        for c in range(3):
            missing(ax[1, c], "trial_predictions.csv")
    d.add(fig, "information about variable A: metrics and per-trial out-of-fold predictions")


def q12(run, d):
    pm = rd(run, "per_mouse_all.csv")
    tp = rd(run, "trial_predictions.csv")
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    for r_, kind in enumerate(("blocked", "random")):
        for k, (var, col) in enumerate((("pooled_whole", "bal_acc"), ("pooled_whole", "bal_acc_minus_chance"), ("pooled_window", "bal_acc_minus_chance"))):
            sub = pm[(pm.variant == var) & (pm.cv == kind)]
            if len(sub) and col in sub:
                dots(ax[r_, k], sub, col, order=["pre", "stim_outcome", "post"], title=f"{kind}: {var}, {col}")
    d.add(fig, "variable C decoding by trial segment: whole-segment vs fixed window, blocked vs random")
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.5))
    if tp is not None:
        for k, s in enumerate(("pre", "stim_outcome", "post")):
            sub = tp[(tp.cv == "blocked") & (tp.segment == s)]
            classes = sorted(set(sub.true_class) | set(sub.predicted_class))
            cm = np.zeros((len(classes), len(classes)))
            for m_, g in sub.groupby("mouse"):
                c_ = pd.crosstab(g.true_class, g.predicted_class).reindex(index=classes, columns=classes, fill_value=0).to_numpy(float)
                cm += c_ / np.maximum(c_.sum(axis=1, keepdims=True), 1)
            cm /= sub.mouse.nunique()
            im = ax[k].imshow(cm, vmin=0, vmax=1, cmap="Blues")
            for i in range(len(classes)):
                for j in range(len(classes)):
                    ax[k].text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center")
            ax[k].set_xticks(range(len(classes))); ax[k].set_xticklabels(classes); ax[k].set_yticks(range(len(classes))); ax[k].set_yticklabels(classes)
            ax[k].set_xlabel("predicted"); ax[k].set_ylabel("true"); ax[k].set_title(f"{s}: row-normalised, mean over mice", loc="left")
    else:
        for c in range(3):
            missing(ax[c], "trial_predictions.csv")
    d.add(fig, "variable C: confusion matrices (blocked folds)")


def q13(run, d):
    pm = rd(run, "per_mouse_all.csv")
    ev = rd(run, "eigenvalue_spectra.csv")
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    for a in (1, 2, 3):
        s = ev[(ev.variant == "matched") & (ev.area == a)]
        allv = []
        for _, row in s.iterrows():
            v = np.array([float(x) for x in row.normalised_eigenvalues.split(";")])[:30]
            ax[0, 0].loglog(np.arange(1, len(v) + 1), v, color=AC[a], lw=0.5, alpha=0.5)
            allv.append(np.pad(v, (0, 30 - len(v)), constant_values=np.nan))
        if allv:
            ax[0, 0].loglog(np.arange(1, 31), np.nanmean(np.array(allv), axis=0), color=AC[a], lw=2.5, label=f"area {a}")
    ax[0, 0].legend(); ax[0, 0].set_xlabel("component"); ax[0, 0].set_ylabel("normalised eigenvalue"); ax[0, 0].set_title("scree, matched units (thin: mice)", loc="left")
    mm = pm[pm.variant == "matched"]
    for a in (1, 2, 3):
        s = pm[(pm.variant == "unmatched") & (pm.group == a)]
        ax[0, 1].plot(s.n_units_used, s.pr_raw, "o", color=AC[a], label=f"area {a}")
    ax[0, 1].set_xlabel("units in the area (unmatched)"); ax[0, 1].set_ylabel("participation ratio"); ax[0, 1].legend()
    ax[0, 1].set_title("PR depends on unit count: every mouse-area", loc="left")
    for k, col in enumerate(("pr_raw", "pr_zscored", "pcs_to_frac", "fa_dim")):
        if col in mm and len(mm):
            dots(ax[[0, 1, 1, 1][k], [2, 0, 1, 2][k]], mm, col, title=f"matched: {col}")
    d.add(fig, "dimensionality: scree plots, dependence on unit count, and measures")


def q14(run, d):
    pm = rd(run, "per_mouse_all.csv")
    zp = os.path.join(run, "corr_matrices.npz")
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    mm = pm[pm.variant == "matched"]
    for k, col in enumerate(("q_raw", "q_null", "q_corrected", "n_communities")):
        if len(mm) and col in mm:
            dots(ax[[0, 0, 0, 1][k], [0, 1, 2, 0][k]], mm, col, title=f"matched: {col}")
    for a in (1, 2, 3):
        s = pm[(pm.variant == "unmatched") & (pm.group == a)]
        ax[1, 1].plot(s.n_units_used, s.q_corrected, "o", color=AC[a], label=f"area {a}")
        ax[1, 2].plot(s.n_units_used, s.q_raw, "o", color=AC[a])
    ax[1, 1].set_xlabel("units (unmatched)"); ax[1, 1].set_ylabel("Q minus null"); ax[1, 1].legend(); ax[1, 1].set_title("modularity depends on network size: every mouse-area", loc="left")
    ax[1, 2].set_xlabel("units (unmatched)"); ax[1, 2].set_ylabel("raw Q")
    d.add(fig, "modularity: measures and dependence on unit count")
    if os.path.exists(zp):
        z = np.load(zp)
        mouse = None
        for cand in (5, 9, 1, 2, 3):
            if f"m{cand}_a1_unmatched_C" in z:
                mouse = cand; break
        if mouse is not None:
            fig, ax = plt.subplots(1, 3, figsize=(16, 5.5))
            for a in (1, 2, 3):
                C, lab = z[f"m{mouse}_a{a}_unmatched_C"], z[f"m{mouse}_a{a}_unmatched_labels"]
                o = np.argsort(lab, kind="stable")
                Cs = C[np.ix_(o, o)].copy()
                np.fill_diagonal(Cs, np.nan)
                im = ax[a - 1].imshow(Cs, cmap="RdBu_r", vmin=-0.3, vmax=0.3)
                ax[a - 1].set_title(f"mouse {mouse} area {a}: {len(lab)} units, {len(set(lab))} communities (sorted)", loc="left")
                fig.colorbar(im, ax=ax[a - 1], fraction=0.046)
            d.add(fig, f"spike-count correlation matrices sorted by Louvain community ({cfg_of(run).get('bin_s', 0.1) * 1000:g} ms bins)")


def q15(run, d):
    pm = rd(run, "per_mouse.csv")
    wn = rd(run, "complexity_windows.csv")
    fig, ax = plt.subplots(2, 4, figsize=(18, 9))
    for k, col in enumerate(("lz_norm", "perm_ent", "spec_ent", "lz_spike")):
        dots(ax[0, k], pm, col, title=f"per-mouse mean: {col}")
        for a in (1, 2, 3):
            v = wn[(wn.area == a)][col].dropna().to_numpy()
            ax[1, k].hist(v, bins=60, histtype="step", color=AC[a], lw=2, label=f"area {a}: {len(v)} windows")
        ax[1, k].set_ylim(top=ax[1, k].get_ylim()[1] * 1.5)
        ax[1, k].set_xlabel(col); ax[1, k].set_ylabel("windows"); ax[1, k].legend(loc="upper center"); ax[1, k].set_title("every window (all mice)", loc="left")
    d.add(fig, "complexity: per-mouse values and the window-level distributions")
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    pairs = (("lz_norm", "perm_ent"), ("lz_norm", "spec_ent"), ("perm_ent", "spec_ent"))
    for k, (x, y) in enumerate(pairs):
        for a in (1, 2, 3):
            s = pm[pm.group == a]
            ax[0, k].plot(s[x], s[y], "o", color=AC[a], label=f"area {a}")
        ax[0, k].set_xlabel(x); ax[0, k].set_ylabel(y); ax[0, k].set_title("do the measures agree? every mouse-area", loc="left")
    ax[0, 0].legend()
    for k, base in enumerate(("lz_norm", "perm_ent", "spec_ent")):
        if base + "_whole" in pm:
            for a in (1, 2, 3):
                s = pm[pm.group == a]
                ax[1, k].plot(s[base], s[base + "_whole"], "o", color=AC[a])
            lim = [np.nanmin(pm[[base, base + "_whole"]].to_numpy()), np.nanmax(pm[[base, base + "_whole"]].to_numpy())]
            ax[1, k].plot(lim, lim, "k:"); ax[1, k].set_xlabel(f"{base} (windows)"); ax[1, k].set_ylabel(f"{base}_whole"); ax[1, k].set_title("windowed vs whole segment", loc="left")
        else:
            missing(ax[1, k], base + "_whole")
    d.add(fig, "complexity: how much the answer depends on the measure and on windowing")


QUESTIONS = {"1": ("q01_firing_rate", q01), "2": ("q02_lfp_power", q02), "3": ("q03_ripples", q03), "4": ("q04_pairwise_interactions", q04),
             "5": ("q05_q06_connectivity", q05), "7": ("q07_fast_spiking_density", q07), "8": ("q08_phase_locking", q08), "9": ("q09_ei_ratio", q09),
             "10": ("q10_intrinsic_timescale", q10), "11": ("q11_info_variable_a", q11), "12": ("q12_segment_variable_c", q12),
             "13": ("q13_dimensionality", q13), "14": ("q14_modularity", q14), "15": ("q15_complexity", q15)}


def main(cfg_dict=None):
    cfg = PagesConfig.from_dict(cfg_dict)
    run = R.Run("working", "review_question_pages", "review_question_pages.py", cfg.to_dict(), notes="Level 2-5 review pages; plots only, no analysis.")
    status = {}
    for q in cfg.questions.split(","):
        folder, fn = QUESTIONS[q]
        src = latest_full(folder)
        name = f"Q{int(q):02d}" + ("/Q6" if q == "5" else "")
        if src is None:
            run.warn(f"{name}: no FULL run folder for {folder}; no review pages made")
            status[name] = "NO FULL RUN"
            continue
        d = Doc(str(run.dir / f"review_Q{int(q):02d}.pdf"), os.path.basename(src) + f" ({folder})", name)
        try:
            fn(src, d)
            status[name] = f"{d.n} pages from {folder}/{os.path.basename(src)}"
        except Exception as e:                      # never silent: a FAILED page and a warning
            tb = traceback.format_exc()
            run.warn(f"{name}: page building FAILED: {e}")
            d.note_page("FAILED", f"{name} review pages FAILED\n\n{tb[-1400:]}")
            status[name] = f"FAILED: {e}"
        d.close()
        R.write_provenance(run.dir / f"review_Q{int(q):02d}.pdf", run.footer(), f"source run: {os.path.basename(src)} ({folder})", f"status: {status[name]}")
        print(name, status[name], flush=True)
    try:
        from pypdf import PdfWriter
        w = PdfWriter()
        n_merged = 0
        for f in sorted(glob.glob(str(run.dir / "review_Q*.pdf"))):
            w.append(f); n_merged += 1
        w.write(str(run.dir / "review_all_questions.pdf")); w.close()
        R.write_provenance(run.dir / "review_all_questions.pdf", run.footer(), f"merged from {n_merged} review_QNN.pdf files in this folder (each has its own provenance file)")
        print(f"merged {n_merged} question PDFs into review_all_questions.pdf", flush=True)
    except Exception as e:
        run.warn(f"could not build review_all_questions.pdf: {e}")
    run.finish(status=status)


if __name__ == "__main__":
    main()
