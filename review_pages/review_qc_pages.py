"""Raw-data QC pages. One multi-page PDF per mouse plus a summary sheet across mice. Raw data are only read.

Pages per mouse: (1) trial table: segment durations, ITI, variables A/B/C over trial index (run structure, drift), class balance;
(2) spikes: 10 s raster per area, firing-rate histogram per area, mean waveforms per area, interspike-interval histogram per area (refractory violations);
(3) LFP: 10 s raw traces (5 channels per area), PSD per channel 0.5-250 Hz per area, channel-by-channel correlation matrix per area (dead channels, shared reference);
(4) clock alignment: the saved spike-vs-trial and spike-vs-LFP results for this mouse, plus a fresh 20 s population-rate vs LFP-envelope overlay.
Summary sheet (all mice): units per area, LFP channels per area, recording length, trial counts and exclusions, alignment lag per area.
Every raw point is drawn where points are drawn (rasters, per-trial values); axes fit the data. Provenance is a sidecar text file beside each PDF / figure
(<file name>.provenance.txt), never drawn on the page.
Run: python review_qc_pages.py
"""
import dataclasses
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy import signal  # noqa: E402

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_io as IO  # noqa: E402
import con2phys_results as R  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402

def _latest_alignment():
    """Newest complete phase2_alignment run (one with both the spikes-vs-LFP table and a receipt); falls back to a fixed earlier run if none is found."""
    import glob as _g, os as _o
    runs = sorted(d for d in _g.glob("D:/analysis/con2phys/working/phase2_alignment/2*/") if _o.path.exists(_o.path.join(d, "test_b_spikes_vs_lfp.csv"))
                  and _o.path.exists(_o.path.join(d, "receipt.json")))
    if not runs:
        print("WARNING: no complete phase2_alignment run found; falling back to run 20260929_090830", flush=True)
        return "D:/analysis/con2phys/working/phase2_alignment/20260929_090830"
    return runs[-1].rstrip("/\\")


ALIGN = _latest_alignment()
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 12})
AC = {1: "C0", 2: "C1", 3: "C2"}


@dataclasses.dataclass(frozen=True)
class QCConfig(StrictConfig):
    fmt: str = "py"
    mice: str = ""
    raster_s: float = 10.0
    raster_start_frac: float = 0.5      # where in the recording the example window starts
    n_trace_channels: int = 5
    max_psd_channels: int = 40
    max_corr_channels: int = 60
    corr_seconds: float = 300.0         # LFP seconds used for the channel correlation matrices
    seed: int = 0


def footer(fig, run, page):
    """Draws nothing. Provenance is written once per PDF / figure file as a sidecar text file (R.write_provenance in main)."""
    return None


def page_trials(m, run, pdf):
    tr = m.trials
    fig, ax = plt.subplots(3, 3, figsize=(15, 10))
    seg = {"pre (trial_start->stim_start)": tr.stim_start - tr.trial_start, "stim->outcome": tr.outcome - tr.stim_start, "outcome->trial_end": tr.trial_end - tr.outcome}
    for k, (name, v) in enumerate(seg.items()):
        a = ax[0, k]
        a.hist(np.log10(v.clip(lower=1e-3)), bins=50, color="0.4")
        a.set_xlabel(f"log10 duration (s): {name}")
        a.set_ylabel("trials")
        a.set_title(f"median {v.median():.3f} s, max {v.max():.1f} s", loc="left")
    iti = (tr.trial_start.shift(-1) - tr.trial_end).dropna()
    ax[1, 0].hist(np.log10(iti.clip(lower=1e-3)), bins=50, color="0.4")
    ax[1, 0].set_xlabel("log10 inter-trial interval (s)"); ax[1, 0].set_ylabel("trials")
    ax[1, 1].plot(tr.trial_start.to_numpy() / 60, ".", ms=3, color="0.3")
    ax[1, 1].set_xlabel("trial index"); ax[1, 1].set_ylabel("trial_start (min)"); ax[1, 1].set_title(f"trials cover {tr.trial_start.min() / 60:.1f}-{tr.trial_end.max() / 60:.1f} of {m.duration_s / 60:.1f} min", loc="left")
    ax[1, 2].axis("off")
    ax[1, 2].text(0, 0.9, f"trials kept {len(tr)} of {m.trials_raw_n}\nexclusions {m.trial_exclusions}\n" + "\n".join(f"{v}: {dict(tr[v].value_counts().sort_index())}" for v in ("variable_A", "variable_B", "variable_C")),
                  va="top", fontsize=11)
    for k, v in enumerate(("variable_A", "variable_B", "variable_C")):
        a = ax[2, k]
        y = tr[v].to_numpy()
        a.plot(y + np.random.default_rng(0).uniform(-0.06, 0.06, len(y)), ".", ms=3, color="0.3", alpha=0.6)   # every trial drawn, jittered
        w = 30
        a.plot(np.convolve(y, np.ones(w) / w, mode="valid"), "-", color="C3", lw=2)
        a.set_xlabel("trial index"); a.set_ylabel(v); a.set_title(f"red = {w}-trial running mean", loc="left")
    fig.suptitle(f"Mouse {m.mouse}: trial table", x=0.01, ha="left", fontsize=14)
    footer(fig, run, "trials"); fig.tight_layout(rect=(0, 0.02, 1, 0.97)); pdf.savefig(fig); plt.close(fig)


def page_spikes(m, run, pdf, cfg):
    t0 = m.duration_s * cfg.raster_start_frac
    fig, ax = plt.subplots(4, 3, figsize=(15, 12))
    for a in IO.AREAS:
        k = a - 1
        r = ax[0, k]
        ids = m.area_units(a)
        for row, u in enumerate(ids):
            s = m.spikes[int(u)]
            s = s[(s >= t0) & (s < t0 + cfg.raster_s)]
            r.plot(s - t0, np.full(len(s), row), "|", color=AC[a], ms=4)
        r.set_xlim(0, cfg.raster_s); r.set_ylim(-1, max(len(ids), 1)); r.set_xlabel("s"); r.set_ylabel("unit")
        r.set_title(f"Area {a}: {len(ids)} units, raster from t={t0:.0f} s", loc="left")
        rates = m.units.loc[m.units.area == a, "rate_hz"].to_numpy()
        h = ax[1, k]
        h.hist(np.log10(np.clip(rates, 1e-3, None)), bins=25, color=AC[a])
        h.set_xlabel("log10 rate (Hz)"); h.set_ylabel("units"); h.set_title(f"median {np.median(rates):.2f} Hz, range {rates.min():.3f}-{rates.max():.1f}", loc="left")
        w = ax[2, k]
        rows = m.units.loc[m.units.area == a, "waveform_row"].to_numpy()
        tt = np.arange(128) / 30.0
        for rr in rows:
            w.plot(tt, m.waveforms[rr], color=AC[a], lw=0.6, alpha=0.6)
        w.set_xlabel("ms"); w.set_ylabel("mean waveform (a.u.)"); w.set_title(f"all {len(rows)} waveforms", loc="left")
        isi = ax[3, k]
        viol, tot = 0, 0
        allisi = []
        for u in ids:
            s = m.spikes[int(u)]
            d = np.diff(s)
            allisi.append(d[d < 0.1])
            viol += int((d < 0.002).sum()); tot += len(d)
        allisi = np.concatenate(allisi) if allisi else np.array([])
        isi.hist(allisi * 1000, bins=np.arange(0, 100, 1), color=AC[a])
        isi.axvline(2, color="k", ls="--", lw=1)
        isi.set_xlabel("ISI (ms), <100 ms"); isi.set_ylabel("intervals"); isi.set_title(f"ISI < 2 ms: {100 * viol / max(tot, 1):.3f}% of intervals", loc="left")
    fig.suptitle(f"Mouse {m.mouse}: spikes", x=0.01, ha="left", fontsize=14)
    footer(fig, run, "spikes"); fig.tight_layout(rect=(0, 0.02, 1, 0.97)); pdf.savefig(fig); plt.close(fig)


def page_lfp(m, run, pdf, cfg):
    fs = IO.LFP_FS
    fig, ax = plt.subplots(3, 3, figsize=(15, 12))
    i0 = int(m.duration_s * cfg.raster_start_frac * fs)
    n = int(cfg.raster_s * fs)
    for a in IO.AREAS:
        k = a - 1
        lf = m.lfp[a]
        nch = lf.shape[0]
        ch = np.unique(np.linspace(0, nch - 1, min(cfg.n_trace_channels, nch)).round().astype(int))
        t = ax[0, k]
        seg = np.asarray(lf[ch, i0:i0 + n], dtype=float)
        step = np.nanmax(np.abs(seg)) * 1.2 if np.isfinite(seg).all() else 1.0
        for r, c in enumerate(ch):
            t.plot(np.arange(seg.shape[1]) / fs, seg[r] + r * step, lw=0.6, color=AC[a])
        t.set_yticks(np.arange(len(ch)) * step); t.set_yticklabels([f"ch {c}" for c in ch]); t.set_xlabel("s")
        t.set_title(f"Area {a}: {nch} channels, raw traces (offset)", loc="left")
        pc = np.unique(np.linspace(0, nch - 1, min(cfg.max_psd_channels, nch)).round().astype(int))
        X = np.asarray(lf[pc, :], dtype=float)
        f, P = signal.welch(X, fs=fs, nperseg=2048, axis=1)
        p = ax[1, k]
        for r in range(P.shape[0]):
            p.loglog(f[1:], P[r, 1:], lw=0.6, color=AC[a], alpha=0.6)
        p.set_xlabel("Hz"); p.set_ylabel("PSD"); p.set_title(f"PSD, {len(pc)} channels (all overlaid)", loc="left")
        p.axvline(250, color="k", ls="--", lw=1)
        cc = np.unique(np.linspace(0, nch - 1, min(cfg.max_corr_channels, nch)).round().astype(int))
        j0 = int(len(lf[0]) * 0.25)
        Y = np.asarray(lf[cc, j0:j0 + int(cfg.corr_seconds * fs)], dtype=float)
        C = np.corrcoef(Y)
        im = ax[2, k].imshow(C, vmin=-1, vmax=1, cmap="RdBu_r", origin="lower")
        ax[2, k].set_xlabel("channel (deep -> superficial)"); ax[2, k].set_title(f"channel correlation ({cfg.corr_seconds:.0f} s)", loc="left")
        fig.colorbar(im, ax=ax[2, k], fraction=0.046)
    fig.suptitle(f"Mouse {m.mouse}: LFP (dashed line = Nyquist 250 Hz)", x=0.01, ha="left", fontsize=14)
    footer(fig, run, "lfp"); fig.tight_layout(rect=(0, 0.02, 1, 0.97)); pdf.savefig(fig); plt.close(fig)


def page_align(m, run, pdf, cfg):
    ta = pd.read_csv(f"{ALIGN}/test_a_spikes_vs_trials.csv")
    tb = pd.read_csv(f"{ALIGN}/test_b_spikes_vs_lfp.csv")
    ta, tb = ta[ta.mouse == m.mouse], tb[tb.mouse == m.mouse]
    fig, ax = plt.subplots(2, 1, figsize=(15, 9))
    ax[0].axis("off")
    ax[0].text(0, 1, f"Saved alignment results (phase2_alignment run {str(ALIGN).replace(chr(92), '/').rstrip('/').split('/')[-1]}, cross-correlation, 0.1 s resolution)\n\nspikes vs trial events:\n" +
               ta[["event", "n_trials", "best_shift_s", "t_at_shift0", "t_at_best"]].round(3).to_string(index=False) +
               "\n\nspikes vs LFP (positive lag = LFP later than spikes):\n" + tb[["area", "n_units", "corr_at_lag0", "best_lag_s", "corr_at_best"]].round(3).to_string(index=False) +
               f"\n\nloader lfp_offset_s = {m.lfp_offset_s} (never applied silently)", va="top", family="monospace", fontsize=10)
    fs = IO.LFP_FS
    t0 = m.duration_s * 0.5
    n = int(20 * fs)
    i0 = int(t0 * fs)
    for a in IO.AREAS:
        lf = m.lfp[a]
        x = np.asarray(lf[:, i0:i0 + n], dtype=float).mean(0)
        env = np.abs(signal.hilbert(signal.sosfiltfilt(signal.butter(3, [4, 100], btype="bandpass", fs=fs, output="sos"), x)))
        tt = np.arange(n) / fs
        rate = np.histogram(m.area_spikes(a), bins=np.arange(t0, t0 + 20 + 0.1, 0.1))[0] * 10.0
        ax[1].plot(tt, (env - env.mean()) / env.std() + 4 * (a - 1), color=AC[a], lw=0.7)
        ax[1].plot(np.arange(len(rate)) * 0.1 + 0.05, (rate - rate.mean()) / (rate.std() or 1) + 4 * (a - 1), color="k", lw=1.0)
    ax[1].set_xlabel("s from t=%.0f s" % t0); ax[1].set_title("Per area (offset): LFP 4-100 Hz envelope z (colour) and population rate z (black), 20 s", loc="left")
    fig.suptitle(f"Mouse {m.mouse}: clock alignment", x=0.01, ha="left", fontsize=14)
    footer(fig, run, "alignment"); fig.tight_layout(rect=(0, 0.02, 1, 0.97)); pdf.savefig(fig); plt.close(fig)


def main(cfg_dict=None):
    cfg = QCConfig.from_dict(cfg_dict)
    run = R.Run("working", "review_qc_pages", "review_qc_pages.py", cfg.to_dict(), notes="Level-1 raw-data QC pages; no analysis, plots only.")
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else None
    rows = []
    ta = pd.read_csv(f"{ALIGN}/test_b_spikes_vs_lfp.csv")
    for m in IO.all_mice(cfg.fmt, mice):
        for w in m.warnings:
            run.warn(f"mouse {m.mouse}: {w}")
        with PdfPages(run.dir / f"qc_mouse_{m.mouse:02d}.pdf") as pdf:
            page_trials(m, run, pdf)
            page_spikes(m, run, pdf, cfg)
            page_lfp(m, run, pdf, cfg)
            page_align(m, run, pdf, cfg)
        R.write_provenance(run.dir / f"qc_mouse_{m.mouse:02d}.pdf", run.footer(), "pages: trials, spikes, lfp, alignment", f"alignment source: {ALIGN}")
        for a in IO.AREAS:
            rows.append({"mouse": m.mouse, "area": a, "units": len(m.area_units(a)), "lfp_channels": m.lfp[a].shape[0], "duration_min": m.duration_s / 60,
                         "trials_kept": len(m.trials), "trials_raw": m.trials_raw_n, "best_lfp_lag_s": float(ta[(ta.mouse == m.mouse) & (ta.area == a)].best_lag_s.iloc[0])})
        print(f"mouse {m.mouse} done", flush=True)
    S = pd.DataFrame(rows)
    run.table(S, "qc_summary.csv")
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    for a in IO.AREAS:
        s = S[S.area == a]
        ax[0, 0].plot(s.mouse, s.units, "o-", color=AC[a], label=f"area {a}")
        ax[0, 1].plot(s.mouse, s.lfp_channels, "o-", color=AC[a])
        ax[1, 1].plot(s.mouse, s.best_lfp_lag_s, "o", color=AC[a])
    d = S.drop_duplicates("mouse")
    ax[1, 0].plot(d.mouse, d.duration_min, "ks-")
    ax[0, 0].set_ylabel("units"); ax[0, 1].set_ylabel("LFP channels"); ax[1, 0].set_ylabel("recording length (min)"); ax[1, 1].set_ylabel("best spike-vs-LFP lag (s)")
    for a_ in ax.ravel():
        a_.set_xlabel("mouse")
        a_.set_xticks(range(1, 19))          # whole mouse numbers only
    ax[0, 0].legend()
    fig.suptitle("QC summary across mice (every point = one mouse-area)", x=0.01, ha="left", fontsize=14)
    footer(fig, run, "summary")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    for ext in ("png", "pdf"):
        fig.savefig(run.dir / f"qc_summary.{ext}", dpi=200 if ext == "png" else None)
    plt.close(fig)
    R.write_provenance(run.dir / "qc_summary.png", run.footer(), "page: summary")
    run.finish()


if __name__ == "__main__":
    main()
