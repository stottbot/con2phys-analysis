"""Q7: which area has the highest density of putative fast-spiking (narrow-spiking) units?

Density = the fraction of an area's units classed narrow-spiking, computed per mouse and then summarised across mice. Two classifiers are run side by
side: a fixed trough-to-peak cut-off and a two-component Gaussian mixture on log trough-to-peak time. The waveform alone is the primary measure;
a firing-rate condition is a sensitivity analysis. Waveforms: [units x 128] at 30 kHz on the best channel. Measures: trough-to-peak time and half-width of
the trough, from a cubic-spline x8 upsampled waveform (polarity-checked: positive-going waveforms are inverted and counted).
The cut-off values (0.4 ms, with 0.35 and 0.45 ms as sensitivity) are read from the per-area histograms, which the script also writes.
Second path: the same measures without upsampling. Also writes unit_table.csv (reused by Q9).
"""
import dataclasses
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from sklearn.mixture import GaussianMixture

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_io as IO  # noqa: E402
import con2phys_results as R  # noqa: E402
import con2phys_units as UN  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Q07Config(StrictConfig):
    fmt: str = "py"
    fs_wave_hz: float = 30000.0
    upsample: int = 8
    baseline_samples: int = 10
    cutoff_ms: float = 0.4               # narrow-spiking cut-off (trough-to-peak time)
    sens_cutoffs_ms: str = "0.35,0.45"
    rate_conjunction_hz: float = 5.0     # sensitivity: narrow AND rate >= this
    gmm_seed: int = 0
    n_boot: int = 10000
    seed: int = 0
    run_suffix: str = ""               # non-empty writes to its own folder (sweep / alternative runs)
    drop_units: str = ""


def measures(w, cfg, upsample):
    w = w.astype(float) - w[:cfg.baseline_samples].mean()
    inverted = abs(w.max()) > abs(w.min())            # positive-going dominant deflection
    if inverted:
        w = -w
    if upsample > 1:
        x = np.arange(len(w))
        xu = np.arange(0, len(w) - 1 + 1e-9, 1.0 / upsample)
        w = CubicSpline(x, w)(xu)
        step = 1.0 / upsample
    else:
        step = 1.0
    i_min = int(np.argmin(w))
    trough = w[i_min]
    if i_min >= len(w) - 2:
        return np.nan, np.nan, inverted, i_min * step, trough
    i_max = i_min + int(np.argmax(w[i_min:]))
    t2p_ms = (i_max - i_min) * step / cfg.fs_wave_hz * 1000.0
    half = trough / 2.0
    below = w <= half
    lo = i_min
    while lo > 0 and below[lo - 1]:
        lo -= 1
    hi = i_min
    while hi < len(w) - 1 and below[hi + 1]:
        hi += 1
    def cross(i0, i1):       # linear interpolation of the half-amplitude crossing between samples i0 (above) and i1 (below)
        a, b = w[i0], w[i1]
        return i0 + (half - a) / (b - a) * (i1 - i0) if b != a else float(i1)
    left = cross(lo - 1, lo) if lo > 0 else float(lo)
    right = cross(hi + 1, hi) if hi < len(w) - 1 else float(hi)
    hw_ms = (right - left) * step / cfg.fs_wave_hz * 1000.0
    return t2p_ms, hw_ms, inverted, i_min * step, trough


def main(cfg_dict=None):
    cfg = Q07Config.from_dict(cfg_dict)
    sens = [float(x) for x in cfg.sens_cutoffs_ms.split(",")]
    run = R.Run("working", "q07_fast_spiking_density" + cfg.run_suffix, "q07_fast_spiking_density.py", cfg.to_dict(),
                notes="Narrow-spiking unit fraction per area: fixed trough-to-peak cut-off and two-component mixture, with sensitivity analyses.")
    urows = []
    DROP = UN.load_drop_list(cfg.drop_units, run)
    for m in IO.all_mice(cfg.fmt):
        UN.apply_drop_list(m, DROP, run)
        for w in m.warnings:
            run.warn(f"mouse {m.mouse}: {w}")
        for _, u in m.units.iterrows():
            wf = m.waveforms[int(u.waveform_row)]
            t2p, hw, inv, imin, tr = measures(wf, cfg, cfg.upsample)
            t2p_raw, hw_raw, _, _, _ = measures(wf, cfg, 1)
            urows.append({"mouse": m.mouse, "area": int(u.area), "cluster_id": int(u.cluster_id), "rate_hz": float(u.rate_hz),
                          "t2p_ms": t2p, "halfwidth_ms": hw, "inverted": inv, "trough_index_samples": imin, "trough_amp": tr,
                          "t2p_ms_no_upsample": t2p_raw, "halfwidth_ms_no_upsample": hw_raw})
        print(f"mouse {m.mouse} done", flush=True)
    U = pd.DataFrame(urows)
    n_bad = int(U.t2p_ms.isna().sum())
    if n_bad:
        run.warn(f"{n_bad} units with no valid trough-to-peak (trough at the end of the window); excluded from classification")
    run.extra["n_units"] = len(U)
    run.extra["n_inverted_positive_going"] = int(U.inverted.sum())
    V = U.dropna(subset=["t2p_ms"]).copy()
    V["is_narrow_cutoff"] = V.t2p_ms < cfg.cutoff_ms
    for c in sens:
        V[f"is_narrow_cutoff_{c}"] = V.t2p_ms < c
    V["is_narrow_cutoff_and_rate"] = V.is_narrow_cutoff & (V.rate_hz >= cfg.rate_conjunction_hz)
    # two-component mixture on log trough-to-peak, pooled over all units
    z = np.log(V.t2p_ms.to_numpy()).reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, random_state=cfg.gmm_seed, n_init=5).fit(z)
    narrow_comp = int(np.argmin(gmm.means_.ravel()))
    post = gmm.predict_proba(z)[:, narrow_comp]
    V["is_narrow_gmm"] = post > 0.5
    V["gmm_posterior_narrow"] = post
    run.extra["gmm"] = {"means_ms": [float(np.exp(v)) for v in gmm.means_.ravel()], "weights": [float(v) for v in gmm.weights_],
                        "narrow_component_index": narrow_comp, "converged": bool(gmm.converged_)}
    # second path agreement: classification with vs without upsampling
    V["is_narrow_cutoff_no_upsample"] = V.t2p_ms_no_upsample < cfg.cutoff_ms
    run.extra["n_units_exactly_at_cutoff_no_upsample"] = int(np.isclose(V.t2p_ms_no_upsample, cfg.cutoff_ms).sum())
    run.extra["n_units_exactly_at_cutoff_primary_upsampled"] = {str(c): int(np.isclose(V.t2p_ms, c, rtol=0, atol=1e-9).sum())
                                                                for c in [cfg.cutoff_ms] + list(sens)}
    run.extra["second_path_cutoff_class_agreement_upsampled_vs_raw"] = float((V.is_narrow_cutoff == V.is_narrow_cutoff_no_upsample).mean())
    V.to_csv(run.dir / "unit_table.csv", index=False)
    # density per mouse x area
    cols = {"is_narrow_cutoff": "frac_narrow_cutoff", "is_narrow_gmm": "frac_narrow_gmm", "is_narrow_cutoff_and_rate": "frac_narrow_cutoff_and_rate",
            "is_narrow_cutoff_no_upsample": "frac_narrow_cutoff_no_upsample"}
    for c in sens:
        cols[f"is_narrow_cutoff_{c}"] = f"frac_narrow_cutoff_{c}"
    g = V.groupby(["mouse", "area"])
    pm = g.size().rename("n_units").reset_index()
    for src, dst in cols.items():
        pm = pm.merge(g[src].mean().rename(dst).reset_index(), on=["mouse", "area"])
    ni = V[~V.inverted.astype(bool)].groupby(["mouse", "area"])["is_narrow_cutoff"].mean().rename("frac_narrow_cutoff_excl_inverted").reset_index()
    pm = pm.merge(ni, on=["mouse", "area"], how="left")
    pm = pm.merge(g["inverted"].sum().rename("n_inverted").reset_index(), on=["mouse", "area"])
    cols["is_narrow_cutoff_excl_inverted"] = "frac_narrow_cutoff_excl_inverted"
    pm = pm.rename(columns={"area": "group"})
    run.table(pm, "per_mouse.csv")
    summary = {}
    for src, dst in cols.items():
        gt = R.group_table(pm, dst, n_boot=cfg.n_boot, seed=cfg.seed)
        run.table(gt, f"groups_{dst}.csv")
        run.table(R.paired_table(pm, dst, n_boot=cfg.n_boot, seed=cfg.seed), f"paired_{dst}.csv")
        R.dots_figure(pm, dst, "fraction of units classed narrow-spiking", f"Q7 {dst}", str(run.dir / f"fig_{dst}"), footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
        summary[dst] = gt[["group", "n_mice", "estimate", "lo", "hi", "n_mice_highest", "n_mice_lowest"]].round(4).to_dict(orient="records")
    # figures: per-area trough-to-peak histograms and pooled scatter
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True, sharey=True)
    for a, ax in zip(IO.AREAS, axs):
        v = V[V.area == a]
        ax.hist(v.t2p_ms, bins=np.arange(0, max(1.6, float(V.t2p_ms.max()) + 0.05), 0.025), color="0.4")
        ax.axvline(cfg.cutoff_ms, color="C3")
        ax.set_title(f"area {a}: {len(v)} units (red = {cfg.cutoff_ms:g} ms cut-off)")
        ax.set_xlabel("trough-to-peak (ms)")
    axs[0].set_ylabel("units")
    fig.tight_layout()
    fig.savefig(run.dir / "review_t2p_histograms_by_area.png", dpi=200)
    fig.savefig(run.dir / "review_t2p_histograms_by_area.pdf")
    plt.close(fig)
    R.write_provenance(run.dir / "review_t2p_histograms_by_area.png", run.footer(), f"red line = cutoff_ms {cfg.cutoff_ms}")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for a, c in zip(IO.AREAS, ("C0", "C1", "C2")):
        v = V[V.area == a]
        ax.plot(v.t2p_ms, v.halfwidth_ms, ".", color=c, ms=4, label=f"area {a}")
    ax.set_xlabel("trough-to-peak (ms)")
    ax.set_ylabel("half-width (ms)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(run.dir / "review_t2p_vs_halfwidth.png", dpi=200)
    plt.close(fig)
    R.write_provenance(run.dir / "review_t2p_vs_halfwidth.png", run.footer())
    run.finish(summary=summary)


if __name__ == "__main__":
    main()
