"""Q8: which area's spikes are most phase-locked to their own area's LFP at 4-10 Hz?

Primary measure: pairwise phase consistency (PPC); vector length (PLV) and the fraction of units significant (Rayleigh p < alpha) are sensitivity measures.
Reference LFP = the channel with the strongest 4-10 Hz power (area median signal as sensitivity). Phase locking is computed over high 4-10 Hz power
epochs only (power percentile 75 primary, 50 and 90 as sensitivity); using all data is the sensitivity check.
Method: 3rd-order Butterworth 4-10 Hz zero-phase (sosfiltfilt), Hilbert phase and envelope; spike phase = phase at the nearest LFP sample
(2 ms; at 10 Hz that is < 8 deg);
epochs = contiguous runs with envelope >= the percentile of that channel's envelope lasting >= min_epoch_s. A unit needs >= min_spikes in the epochs.
PPC = (|sum e^{i theta}|^2 - N) / (N (N - 1))  (Vinck et al. 2010). Second path: PPC from the definition (mean cosine of all pairwise phase differences) on a random
subsample of max_pair_spikes spikes per unit. Mouse 2 LFP clock is offset by ~6.5 s: by default mouse 2 is excluded (logged); lfp_policy='shift' applies the offset.
Raw-level output: unit_phase_locking.csv (per unit: area, N spikes in epochs, PPC, PLV, mean phase, Rayleigh p, for every variant).
"""
import dataclasses
import sys

import numpy as np
import pandas as pd
from scipy import signal

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_io as IO  # noqa: E402
import con2phys_lfp as LF  # noqa: E402
import con2phys_results as R  # noqa: E402
import con2phys_units as UN  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Q08Config(StrictConfig):
    fmt: str = "py"
    mice: str = ""
    band_lo: float = 4.0
    band_hi: float = 10.0
    lfp_policy: str = "exclude"        # exclude | shift  (mouse 2)
    power_pcts: str = "75,50,90"
    min_epoch_s: float = 0.25
    min_spikes: int = 50
    alpha: float = 0.05
    max_channels: int = 12
    max_pair_spikes: int = 400
    n_boot: int = 10000
    seed: int = 0
    mains_notch: bool = True
    run_suffix: str = ""               # non-empty (e.g. "_alt_mouse2_shifted") writes to its own folder so the index never mistakes it for the primary run
    drop_units: str = ""


def epochs_mask(env, pct, min_n):
    thr = np.percentile(env, pct)
    above = env >= thr
    d = np.diff(above.astype(int), prepend=0, append=0)
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    mask = np.zeros(len(env), bool)
    for s, e in zip(st, en):
        if e - s >= min_n:
            mask[s:e] = True
    return mask


def phase_stats(theta, alpha):
    n = len(theta)
    if n < 2:
        return dict(n=n, ppc=np.nan, plv=np.nan, mean_phase=np.nan, p=np.nan)
    z = np.exp(1j * theta).sum()
    ppc = (np.abs(z) ** 2 - n) / (n * (n - 1))
    plv = np.abs(z) / n
    Rr = np.abs(z)
    p = float(np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - Rr ** 2)) - (1 + 2 * n)))
    return dict(n=n, ppc=float(ppc), plv=float(plv), mean_phase=float(np.angle(z)), p=min(p, 1.0))


def ppc_pairwise(theta, rng, max_n):
    """Second path: PPC from the definition, mean cos(theta_j - theta_k) over pairs j < k, on a subsample."""
    if len(theta) > max_n:
        theta = rng.choice(theta, max_n, replace=False)
    d = theta[:, None] - theta[None, :]
    iu = np.triu_indices(len(theta), 1)
    return float(np.cos(d[iu]).mean())


def main(cfg_dict=None):
    cfg = Q08Config.from_dict(cfg_dict)
    if cfg.lfp_policy not in ("exclude", "shift"):
        raise ValueError(f"lfp_policy must be 'exclude' or 'shift', got {cfg.lfp_policy!r}")
    pcts = [float(p) for p in cfg.power_pcts.split(",")]
    fs = IO.LFP_FS
    run = R.Run("working", "q08_phase_locking" + cfg.run_suffix, "q08_phase_locking.py", cfg.to_dict(),
                notes="Phase locking to the area's own 4-10 Hz LFP; high-power epochs only is primary, power percentile 75; mouse 2 LFP excluded by default.")
    rng = np.random.default_rng(cfg.seed)
    sos = signal.butter(3, [cfg.band_lo, cfg.band_hi], btype="bandpass", fs=fs, output="sos")
    min_n = int(round(cfg.min_epoch_s * fs))
    unit_rows, agg = [], []
    max_second_path, n_second_path_units = 0.0, 0
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else None
    DROP = UN.load_drop_list(cfg.drop_units, run)
    for m in IO.all_mice(cfg.fmt, mice):
        UN.apply_drop_list(m, DROP, run)
        rng = np.random.default_rng([cfg.seed, m.mouse])
        LF.use_notched(m, cfg.mains_notch)
        for w in m.warnings:
            run.warn(f"mouse {m.mouse}: {w}")
        offset = 0.0
        if m.lfp_offset_s != 0.0:
            if cfg.lfp_policy == "exclude":
                run.warn(f"mouse {m.mouse}: LFP clock offset {m.lfp_offset_s} s; mouse excluded from Q8")
                continue
            offset = m.lfp_offset_s
            run.warn(f"mouse {m.mouse}: LFP shifted by measured offset {offset} s")
            run.warn(f"mouse {m.mouse}: the {offset} s offset has 0.1 s resolution; the shifted-LFP PPC is probably biased toward zero (treat as a lower bound; refining the offset to 5-10 ms is not done)")
        for a in IO.AREAS:
            lf = m.lfp[a]
            nch = lf.shape[0]
            chans = np.unique(np.linspace(0, nch - 1, min(cfg.max_channels, nch)).round().astype(int))
            X = np.asarray(lf[chans], dtype=float)
            filt = np.vstack([signal.sosfiltfilt(sos, x) for x in X])
            power = (filt ** 2).mean(1)
            ref_i = int(np.argmax(power))
            refs = {"strongest_channel": filt[ref_i], "area_median": signal.sosfiltfilt(sos, np.median(X, axis=0))}
            for ref_name, sig in refs.items():
                h = signal.hilbert(sig)
                ph, env = np.angle(h), np.abs(h)
                variants = [(f"epochs_p{int(p)}", epochs_mask(env, p, min_n)) for p in pcts] + [("all_data", np.ones(len(env), bool))]
                for vname, mask in variants:
                    if ref_name == "area_median" and vname not in (variants[0][0], "all_data"):
                        continue
                    for uid in m.area_units(a):
                        t = m.spikes[int(uid)] + offset
                        idx = np.rint(t * fs).astype(int)
                        good = (idx >= 0) & (idx < len(ph))
                        idx = idx[good]
                        idx = idx[mask[idx]]
                        st = phase_stats(ph[idx], cfg.alpha) if len(idx) >= cfg.min_spikes else dict(n=len(idx), ppc=np.nan, plv=np.nan, mean_phase=np.nan, p=np.nan)
                        if ref_name == "strongest_channel" and vname == variants[0][0] and np.isfinite(st["ppc"]):
                            sub = ph[idx]
                            if len(sub) > cfg.max_pair_spikes:
                                sub = np.random.default_rng(0).choice(sub, cfg.max_pair_spikes, replace=False)
                            max_second_path = max(max_second_path, abs(phase_stats(sub, cfg.alpha)["ppc"] - ppc_pairwise(sub, np.random.default_rng(0), len(sub))))
                            n_second_path_units += 1
                        unit_rows.append({"mouse": m.mouse, "area": a, "unit": int(uid), "reference": ref_name, "variant": vname,
                                          "ref_channel": int(chans[ref_i]) if ref_name == "strongest_channel" else -1, **{f"{k}": v for k, v in st.items()},
                                          "epoch_fraction_of_recording": float(mask.mean())})
        print(f"mouse {m.mouse} done", flush=True)
    ud = pd.DataFrame(unit_rows)
    run.table(ud, "unit_phase_locking.csv")
    ud["sig"] = ud.p < cfg.alpha
    valid = ud[np.isfinite(ud.ppc)]
    pm = valid.groupby(["mouse", "area", "reference", "variant"]).agg(ppc=("ppc", "mean"), plv=("plv", "mean"), frac_sig=("sig", "mean"),
                                                                      n_units=("ppc", "size")).reset_index().rename(columns={"area": "group"})
    n_units_total = ud.groupby(["mouse", "area", "reference", "variant"]).size().reset_index(name="n_units_all").rename(columns={"area": "group"})
    pm = pm.merge(n_units_total, on=["mouse", "group", "reference", "variant"])
    pm["frac_units_below_min_spikes"] = 1 - pm.n_units / pm.n_units_all
    run.table(pm, "per_mouse_all.csv")
    n_low = {}
    for (ref, var), sub in ud.groupby(["reference", "variant"]):
        n_drop, n_all = int((~np.isfinite(sub.ppc)).sum()), len(sub)
        mx = float(pm[(pm.reference == ref) & (pm.variant == var)].frac_units_below_min_spikes.max())
        n_low[f"{ref}_{var}"] = {"units_below_min_spikes": n_drop, "units_total": n_all, "max_frac_in_a_mouse_area": round(mx, 4)}
        run.warn(f"{ref} / {var}: {n_drop} of {n_all} unit rows have fewer than min_spikes={cfg.min_spikes} spikes in the epochs and are NaN (largest share in one mouse-area {mx:.2f})")
    run.extra["units_below_min_spikes_by_variant"] = n_low
    summary = {}
    for (ref, var), sub in pm.groupby(["reference", "variant"]):
        for col, lab in (("ppc", "mean PPC"), ("plv", "mean vector length"), ("frac_sig", "fraction of units significant")):
            if sub.loc[sub[col].notna(), "mouse"].nunique() < 6:
                run.warn(f"{col}_{ref}_{var}: fewer than 6 mice with a value; group table and figure not produced")
                continue
            name = f"{col}_{ref}_{var}"
            gt = R.group_table(sub, col, n_boot=cfg.n_boot, seed=cfg.seed)
            run.table(gt, f"groups_{name}.csv")
            run.table(R.paired_table(sub, col, n_boot=cfg.n_boot, seed=cfg.seed), f"paired_{name}.csv")
            if ref == "strongest_channel" and (var == f"epochs_p{int(pcts[0])}" or var == "all_data"):
                R.dots_figure(sub, col, lab, f"Q8 {lab}, {var}, ref {ref}", str(run.dir / f"fig_{name}"), footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
            summary[name] = gt[["group", "n_mice", "estimate", "lo", "hi", "n_mice_highest"]].round(5).to_dict(orient="records")
    run.finish(second_path_max_abs_diff_ppc_closed_form_vs_pairwise=max_second_path, second_path_n_units_checked=n_second_path_units, summary=summary)


if __name__ == "__main__":
    main()
