"""Q3 depth profile of the LFP of one region (Region 3).

Is there depth structure in the LFP of Region 3 (the region with the most channels: median 45, 20 um apart, about 0.9 mm), and do the primary Q3
detector's events (100-200 Hz envelope > 3 SD; event_times_primary.npz of the primary Q3 run) have a depth signature?
Per mouse, on all channels of the region (channels contiguous, index 0 = deepest, 20 um apart):
  1. Welch PSD (2 s Hann, 50% overlap) over the whole recording, kept 1-100 Hz (the release is low-pass filtered near 100 Hz); band power
     (integral of the PSD over the band, log10 uV^2) in delta 1-4, theta 6-10, beta 15-30, gamma 30-80 Hz.
  2. Channel x channel Pearson correlation of the raw LFP over the first corr_s seconds, to verify the depth order (neighbours should correlate
     most, falling smoothly with index distance). A mouse is FLAGGED when any channel's best-correlated partner is more than flag_partner_dist
     channels away, or when the mean correlation is not monotonically falling over the first 5 index distances.
  3. Event-triggered average LFP (+-eta_half_s) on every channel, at the Q3 events and at control times (each event shifted by a random
     +-shift_lo_s..shift_hi_s, same count before edge drops), and its current source density: CSD = -(V[i+1] - 2 V[i] + V[i-1]) / h^2,
     h = 20 um, end channels dropped, units uV/mm^2 (conductivity not applied, so it is a CSD up to a constant). Optional 3-channel Hamming
     smoothing across depth before the second difference (csd_hamming3; off by default).
  The LFP is not re-referenced by this script; each channel's mean over the recording is removed before the event-triggered average.
  Units: the release gives none; volts are assumed (as in Q2), scaled to uV by lfp_scale.
  Unit depth is not in the release, so spikes are not placed on the depth axis.
Mouse 2: events are already on the LFP clock and the LFP is indexed on the LFP clock, so no offset is applied here (a warning is logged).
Per-mouse checkpoints: con2phys_checkpoint.Checkpoint (a rerun with the same settings and code skips finished mice).
"""
import dataclasses
import sys

import numpy as np
import pandas as pd
from scipy import signal

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_io as IO  # noqa: E402
import con2phys_results as R  # noqa: E402
import con2phys_checkpoint as CK  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402


@dataclasses.dataclass(frozen=True)
class LaminarConfig(StrictConfig):
    fmt: str = "py"
    area: int = 3
    source_run: str = "D:/analysis/con2phys/working/q03_ripples/20261018_143448"
    band: str = "100-200"                 # which primary detector row supplies best_channel
    thr: float = 3.0
    lfp_scale: float = 1e6                # volts ASSUMED -> uV
    welch_win_s: float = 2.0
    welch_overlap: float = 0.5
    fmin: float = 1.0
    fmax: float = 100.0
    bands: str = "delta:1-4,theta:6-10,beta:15-30,gamma:30-80"
    corr_s: float = 300.0
    flag_partner_dist: int = 2
    eta_half_s: float = 0.15
    shift_lo_s: float = 5.0
    shift_hi_s: float = 60.0
    spacing_um: float = 20.0
    csd_hamming3: bool = False
    seed: int = 0
    mice: str = ""
    run_suffix: str = ""


def parse_bands(s):
    out = {}
    for item in s.split(","):
        name, rng = item.split(":")
        lo, hi = rng.split("-")
        out[name] = (float(lo), float(hi))
    return out


def csd(v, h_mm, hamming3):
    """v: channels x time (index 0 deepest). Returns -(second difference)/h^2 on channels 1..n-2 (uV/mm^2)."""
    if hamming3:
        w = np.hamming(3)
        w = w / w.sum()
        vs = v.copy()
        vs[1:-1] = w[0] * v[:-2] + w[1] * v[1:-1] + w[2] * v[2:]
        v = vs
    return -(v[2:] - 2 * v[1:-1] + v[:-2]) / h_mm ** 2


def eta(X, centres, half):
    """mean of X[:, c-half : c+half+1] over centres (centres already inside the recording)."""
    idx = centres[:, None] + np.arange(-half, half + 1)[None, :]
    return X[:, idx].mean(axis=1)


def main(cfg_dict=None):
    cfg = LaminarConfig.from_dict(cfg_dict)
    fs = IO.LFP_FS
    a = cfg.area
    bands = parse_bands(cfg.bands)
    run = R.Run("working", "q03_laminar" + cfg.run_suffix, "q03_laminar.py", cfg.to_dict(),
                notes=f"Depth profile of Region {a}: per-channel PSD and band power, channel correlation (depth order check), "
                      "event-triggered LFP and CSD at the primary Q3 events and at control times.")
    ev_all = np.load(cfg.source_run + "/event_times_primary.npz")
    pm_src = pd.read_csv(cfg.source_run + "/per_mouse_all.csv")
    pm_src = pm_src[(pm_src["band"] == cfg.band) & (np.isclose(pm_src["thr"], cfg.thr))].set_index(["mouse", "group"])
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else None
    nper = int(round(cfg.welch_win_s * fs))
    half = int(round(cfg.eta_half_s * fs))
    h_mm = cfg.spacing_um / 1000.0
    ck = CK.Checkpoint(run, cfg.to_dict(), script="q03_laminar.py", mice=mice)
    rows_mouse, rows_chan, store = ck.list(), ck.list(), ck.dict()
    for m in ck.mice(IO.all_mice, cfg.fmt):
        mid = m.mouse
        rng = np.random.default_rng([cfg.seed, mid])
        if m.lfp_offset_s:
            run.warn(f"mouse {mid}: LFP clock is {m.lfp_offset_s} s after the spike clock; events are on the LFP clock and the LFP is indexed on it, so no shift applied")
        X = np.asarray(m.lfp[a], dtype=float) * cfg.lfp_scale          # channels x samples, uV (assumed volts)
        nch, ns = X.shape
        X -= X.mean(axis=1, keepdims=True)
        # ---- 1. PSD and band power
        f, P = signal.welch(X, fs=fs, window="hann", nperseg=nper, noverlap=int(nper * cfg.welch_overlap), axis=1)
        keep = (f >= cfg.fmin) & (f <= cfg.fmax)
        df = f[1] - f[0]
        bp = {}
        for name, (lo, hi) in bands.items():
            sel = (f >= lo) & (f <= hi)
            bp[name] = np.log10(P[:, sel].sum(axis=1) * df)
        # ---- 2. correlation and depth-order check
        nc = min(ns, int(round(cfg.corr_s * fs)))
        C = np.corrcoef(X[:, :nc])
        Cn = C.copy()
        np.fill_diagonal(Cn, -np.inf)
        partner_dist = np.abs(np.argmax(Cn, axis=1) - np.arange(nch))
        dmax = min(10, nch - 1)
        mean_by_dist = np.array([np.mean(np.diag(C, d)) for d in range(1, dmax + 1)])
        monotonic5 = bool(np.all(np.diff(mean_by_dist[:5]) < 0))
        n_far = int(np.sum(partner_dist > cfg.flag_partner_dist))
        flagged = (n_far > 0) or (not monotonic5)
        if flagged:
            run.warn(f"mouse {mid} region {a}: depth order NOT clean ({n_far} channels whose best partner is > {cfg.flag_partner_dist} channels away; "
                     f"mean corr by distance 1-5 monotonic falling: {monotonic5})")
        # ---- 3. event-triggered LFP and CSD
        ev = np.asarray(ev_all[f"m{mid}_a{a}"], dtype=float)
        n_ev_all = len(ev)
        shifts = rng.uniform(cfg.shift_lo_s, cfg.shift_hi_s, n_ev_all) * rng.choice([-1, 1], n_ev_all)
        ctrl = ev + shifts
        ce = np.round(ev * fs).astype(int)
        cc = np.round(ctrl * fs).astype(int)
        ce = ce[(ce - half >= 0) & (ce + half < ns)]
        cc = cc[(cc - half >= 0) & (cc + half < ns)]
        if n_ev_all - len(ce) or n_ev_all - len(cc):
            run.warn(f"mouse {mid}: {n_ev_all - len(ce)} events and {n_ev_all - len(cc)} control times dropped at the recording edges")
        if len(ce) == 0:
            run.warn(f"mouse {mid} region {a}: no events; ETA and CSD are NaN")
            e_ev = e_ct = np.full((nch, 2 * half + 1), np.nan)
        else:
            e_ev, e_ct = eta(X, ce, half), eta(X, cc, half)
        c_ev, c_ct = csd(e_ev, h_mm, cfg.csd_hamming3), csd(e_ct, h_mm, cfg.csd_hamming3)
        best = int(pm_src.loc[(mid, a), "best_channel"]) if (mid, a) in pm_src.index else -1
        if best < 0:
            run.warn(f"mouse {mid} region {a}: no best_channel in the source run")
        lag0 = half
        ptp_ev = e_ev.max(axis=1) - e_ev.min(axis=1)
        ptp_ct = e_ct.max(axis=1) - e_ct.min(axis=1)
        s0 = np.sign(e_ev[:, lag0])
        store[f"m{mid}"] = {"freq": f[keep], "psd": P[:, keep], "corr": C, "eta_event": e_ev, "eta_control": e_ct,
                            "csd_event": c_ev, "csd_control": c_ct, "mean_corr_by_dist": mean_by_dist, "partner_dist": partner_dist}
        rel = np.arange(nch) / (nch - 1)
        for ch in range(nch):
            rows_chan.append({"mouse": mid, "channel": ch, "rel_depth": rel[ch], **{f"log10_{k}_uV2": float(v[ch]) for k, v in bp.items()},
                              "eta_event_ptp_uV": float(ptp_ev[ch]), "eta_control_ptp_uV": float(ptp_ct[ch]), "eta_event_lag0_uV": float(e_ev[ch, lag0])})
        rows_mouse.append({"mouse": mid, "area": a, "n_channels": nch, "duration_s": ns / fs, "n_events_file": n_ev_all,
                           "n_events_used": len(ce), "n_control_used": len(cc), "best_channel": best,
                           "best_channel_rel_depth": best / (nch - 1) if best >= 0 else np.nan,
                           "corr_dist1": float(mean_by_dist[0]), "corr_dist5": float(mean_by_dist[min(4, dmax - 1)]),
                           "corr_dist10": float(mean_by_dist[-1]), "n_channels_partner_far": n_far, "corr_monotonic_d1_5": monotonic5,
                           "depth_order_flagged": flagged,
                           "eta_ptp_max_rel_depth": float(rel[np.nanargmax(ptp_ev)]) if np.isfinite(ptp_ev).any() else np.nan,
                           "eta_event_ptp_max_uV": float(np.nanmax(ptp_ev)), "eta_control_ptp_max_uV": float(np.nanmax(ptp_ct)),
                           "eta_lag0_sign_changes_across_depth": int(np.sum(np.diff(s0[s0 != 0]) != 0)),
                           "csd_event_absmax": float(np.nanmax(np.abs(c_ev))), "csd_control_absmax": float(np.nanmax(np.abs(c_ct))),
                           **{f"{k}_top_minus_bottom_log10": float(np.mean(v[-5:]) - np.mean(v[:5])) for k, v in bp.items()}})
        del X
        print(f"mouse {mid} done ({nch} ch, {len(ce)} events)", flush=True)
    pm = pd.DataFrame(rows_mouse).sort_values("mouse")
    pc = pd.DataFrame(rows_chan).sort_values(["mouse", "channel"])
    run.table(pm, "per_mouse.csv")
    run.table(pc, "per_channel.csv")
    t = np.arange(-half, half + 1) / fs
    for k, d in store.items():
        np.savez_compressed(run.dir / f"laminar_{k}.npz", t=t, **d)
    ck.finish()
    summary = {"n_mice": int(len(pm)), "n_depth_order_flagged": int(pm["depth_order_flagged"].sum()),
               "flagged_mice": pm.loc[pm["depth_order_flagged"], "mouse"].tolist(),
               "median_channels": float(pm["n_channels"].median())}
    for col in [c for c in pm.columns if c.endswith("_top_minus_bottom_log10")] + ["eta_event_ptp_max_uV", "eta_control_ptp_max_uV", "best_channel_rel_depth", "eta_ptp_max_rel_depth"]:
        summary[col] = {"median": float(pm[col].median()), "min": float(pm[col].min()), "max": float(pm[col].max())}
    print(summary, flush=True)
    run.finish(summary=summary)


if __name__ == "__main__":
    main(dict(arg.split("=", 1) for arg in sys.argv[1:]) if len(sys.argv) > 1 else None)
