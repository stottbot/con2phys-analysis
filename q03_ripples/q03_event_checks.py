"""Q3 checks on the detected ripple-band events.

Are the events the primary Q3 detector found (band 100-200 Hz, threshold 3 SD; saved in event_times_primary.npz of the primary run) real network events
or filtered noise? Three checks, in the style of the van der Meer lab ripple methods and the Liu et al. 2022 consensus statement:
  1. MULTI-UNIT COINCIDENCE: spikes of all units of the same region in a +-25 ms window around each event, against the same count around control times
     (each event shifted by a random 5 to 60 s, n_shift copies). Ratio above 1 = more spiking at events. Peri-event histogram (+-500 ms, 10 ms bins) saved too.
     CAVEAT: spike waveforms leak into the 100-200 Hz LFP, so a ratio above 1 does not prove a ripple; a ratio near 1 argues against one.
  2. EVENT-TRIGGERED SPECTRUM: power spectrum of 200 ms windows of the detection channel (median across the region's analysed channels subtracted, as in the detector)
     centred on events, divided by the spectrum of the control windows. A ripple predicts a NARROW peak inside 110-180 Hz; noise predicts a broad plateau across
     the detector band. CAVEAT: events were selected for 100-200 Hz power, so some rise inside that band is guaranteed; the shape is what is read.
  3. EVENT RATE BY TRIAL STATE: event rate (per minute) inside trials (trial_start to trial_end) and between trials (trial_end to the next trial_start), and per
     trial segment. Ripples are usually reported in quiet pauses, so a ripple predicts a higher rate between trials.
Mouse 2: its LFP clock runs 6.5 s after the spike clock (IO.KNOWN_LFP_OFFSET_S); event times are moved onto the spike/trial clock for checks 1 and 3 and this is logged.
Channel choice repeats the primary script exactly (at most 12 evenly spaced channels, the saved best_channel of the primary band and threshold).
Mouse-level summaries: R.group_table (percentile bootstrap over mice). Nothing here changes the primary Q3 outputs.
"""
import dataclasses
import sys

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_io as IO  # noqa: E402
import con2phys_results as R  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402


@dataclasses.dataclass(frozen=True)
class CheckConfig(StrictConfig):
    fmt: str = "py"
    source_run: str = "D:/analysis/con2phys/working/q03_ripples/20261018_143448"
    band: str = "100-200"
    thr: float = 3.0
    max_channels: int = 12
    mua_half_win_s: float = 0.025
    peth_half_s: float = 0.5
    peth_bin_s: float = 0.01
    shift_lo_s: float = 5.0
    shift_hi_s: float = 60.0
    n_shift: int = 20
    spec_win_s: float = 0.2
    n_boot: int = 10000
    seed: int = 0
    mice: str = ""
    run_suffix: str = ""


def count_in_windows(spk, centres, half):
    """mean number of spikes in [c - half, c + half] over centres (spk sorted)."""
    if len(centres) == 0:
        return np.nan
    return float(np.mean(np.searchsorted(spk, centres + half) - np.searchsorted(spk, centres - half)))


def peth(spk, centres, half, bin_s):
    edges = np.arange(-half, half + bin_s / 2, bin_s)
    out = np.zeros(len(edges) - 1)
    for i in range(len(edges) - 1):
        out[i] = np.mean(np.searchsorted(spk, centres + edges[i + 1]) - np.searchsorted(spk, centres + edges[i])) if len(centres) else np.nan
    return edges, out / bin_s            # spikes per second (all units of the region together)


def window_spectrum(x, centres_samp, n):
    """mean power spectrum of Hann-windowed n-sample windows centred on the given samples (windows running off the ends are dropped)."""
    w = np.hanning(n)
    h = n // 2
    ok = centres_samp[(centres_samp - h >= 0) & (centres_samp - h + n <= len(x))]
    if len(ok) == 0:
        return None, 0
    acc = np.zeros(n // 2 + 1)
    for c in ok:
        seg = x[c - h:c - h + n]
        acc += np.abs(np.fft.rfft((seg - seg.mean()) * w)) ** 2
    return acc / len(ok), len(ok)


def main(cfg_dict=None):
    cfg = CheckConfig.from_dict(cfg_dict)
    fs = IO.LFP_FS
    run = R.Run("working", "q03_event_checks" + cfg.run_suffix, "q03_event_checks.py", cfg.to_dict(),
                notes="Checks on the primary Q3 detector's events: multi-unit coincidence, event-triggered spectrum, rate inside vs between trials.")
    ev_all = np.load(cfg.source_run + "/event_times_primary.npz")
    pm_src = pd.read_csv(cfg.source_run + "/per_mouse_all.csv")
    pm_src = pm_src[(pm_src["band"] == cfg.band) & (np.isclose(pm_src["thr"], cfg.thr))].set_index(["mouse", "group"])
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else None
    n_spec = int(round(cfg.spec_win_s * fs))
    freqs = np.fft.rfftfreq(n_spec, 1 / fs)
    rows, peth_store, spec_store = [], {}, {}
    for m in IO.all_mice(cfg.fmt, mice):
        rng = np.random.default_rng([cfg.seed, m.mouse])
        off = float(m.lfp_offset_s or 0.0)
        if off:
            run.warn(f"mouse {m.mouse}: LFP clock is {off} s after the spike clock; event times moved by -{off} s for the spiking and trial checks")
        tr = m.trials
        t0, t1 = tr["trial_start"].to_numpy(), tr["trial_end"].to_numpy()
        gap0, gap1 = t1[:-1], t0[1:]
        gok = gap1 > gap0
        gap0, gap1 = gap0[gok], gap1[gok]
        in_min, gap_min = float((t1 - t0).sum() / 60), float((gap1 - gap0).sum() / 60)
        for a in IO.AREAS:
            ev_lfp = np.asarray(ev_all[f"m{m.mouse}_a{a}"], dtype=float)           # seconds on the LFP clock
            ev = ev_lfp - off                                                      # spike / trial clock
            n_ev = len(ev)
            # ---- 1. multi-unit coincidence
            spk = m.area_spikes(a)
            shifts = rng.uniform(cfg.shift_lo_s, cfg.shift_hi_s, (cfg.n_shift, n_ev)) * rng.choice([-1, 1], (cfg.n_shift, n_ev))
            ctrl = (ev[None, :] + shifts).ravel()
            ctrl = ctrl[(ctrl > cfg.peth_half_s) & (ctrl < m.duration_s - cfg.peth_half_s)]
            c_ev, c_ct = count_in_windows(spk, ev, cfg.mua_half_win_s), count_in_windows(spk, ctrl, cfg.mua_half_win_s)
            edges, p_ev = peth(spk, ev, cfg.peth_half_s, cfg.peth_bin_s)
            _, p_ct = peth(spk, ctrl, cfg.peth_half_s, cfg.peth_bin_s)
            peth_store[f"m{m.mouse}_a{a}_event"], peth_store[f"m{m.mouse}_a{a}_control"] = p_ev, p_ct
            # ---- 2. event-triggered spectrum on the detection channel (same channel subset and common-signal subtraction as the detector)
            lf = m.lfp[a]
            nch = lf.shape[0]
            chans = np.unique(np.linspace(0, nch - 1, min(cfg.max_channels, nch)).round().astype(int))
            best = int(pm_src.loc[(m.mouse, a), "best_channel"])
            if best not in chans:
                run.warn(f"mouse {m.mouse} area {a}: saved best_channel {best} is not in the recomputed channel subset; spectrum check skipped")
                s_ev = s_ct = None
            else:
                X = np.asarray(lf[chans], dtype=float)
                x = X[list(chans).index(best)] - np.median(X, axis=0)
                del X
                s_ev, n1 = window_spectrum(x, np.round(ev_lfp * fs).astype(int), n_spec)
                s_ct, n2 = window_spectrum(x, np.round((ctrl + off) * fs).astype(int), n_spec)
            if s_ev is not None and s_ct is not None:
                ratio = np.log10(s_ev / s_ct)
                spec_store[f"m{m.mouse}_a{a}_log10_ratio"] = ratio
                band = (freqs >= 100) & (freqs <= 200)
                peak_f = float(freqs[band][np.argmax(ratio[band])])
                # width of the rise: fraction of the 100-200 Hz bins whose ratio is at least half of the in-band maximum (near 1 = plateau, small = narrow peak)
                frac_half = float(np.mean(ratio[band] >= 0.5 * ratio[band].max()))
                r_in, r_lo = float(ratio[band].mean()), float(ratio[(freqs >= 20) & (freqs <= 80)].mean())
            else:
                peak_f = frac_half = r_in = r_lo = np.nan
            # ---- 3. event rate by trial state
            n_in = int(sum(np.searchsorted(ev, t1) - np.searchsorted(ev, t0)))
            n_gap = int(sum(np.searchsorted(ev, gap1) - np.searchsorted(ev, gap0)))
            seg = {}
            for name, s0, s1 in (("pre_stim", "trial_start", "stim_start"), ("stim_to_outcome", "stim_start", "outcome"), ("post_outcome", "outcome", "trial_end")):
                a0, a1 = tr[s0].to_numpy(), tr[s1].to_numpy()
                dur = float((a1 - a0).sum() / 60)
                seg[f"rate_{name}_per_min"] = float(sum(np.searchsorted(ev, a1) - np.searchsorted(ev, a0)) / dur) if dur > 0 else np.nan
            rows.append({"mouse": m.mouse, "group": a, "n_events": n_ev, "n_units": int(len(m.area_units(a))),
                         "mua_spikes_at_events": c_ev, "mua_spikes_at_control": c_ct, "mua_ratio_event_over_control": c_ev / c_ct if c_ct else np.nan,
                         "spec_peak_hz_in_band": peak_f, "spec_frac_band_above_half_max": frac_half,
                         "spec_log10_ratio_100_200": r_in, "spec_log10_ratio_20_80": r_lo,
                         "minutes_in_trials": in_min, "minutes_between_trials": gap_min,
                         "rate_in_trials_per_min": n_in / in_min if in_min > 0 else np.nan,
                         "rate_between_trials_per_min": n_gap / gap_min if gap_min > 0 else np.nan,
                         "rate_between_minus_in": (n_gap / gap_min - n_in / in_min) if (gap_min > 0 and in_min > 0) else np.nan, **seg})
        print(f"mouse {m.mouse} done", flush=True)
    pm = pd.DataFrame(rows)
    run.table(pm, "per_mouse.csv")
    np.savez_compressed(run.dir / "peth_spikes_per_s.npz", edges=edges, **peth_store)
    np.savez_compressed(run.dir / "event_over_control_spectrum.npz", freq=freqs, **spec_store)
    summary = {}
    for col in ("mua_ratio_event_over_control", "spec_peak_hz_in_band", "spec_frac_band_above_half_max", "spec_log10_ratio_100_200", "spec_log10_ratio_20_80",
                "rate_in_trials_per_min", "rate_between_trials_per_min", "rate_between_minus_in"):
        gt = R.group_table(pm, col, n_boot=cfg.n_boot, seed=cfg.seed)
        run.table(gt, f"groups_{col}.csv")
        summary[col] = gt[["group", "estimate", "lo", "hi"]].round(4).to_dict(orient="records")
        print(col, gt[["group", "estimate", "lo", "hi"]].round(3).to_dict(orient="records"), flush=True)
    run.finish(summary=summary)


if __name__ == "__main__":
    main()
