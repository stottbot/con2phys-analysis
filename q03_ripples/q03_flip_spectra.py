"""Q3 follow-up: is there a narrow 100-250 Hz peak at the Q3 detector's events on channels of Region 3 chosen by the depth profile of the event-triggered LFP?

In most mice the event-triggered LFP of Region 3 changes sign across depth at a similar depth (positive deflection deep, negative above). A ripple-band
event could be largest near that depth, so this script compares, per mouse, four Region 3 channels:
  detector    = the primary Q3 detector's own channel (best_channel, band 100-200 Hz, threshold 3 SD, of the primary q03_ripples run)
  flip        = the channel at the midpoint between the depth of the largest positive and the largest negative event-triggered deflection
                (flip_summary.csv of the laminar figure run; depth = channel index * 20 um, index 0 = deepest), rounded
  max_negative= the channel at the depth of the largest negative deflection
  superficial = the top channel of the region (highest index)
For each: NO re-referencing (unlike the detector, no median subtraction), the channel's mean removed; event-triggered spectrum of 200 ms Hann windows
centred on events, over the same events shifted by a random 5-60 s (20 copies; q03_event_checks.window_spectrum and its control scheme).
log10(event / control) per frequency, 0-250 Hz (5 Hz bins).
Summaries per mouse and channel: mean log10 ratio in 140-200, 100-140 and 20-80 Hz (inclusive edges); frequency of the largest ratio in 100-245 Hz;
narrowness = mean(140-200) - mean(ratios in 100-130 and 210-245). Across mice: R.group_table (mean, 95% percentile bootstrap over mice), per channel and
for the paired difference flip minus detector.
LFP: the mains-notched copy (con2phys_lfp.use_notched) where its cache is finished; otherwise the released LFP, with a warning and a per-mouse column.
Mouse 2 is noisy (weak event-triggered LFP, 5 sign changes): kept, flagged in a column.
"""
import dataclasses
import sys

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_io as IO  # noqa: E402
import con2phys_lfp as LF  # noqa: E402
import con2phys_results as R  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402
from q03_event_checks import window_spectrum  # noqa: E402

CHAN_TYPES = ("detector", "flip", "max_negative", "superficial")


@dataclasses.dataclass(frozen=True)
class FlipSpecConfig(StrictConfig):
    fmt: str = "py"
    source_run: str = "D:/analysis/con2phys/working/q03_ripples/20261018_143448"
    flip_csv: str = "D:/analysis/con2phys/working/figure_iteration_q03_laminar/20261201_170040/flip_summary.csv"
    region: int = 3
    band: str = "100-200"
    thr: float = 3.0
    um_per_channel: float = 20.0
    shift_lo_s: float = 5.0
    shift_hi_s: float = 60.0
    n_shift: int = 20
    spec_win_s: float = 0.2
    use_notched: bool = True
    noisy_mice: str = "2"
    n_boot: int = 10000
    seed: int = 0
    mice: str = ""
    run_suffix: str = ""


def band_mean(ratio, freqs, lo, hi):
    sel = (freqs >= lo) & (freqs <= hi)
    return float(np.mean(ratio[sel]))


def summarise(ratio, freqs):
    if ratio is None:
        return dict(r_140_200=np.nan, r_100_140=np.nan, r_20_80=np.nan, peak_hz_100_245=np.nan, narrowness=np.nan)
    pk = (freqs >= 100) & (freqs <= 245)
    flank = ((freqs >= 100) & (freqs <= 130)) | ((freqs >= 210) & (freqs <= 245))
    r_mid = band_mean(ratio, freqs, 140, 200)
    return dict(r_140_200=r_mid, r_100_140=band_mean(ratio, freqs, 100, 140), r_20_80=band_mean(ratio, freqs, 20, 80),
                peak_hz_100_245=float(freqs[pk][np.argmax(ratio[pk])]), narrowness=r_mid - float(np.mean(ratio[flank])))


def main(cfg_dict=None):
    cfg = FlipSpecConfig.from_dict(cfg_dict)
    fs = IO.LFP_FS
    a = cfg.region
    run = R.Run("working", "q03_flip_spectra" + cfg.run_suffix, "q03_flip_spectra.py", cfg.to_dict(),
                notes="Event/control spectra of the Q3 detector's events on four Region 3 channels: detector, sign-change depth, max negative, top channel.")
    ev_all = np.load(cfg.source_run + "/event_times_primary.npz")
    pm_src = pd.read_csv(cfg.source_run + "/per_mouse_all.csv")
    pm_src = pm_src[(pm_src["band"] == cfg.band) & (np.isclose(pm_src["thr"], cfg.thr))].set_index(["mouse", "group"])
    flip = pd.read_csv(cfg.flip_csv).set_index("mouse")
    noisy = {int(x) for x in cfg.noisy_mice.split(",") if x}
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else None
    n_spec = int(round(cfg.spec_win_s * fs))
    freqs = np.fft.rfftfreq(n_spec, 1 / fs)
    rows, spec_store = [], {}
    for m in IO.all_mice(cfg.fmt, mice):
        rng = np.random.default_rng([cfg.seed, m.mouse])
        lfp_source = "released"
        if cfg.use_notched:
            try:
                n_warn = len(m.warnings)
                LF.use_notched(m)
                msg = " ".join(m.warnings[n_warn:])
                lfp_source = "notched" if "notch applied" in msg else "released (no mains line found)"
            except FileNotFoundError as e:
                run.warn(f"mouse {m.mouse}: notched LFP cache not finished, released LFP used ({e})")
        lf = m.lfp[a]
        nch, nsamp = lf.shape
        ev = np.asarray(ev_all[f"m{m.mouse}_a{a}"], dtype=float)            # seconds on the LFP clock
        n_ev = len(ev)
        shifts = rng.uniform(cfg.shift_lo_s, cfg.shift_hi_s, (cfg.n_shift, n_ev)) * rng.choice([-1, 1], (cfg.n_shift, n_ev))
        ctrl = (ev[None, :] + shifts).ravel()
        ev_s, ct_s = np.round(ev * fs).astype(int), np.round(ctrl * fs).astype(int)
        if m.mouse not in flip.index:
            run.warn(f"mouse {m.mouse}: not in flip_summary.csv; flip and max_negative channels skipped")
            ch_pos = ch_neg = ch_flip = None
        else:
            d_pos, d_neg = float(flip.loc[m.mouse, "depth_of_max_positive_um"]), float(flip.loc[m.mouse, "depth_of_max_negative_um"])
            ch_pos, ch_neg = int(round(d_pos / cfg.um_per_channel)), int(round(d_neg / cfg.um_per_channel))
            ch_flip = int(round((d_pos + d_neg) / 2 / cfg.um_per_channel))
        chans = {"detector": int(pm_src.loc[(m.mouse, a), "best_channel"]), "flip": ch_flip, "max_negative": ch_neg, "superficial": nch - 1}
        for ct, ch in chans.items():
            if ch is not None and not (0 <= ch < nch):
                run.warn(f"mouse {m.mouse}: {ct} channel {ch} outside 0..{nch - 1}; skipped")
                chans[ct] = None
        for ct, ch in chans.items():
            ratio, n1, n2 = None, 0, 0
            if ch is not None:
                x = np.asarray(lf[ch], dtype=float)
                x = x - x.mean()                                             # channel mean removed; no re-referencing
                s_ev, n1 = window_spectrum(x, ev_s, n_spec)
                s_ct, n2 = window_spectrum(x, ct_s, n_spec)
                if s_ev is not None and s_ct is not None:
                    ratio = np.log10(s_ev / s_ct)
                    spec_store[f"m{m.mouse}_{ct}"] = ratio
            rows.append({"mouse": m.mouse, "chan_type": ct, "channel": ch, "depth_um": ch * cfg.um_per_channel if ch is not None else np.nan,
                         "n_channels": nch, "max_positive_channel": ch_pos, "max_negative_channel": ch_neg, "n_events": n_ev,
                         "n_event_windows": n1, "n_control_windows": n2, "lfp_source": lfp_source, "noisy_flag": m.mouse in noisy,
                         **summarise(ratio, freqs)})
        print(f"mouse {m.mouse} done ({lfp_source}; channels {chans})", flush=True)
    pm = pd.DataFrame(rows)
    # paired difference flip minus detector, per mouse
    w = pm.pivot_table(index="mouse", columns="chan_type", values=["r_140_200", "r_100_140", "r_20_80", "peak_hz_100_245", "narrowness"], dropna=False)
    diff_rows = []
    for mo in w.index:
        d = {"mouse": mo, "chan_type": "flip_minus_detector"}
        for col in ("r_140_200", "r_100_140", "r_20_80", "peak_hz_100_245", "narrowness"):
            try:
                d[col] = float(w.loc[mo, (col, "flip")] - w.loc[mo, (col, "detector")])
            except KeyError:
                d[col] = np.nan
        diff_rows.append(d)
    long = pd.concat([pm, pd.DataFrame(diff_rows)], ignore_index=True)
    run.table(pm, "per_mouse.csv")
    run.table(pd.DataFrame(diff_rows), "per_mouse_flip_minus_detector.csv")
    np.savez_compressed(run.dir / "event_over_control_spectrum.npz", freq=freqs, **spec_store)
    summary = {}
    for col in ("r_140_200", "r_100_140", "r_20_80", "peak_hz_100_245", "narrowness"):
        gt = R.group_table(long, col, group="chan_type", n_boot=cfg.n_boot, seed=cfg.seed)
        run.table(gt, f"groups_{col}.csv")
        summary[col] = gt[["group", "n_mice", "estimate", "lo", "hi"]].round(4).to_dict(orient="records")
        print(col, gt[["group", "n_mice", "estimate", "lo", "hi"]].round(3).to_dict(orient="records"), flush=True)
    summary["lfp_source_per_mouse"] = pm.drop_duplicates("mouse").set_index("mouse")["lfp_source"].to_dict()
    run.finish(summary=summary)


if __name__ == "__main__":
    import json
    main(json.loads(sys.argv[1]) if len(sys.argv) > 1 else None)
