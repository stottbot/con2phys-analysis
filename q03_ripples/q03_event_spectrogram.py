"""Q3: power over time and frequency around the ripple-band detector's events (a peri-event spectrogram).

Per mouse and region, on the detector's channel prepared exactly as the detector saw it (at most 12 evenly spaced channels,
the region's median across them subtracted, the saved best_channel of band 100-200 / threshold 3.0):
  sliding Hann windows of win_s (100 ms, so 10 Hz frequency resolution), step step_s (10 ms), centred from -half_s to +half_s around each event;
  mean power over events at each time and frequency, divided by the same at control times (each event shifted by a random 5-60 s, n_shift copies);
  stored as log10(event / control). Across mice: mean of the per-mouse log10 ratios. LFP as released.
Second path: at time 0 the spectrogram ratio is compared with the q03_event_checks event/control spectrum (200 ms windows) on the 100-130 Hz mean; printed.
Writes tables to working/q03_event_spectrogram/<stamp>/ and a figure (one panel per region, time x frequency, shared colour scale).
"""
import dataclasses
import datetime
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_figstyle as FS  # noqa: E402
import con2phys_io as IO  # noqa: E402
import con2phys_results as R  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402


@dataclasses.dataclass(frozen=True)
class SpecConfig(StrictConfig):
    source_run: str = "D:/analysis/con2phys/working/q03_ripples/20261018_143448"
    checks_run: str = "D:/analysis/con2phys/working/q03_event_checks/20261201_162433"
    band: str = "100-200"
    thr: float = 3.0
    max_channels: int = 12
    win_s: float = 0.1
    step_s: float = 0.01
    half_s: float = 0.5
    shift_lo_s: float = 5.0
    shift_hi_s: float = 60.0
    n_shift: int = 5
    seed: int = 0
    mice: str = ""
    run_suffix: str = ""


def mean_tf_power(x, centres, offsets, n, w):
    """mean over centres of |FFT|^2 of Hann windows of n samples centred at centre+offset, for each offset: returns [offsets x freqs]."""
    h = n // 2
    out = np.zeros((len(offsets), n // 2 + 1))
    ok = centres[(centres + offsets.min() - h >= 0) & (centres + offsets.max() - h + n <= len(x))]
    if len(ok) == 0:
        return None, 0
    for j, o in enumerate(offsets):
        idx = (ok + o - h)[:, None] + np.arange(n)[None, :]
        seg = x[idx]
        seg = seg - seg.mean(axis=1, keepdims=True)
        out[j] = (np.abs(np.fft.rfft(seg * w, axis=1)) ** 2).mean(axis=0)
    return out, len(ok)


def main(cfg_dict=None):
    cfg = SpecConfig.from_dict(cfg_dict)
    fs = IO.LFP_FS
    run = R.Run("working", "q03_event_spectrogram" + cfg.run_suffix, "q03_event_spectrogram.py", cfg.to_dict(),
                notes="Time-frequency power around the Q3 detector's events, divided by control times, on the detector's channel.")
    ev_all = np.load(cfg.source_run + "/event_times_primary.npz")
    pm_src = pd.read_csv(cfg.source_run + "/per_mouse_all.csv")
    pm_src = pm_src[(pm_src["band"] == cfg.band) & (np.isclose(pm_src["thr"], cfg.thr))].set_index(["mouse", "group"])
    n = int(round(cfg.win_s * fs))
    w = np.hanning(n)
    offsets = np.arange(-int(round(cfg.half_s * fs)), int(round(cfg.half_s * fs)) + 1, int(round(cfg.step_s * fs)))
    freqs = np.fft.rfftfreq(n, 1 / fs)
    store, rows = {}, []
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else None
    for m in IO.all_mice("py", mice):
        rng = np.random.default_rng([cfg.seed, m.mouse])
        for a in IO.AREAS:
            lf = m.lfp[a]
            chans = np.unique(np.linspace(0, lf.shape[0] - 1, min(cfg.max_channels, lf.shape[0])).round().astype(int))
            best = int(pm_src.loc[(m.mouse, a), "best_channel"])
            X = np.asarray(lf[chans], dtype=float)
            x = X[list(chans).index(best)] - np.median(X, axis=0)
            del X
            ev = np.round(np.asarray(ev_all[f"m{m.mouse}_a{a}"]) * fs).astype(int)
            sh = (rng.uniform(cfg.shift_lo_s, cfg.shift_hi_s, (cfg.n_shift, len(ev))) * rng.choice([-1, 1], (cfg.n_shift, len(ev))) * fs).astype(int)
            ctrl = (ev[None, :] + sh).ravel()
            pe, ne = mean_tf_power(x, ev, offsets, n, w)
            pc, nc = mean_tf_power(x, ctrl, offsets, n, w)
            if pe is None or pc is None:
                run.warn(f"mouse {m.mouse} region {a}: no usable events")
                continue
            r = np.log10(pe / pc)
            store[f"m{m.mouse}_a{a}"] = r
            j0 = int(np.argmin(np.abs(offsets)))
            b = (freqs >= 100) & (freqs <= 130)
            rows.append({"mouse": m.mouse, "group": a, "n_events_used": ne, "n_control_used": nc,
                         "log10_ratio_t0_100_130": float(r[j0, b].mean()), "log10_ratio_t0_20_80": float(r[j0, (freqs >= 20) & (freqs <= 80)].mean()),
                         "log10_ratio_t0_140_200": float(r[j0, (freqs >= 140) & (freqs <= 200)].mean())})
        print(f"mouse {m.mouse} done", flush=True)
    pm = pd.DataFrame(rows)
    run.table(pm, "per_mouse.csv")
    np.savez_compressed(run.dir / "event_spectrogram_log10_ratio.npz", freq=freqs, time_s=offsets / fs, **store)
    # second path: compare the t=0, 100-130 Hz value with the q03_event_checks spectrum (200 ms windows) per mouse and region
    zc = np.load(cfg.checks_run + "/event_over_control_spectrum.npz")
    fc = zc["freq"]
    cmp = []
    for _, rr in pm.iterrows():
        k = f"m{int(rr.mouse)}_a{int(rr.group)}_log10_ratio"
        if k in zc.files:
            cmp.append((rr.log10_ratio_t0_100_130, float(zc[k][(fc >= 100) & (fc <= 130)].mean())))
    cmp = np.array(cmp)
    corr = float(np.corrcoef(cmp[:, 0], cmp[:, 1])[0, 1]) if len(cmp) > 2 else np.nan
    print("second path: correlation over mouse-regions of the t=0 100-130 Hz ratio with the 200 ms event-check spectrum:", round(corr, 3), flush=True)
    # figure
    FS.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(26, 8.5), sharey=True)
    means = {a: np.mean([store[k] for k in store if k.endswith(f"_a{a}")], axis=0) for a in IO.AREAS}
    v = max(float(np.abs(mm).max()) for mm in means.values())
    tms = offsets / fs * 1000
    for ax, a in zip(axes, IO.AREAS):
        im = ax.imshow(means[a].T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-v, vmax=v,
                       extent=[tms[0], tms[-1], freqs[0], freqs[-1]])
        ax.axvline(0, color="#555555", lw=1, ls=":")
        for yy in (140, 200):
            ax.axhline(yy, color="#555555", lw=1, ls="--")
        ax.set_title(f"Region {a}")
        ax.set_xlabel("time from event (ms)")
    axes[0].set_ylabel("frequency (Hz)")
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("log10 power, events / control")
    out = run.dir
    prov = ["script: q03_event_spectrogram.py", f"made: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}", f"config: {cfg.to_dict()}",
            "mean over mice of per-mouse log10(event power / control power); 100 ms Hann windows, 10 ms steps; dashed lines at 140 and 200 Hz",
            f"second path correlation (t=0, 100-130 Hz vs 200 ms event-check spectrum): {corr}"]
    png = FS.save_figure(fig, out / "q03_event_spectrogram", prov)
    FS.write_live_page(png, FS.SCRATCHPAD_LIVE_DIR, [])
    run.finish(second_path_correlation=corr)
    print("PNG", png)


if __name__ == "__main__":
    main()
