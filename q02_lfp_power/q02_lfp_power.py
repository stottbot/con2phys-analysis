"""Q2: which region has the highest broadband (1-100 Hz) LFP power over the entire recording?

Three power methods are computed and reported side by side: Welch per channel (M1), median channel first then spectrum (M2), and band-pass
plus Hilbert power (M3). The reference is the raw external reference; bipolar (adjacent-channel) power is a sensitivity analysis.
Dead channels (zero or non-finite variance) are excluded and counted; the primary measure has no epoch masking. A segment-level artefact
rejection (segment flagged when its log10 band power exceeds the median by more than 5 scaled MADs) is a sensitivity analysis.
The script reports estimates and confidence intervals and does not pick one method.
Units: the LFP amplitude unit is not stated in the data set, so power is in (data units)^2 and shown as log10.
Second path: a hand-written Welch (numpy FFT segment loop) on a channel subset, compared with the scipy result.
Writes per_mouse.csv, channel_power.csv, segment_flags.csv, channel_psd_0_250Hz.npz, groups_*.csv, paired_*.csv and figures into the run folder.
"""
import dataclasses
import sys

import numpy as np
import pandas as pd
from scipy import integrate, signal

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_checkpoint as CK  # noqa: E402
import con2phys_io as IO  # noqa: E402
import con2phys_lfp as LF  # noqa: E402
import con2phys_results as R  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Q02Config(StrictConfig):
    fmt: str = "py"
    fs: float = 500.0
    nperseg_s: float = 2.0
    overlap_frac: float = 0.5
    band_lo_hz: float = 1.0
    band_hi_hz: float = 100.0
    bandpass_order: int = 4
    artefact_mad_k: float = 5.0       # segment flagged if area-median log10 band power > median + k * 1.4826 * MAD (sensitivity only)
    manual_check_mouse: int = 1
    manual_check_channel_step: int = 5
    n_boot: int = 10000
    seed: int = 0
    mice: str = ""                      # comma list for testing
    mains_notch: bool = True
    run_suffix: str = ""


def seg_band_power(x, cfg):
    nper = int(cfg.nperseg_s * cfg.fs)
    f, t, S = signal.spectrogram(x, fs=cfg.fs, window="hann", nperseg=nper, noverlap=int(nper * cfg.overlap_frac),
                                 detrend="constant", scaling="density", mode="psd")
    m = (f >= cfg.band_lo_hz) & (f <= cfg.band_hi_hz)
    return integrate.trapezoid(S[m], f[m], axis=0)          # band power per Welch segment


def welch_manual_band_power(x, cfg):
    """Second path: Hann-windowed segments with constant detrend, density scaling, mean over segments, trapezoid over the band."""
    nper = int(cfg.nperseg_s * cfg.fs)
    hop = nper - int(nper * cfg.overlap_frac)
    w = np.hanning(nper + 1)[:-1]                            # periodic Hann, as scipy's get_window(fftbins=True)
    scale = 1.0 / (cfg.fs * (w ** 2).sum())
    acc, n = 0.0, 0
    for s in range(0, len(x) - nper + 1, hop):
        seg = x[s:s + nper] - x[s:s + nper].mean()
        p = np.abs(np.fft.rfft(seg * w)) ** 2 * scale
        p[1:(-1 if nper % 2 == 0 else None)] *= 2
        acc = acc + p
        n += 1
    psd = acc / n
    f = np.fft.rfftfreq(nper, 1 / cfg.fs)
    m = (f >= cfg.band_lo_hz) & (f <= cfg.band_hi_hz)
    return float(integrate.trapezoid(psd[m], f[m]))


def area_measures(lfp, cfg, run, mouse, area):
    n_ch = lfp.shape[0]
    x_all = np.asarray(lfp, dtype=np.float64)
    bad = [c for c in range(n_ch) if not np.isfinite(x_all[c]).all() or x_all[c].std() == 0]
    if bad:
        run.warn(f"mouse {mouse} area {area}: dead/non-finite channels excluded: {bad}")
    good = [c for c in range(n_ch) if c not in bad]
    bp = np.array([seg_band_power(x_all[c], cfg) for c in good])          # [channels x segments]
    m1_ch = bp.mean(axis=1)
    # segment-level artefact flags from the area-median log10 band power
    lp = np.median(np.log10(bp), axis=0)
    med = np.median(lp)
    mad = 1.4826 * np.median(np.abs(lp - med))
    flag = lp > med + cfg.artefact_mad_k * mad
    m1_masked_ch = bp[:, ~flag].mean(axis=1) if (~flag).any() else np.full(len(good), np.nan)
    # M2: median channel first, then spectrum
    m2 = float(seg_band_power(np.median(x_all[good], axis=0), cfg).mean())
    # M3: band-pass 1-100 Hz then Hilbert power per channel
    sos = signal.butter(cfg.bandpass_order, [cfg.band_lo_hz, cfg.band_hi_hz], btype="bandpass", fs=cfg.fs, output="sos")
    m3_ch = np.array([np.mean(np.abs(signal.hilbert(signal.sosfiltfilt(sos, x_all[c] - x_all[c].mean()))) ** 2) / 2.0 for c in good])
    # bipolar sensitivity: adjacent good channels are contiguous within an area
    pairs = [(a, b) for a, b in zip(good[:-1], good[1:]) if b == a + 1]
    m1_bip_ch = np.array([seg_band_power(x_all[b] - x_all[a], cfg).mean() for a, b in pairs]) if pairs else np.array([])
    nfast = min(x_all.shape[1], int(300 * cfg.fs))
    adj_r = float(np.mean([np.corrcoef(x_all[a][:nfast], x_all[b][:nfast])[0, 1] for a, b in pairs])) if pairs else np.nan
    if np.isfinite(adj_r) and adj_r < 0.5:
        run.warn(f"mouse {mouse} area {area}: index-adjacent channels correlate only {adj_r:.2f} on average; bipolar re-reference (sensitivity) is not a local re-reference here")
    out = {"n_channels": n_ch, "n_bad_channels": len(bad), "n_segments": bp.shape[1], "frac_segments_flagged": float(flag.mean()),
           "frac_segments_low_power": float((lp < med - cfg.artefact_mad_k * mad).mean()),
           "m1_welch_log10": float(np.mean(np.log10(m1_ch))), "m1_welch_linear_mean": float(m1_ch.mean()),
           "m2_median_channel_first_log10": float(np.log10(m2)),
           "m3_hilbert_log10": float(np.mean(np.log10(m3_ch))),
           "m1_bipolar_log10": float(np.mean(np.log10(m1_bip_ch))) if len(m1_bip_ch) else np.nan,
           "m1_bipolar_n_pairs": len(pairs), "bipolar_adjacent_mean_r": adj_r,
           "m1_artefact_segments_removed_log10": float(np.mean(np.log10(m1_masked_ch))) if np.isfinite(m1_masked_ch).all() else np.nan}
    return out, x_all, good, m1_ch, lp, flag


def main(cfg_dict=None):
    cfg = Q02Config.from_dict(cfg_dict)
    run = R.Run("working", "q02_lfp_power" + cfg.run_suffix, "q02_lfp_power.py", cfg.to_dict(),
                notes="Broadband LFP power per region; three power methods computed and reported side by side.")
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else None
    ck = CK.Checkpoint(run, cfg.to_dict(), "q02_lfp_power.py", mice)
    rows, chan_rows, seg_rows = ck.list(), ck.list(), ck.list()
    psd_store = ck.dict()
    st = ck.state(check={})
    for m in ck.mice(IO.all_mice, cfg.fmt):
        LF.use_notched(m, cfg.mains_notch)
        for w in m.warnings:
            run.warn(f"mouse {m.mouse}: {w}")
        if m.lfp_offset_s:
            run.extra.setdefault("mouse_with_lfp_offset_note", []).append(
                f"mouse {m.mouse}: LFP offset {m.lfp_offset_s} s from spikes; irrelevant for whole-recording LFP power, kept in Q2")
        for a in IO.AREAS:
            out, x_all, good, m1_ch, seg_lp, seg_flag = area_measures(m.lfp[a], cfg, run, m.mouse, a)
            rows.append({"mouse": m.mouse, "group": a, **out})
            for c, p_ in zip(good, m1_ch):
                chan_rows.append((m.mouse, a, int(c), float(p_), float(np.log10(p_))))
            nper_ = int(cfg.nperseg_s * cfg.fs)
            hop_ = nper_ - int(nper_ * cfg.overlap_frac)
            for k_, (lp_, fl_) in enumerate(zip(seg_lp, seg_flag)):
                seg_rows.append((m.mouse, a, k_, (nper_ / 2 + k_ * hop_) / cfg.fs, float(lp_), bool(fl_)))
            f_, P_ = signal.welch(x_all[good], fs=cfg.fs, nperseg=nper_, noverlap=int(nper_ * cfg.overlap_frac), detrend="constant", axis=1)
            keep_ = f_ <= 250
            psd_store[f"m{m.mouse}_a{a}_freq"] = f_[keep_]
            psd_store[f"m{m.mouse}_a{a}_channels"] = np.asarray(good)
            psd_store[f"m{m.mouse}_a{a}_psd"] = P_[:, keep_]
            if m.mouse == cfg.manual_check_mouse and a == 1:
                chans = good[::cfg.manual_check_channel_step]
                man = np.array([welch_manual_band_power(x_all[c], cfg) for c in chans])
                sc = m1_ch[[good.index(c) for c in chans]]
                st["check"] = {"mouse": m.mouse, "area": a, "channels": chans, "max_rel_diff_manual_vs_scipy": float(np.max(np.abs(man - sc) / sc))}
                print("second path:", st["check"], flush=True)
        print(f"mouse {m.mouse} done", flush=True)
    pm = pd.DataFrame(rows)
    run.table(pm, "per_mouse.csv")
    run.table(pd.DataFrame(chan_rows, columns=["mouse", "area", "channel", "welch_band_power", "welch_band_power_log10"]), "channel_power.csv")
    run.table(pd.DataFrame(seg_rows, columns=["mouse", "area", "segment", "time_s", "log10_area_median_band_power", "flagged_artefact"]), "segment_flags.csv")
    np.savez_compressed(run.dir / "channel_psd_0_250Hz.npz", **psd_store)          # per channel PSD (welch, same settings) up to 250 Hz, per mouse and area
    measures = {"m1_welch_log10": "log10 broadband power, Welch per channel (mean over channels)",
                "m2_median_channel_first_log10": "log10 broadband power, median channel first then spectrum",
                "m3_hilbert_log10": "log10 broadband power, band-pass + Hilbert power (mean over channels)",
                "m1_bipolar_log10": "log10 broadband power, Welch on bipolar (adjacent-channel) signals",
                "m1_artefact_segments_removed_log10": "log10 broadband power, Welch after removing flagged artefact segments"}
    summary = {}
    for col, label in measures.items():
        gt = R.group_table(pm, col, n_boot=cfg.n_boot, seed=cfg.seed)
        pt = R.paired_table(pm, col, n_boot=cfg.n_boot, seed=cfg.seed)
        run.table(gt, f"groups_{col}.csv")
        run.table(pt, f"paired_{col}.csv")
        R.dots_figure(pm, col, "log10 power ((data units)^2)", f"Q2 {label}", str(run.dir / f"fig_{col}"), footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
        summary[col] = gt.round(4).to_dict(orient="records")
    ck.finish()
    run.finish(second_path_check=st["check"], summary=summary)


if __name__ == "__main__":
    main()
