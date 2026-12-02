"""Q5 support figure data: the three regions' power spectra, 1-100 Hz, on the same cleaned signals as q05_lfp_wpli.py.

Per mouse and region: the same region signal as the wPLI run (mean of the channels without outlier 1-100 Hz power, mains notched), 2 s Hann windows with
50% overlap, windows with outlier broadband power (either region, z > 5) left out as in the wPLI run; PSD = mean over kept windows of the one-sided power.
The figure scripts multiply the PSD by f^2 (normalisation by 1/f^2), as in Catanese, Carmichael and van der Meer 2016 (J Neurophysiol), so bands with extra
power stand out above the 1/f baseline. Writes one .npz per mouse (written atomically, resumable) and second_path.txt.
Second path: with no windows left out, the PSD must equal scipy.signal.welch on the same signal (the largest relative difference is printed and saved).
Run: python q05_psd.py
"""
import dataclasses
import sys
from pathlib import Path

import numpy as np
from scipy import signal

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_io as IO  # noqa: E402
import con2phys_lfp as LF  # noqa: E402
import con2phys_paths as P  # noqa: E402
import con2phys_throttle as TH  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402
from q05_lfp_wpli import clean_signal, robust_z  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Q05PsdConfig(StrictConfig):
    fmt: str = "py"
    mice: str = ""
    win_s: float = 2.0
    chan_mad_z: float = 3.0
    win_mad_z: float = 5.0
    mains_notch: bool = True
    run_suffix: str = ""


def main(cfg_dict=None):
    cfg = Q05PsdConfig.from_dict(cfg_dict)
    TH.lower_priority()
    fs = IO.LFP_FS
    nper, nover = int(cfg.win_s * fs), int(cfg.win_s * fs) // 2
    out = Path(P.make_run_dir("working", "q05_psd" + cfg.run_suffix))
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else list(range(1, 19))
    worst = 0.0
    for mo in mice:
        fn = out / f"mouse_{mo:02d}.npz"
        if fn.exists():
            continue
        m = next(IO.all_mice(cfg.fmt, [mo]))
        LF.use_notched(m, cfg.mains_notch)
        sig, nch, nkeep, Z = {}, {}, {}, {}
        for a in IO.AREAS:
            sig[a], nch[a], nkeep[a] = clean_signal(m.lfp[a], fs, cfg.chan_mad_z)
        n = min(len(s) for s in sig.values())
        logp = {}
        for a in IO.AREAS:
            f, _, Z[a] = signal.stft(sig[a][:n], fs=fs, window="hann", nperseg=nper, noverlap=nover, detrend="constant", boundary=None, padded=False, scaling="psd")
            b = (f >= 1) & (f <= 100)
            logp[a] = np.log10((np.abs(Z[a][b]) ** 2).sum(axis=0))
        bad = np.zeros(Z[1].shape[1], dtype=bool)
        for a in IO.AREAS:
            bad |= robust_z(logp[a]) > cfg.win_mad_z
        arrs = {"freq": f, "n_windows": np.array([(~bad).sum()]), "frac_left_out": np.array([bad.mean()])}
        for a in IO.AREAS:
            scale = np.full(len(f), 2.0)
            scale[0] = 1.0                       # one-sided: double all bins except DC (and Nyquist, outside 1-100 Hz)
            scale[-1] = 1.0
            psd_all = (np.abs(Z[a]) ** 2).mean(axis=1) * scale
            psd = (np.abs(Z[a][:, ~bad]) ** 2).mean(axis=1) * scale
            fw, pw = signal.welch(sig[a][:n], fs=fs, window="hann", nperseg=nper, noverlap=nover, detrend="constant", scaling="density")
            sel = (f >= 1) & (f <= 100)
            worst = max(worst, float(np.max(np.abs(psd_all[sel] / pw[sel] - 1))))      # second path: all windows vs scipy.signal.welch
            arrs[f"psd_region{a}"] = psd
            arrs[f"channels_kept_region{a}"] = np.array([nkeep[a]])
            arrs[f"channels_total_region{a}"] = np.array([nch[a]])
        tmp = out / f"mouse_{mo:02d}.tmp.npz"
        np.savez(tmp, **arrs)
        tmp.replace(fn)
        print(f"mouse {mo} done; worst relative difference vs welch so far {worst:.2e}", flush=True)
    (out / "second_path.txt").write_text(f"max relative difference between the all-windows PSD and scipy.signal.welch, 1-100 Hz, all mice run in this call: {worst:.3e}\n", encoding="utf-8")
    print("OUT", out)
    print("#DONE", f"worst relative difference vs welch {worst:.2e}")


if __name__ == "__main__":
    main()
