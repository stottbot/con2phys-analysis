"""FieldTrip check of the Q5 wPLI, step 1 of 3: export the exact signals and kept windows that q05_lfp_wpli.py used.

Why: the Q5 wPLI (q05_lfp_wpli.py) is hand-written Python (scipy STFT). This checks it against FieldTrip (MATLAB, release 20251218) on the same data.
Step 1 (this file): per mouse, rebuild the three cleaned region signals exactly as q05_lfp_wpli.py does (its own functions are imported, the file is not changed:
mains notch via con2phys_lfp.use_notched, channel rule clean_signal, STFT, artifact-window rule robust_z), and save to .mat:
  sig (3 x n), starts0 (0-based first sample of each KEPT window), good (mask over all windows), fs, nper, freq (<= 100 Hz),
  wpli_ours (3 pairs x nfreq, periodic Hann = q05 exactly), wpli_symhann (same, FieldTrip's symmetric Hann taper, diagnostic),
  wpli2_debiased_ours / _symhann (Vinck 2011 debiased squared wPLI from the same cross-spectra).
It also checks that this re-export reproduces the saved full run (wpli_spectra.csv, per_mouse.csv) and prints the largest difference.
Step 2: fieldtrip_wpli_check_ft.m. Step 3: fieldtrip_wpli_check_compare.py. Raw data are only read.
Run: python fieldtrip_wpli_check_export.py [mice, default 18,11,3] [q05 run folder]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import savemat

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_io as IO  # noqa: E402
import con2phys_lfp as LF  # noqa: E402
import q05_lfp_wpli as Q  # noqa: E402

RUN = Path("D:/analysis/con2phys/working/q05_lfp_wpli/20261201_183455")
OUT_ROOT = Path("D:/analysis/con2phys/working/fieldtrip_wpli_check")


def debiased_wpli2(Sxy):
    """Vinck et al. 2011 debiased squared wPLI, per frequency, over windows (axis 1); same formula as FieldTrip ft_connectivity_wpli (debias)."""
    im = Sxy.imag
    s = im.sum(1)
    sa = np.abs(im).sum(1)
    sq = (im ** 2).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (s ** 2 - sq) / (sa ** 2 - sq)


def main():
    mice = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [18, 11, 3]
    run = Path(sys.argv[2]) if len(sys.argv) > 2 else RUN
    cfg = json.loads((run / "receipt.json").read_text())["config"]
    assert cfg["mains_notch"] and cfg["win_s"] == 2.0, cfg
    out = OUT_ROOT / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    print("export folder:", out, flush=True)
    spec = pd.read_csv(run / "wpli_spectra.csv")
    pm = pd.read_csv(run / "per_mouse.csv")
    bands = {kv.split("=")[0]: tuple(float(v) for v in kv.split("=")[1].split("-")) for kv in cfg["bands"].split(",")}
    fs = IO.LFP_FS
    nper, nover = int(cfg["win_s"] * fs), int(cfg["win_s"] * fs) // 2
    sym = signal.windows.hann(nper + 2, sym=True)[1:-1]      # FieldTrip/MATLAB hanning(n): 0.5*(1-cos(2*pi*k/(n+1))), k=1..n
    rep = []
    for m in IO.all_mice(cfg["fmt"], mice):
        LF.use_notched(m, cfg["mains_notch"])
        print(f"mouse {m.mouse}: " + " | ".join(w for w in m.warnings if "LFP" in w), flush=True)
        sig, nkeep = {}, {}
        for a in IO.AREAS:
            sig[a], _, nkeep[a] = Q.clean_signal(m.lfp[a], fs, cfg["chan_mad_z"])
        n = min(len(s) for s in sig.values())
        Z, Zs, logp = {}, {}, {}
        for a in IO.AREAS:
            f, _, Z[a] = signal.stft(sig[a][:n], fs=fs, window="hann", nperseg=nper, noverlap=nover, detrend="constant", boundary=None, padded=False)
            _, _, Zs[a] = signal.stft(sig[a][:n], fs=fs, window=sym, nperseg=nper, noverlap=nover, detrend="constant", boundary=None, padded=False)
            b = (f >= 1) & (f <= 100)
            logp[a] = np.log10((np.abs(Z[a][b]) ** 2).sum(axis=0))
        bad = np.zeros(Z[1].shape[1], dtype=bool)
        for a in IO.AREAS:
            bad |= Q.robust_z(logp[a]) > cfg["win_mad_z"]
        good = ~bad
        starts0 = np.arange(good.size)[good] * (nper - nover)
        keepf = f <= 100
        d = {"fs": fs, "nper": float(nper), "mouse": float(m.mouse), "sig": np.vstack([sig[a][:n] for a in IO.AREAS]),
             "starts0": starts0.astype(float), "good": good.astype(float), "freq": f[keepf], "pairs": np.array(Q.PAIRS, dtype=float),
             "nkeep": np.array([nkeep[a] for a in IO.AREAS], dtype=float)}
        W, Ws, D, Ds = [], [], [], []
        for (i, j) in Q.PAIRS:
            Sxy = (Z[i] * np.conj(Z[j]))[:, good]
            Sxs = (Zs[i] * np.conj(Zs[j]))[:, good]
            W.append(Q.wpli_from(Sxy)[keepf])
            Ws.append(Q.wpli_from(Sxs)[keepf])
            D.append(debiased_wpli2(Sxy)[keepf])
            Ds.append(debiased_wpli2(Sxs)[keepf])
            # reproduction check against the saved full run
            sv = spec[(spec.mouse == m.mouse) & (spec.pair == f"{i}-{j}")].sort_values("freq_hz")
            assert np.allclose(sv.freq_hz.to_numpy(), f[keepf]), "frequency grid differs from saved run"
            dspec = float(np.nanmax(np.abs(sv.wpli.to_numpy() - W[-1])))
            r = pm[(pm.mouse == m.mouse) & (pm.group == f"{i}-{j}")].iloc[0]
            dband = max(abs(float(np.nanmean(Q.wpli_from(Sxy)[(f >= lo) & (f <= hi)])) - r[f"wpli_{bn}"]) for bn, (lo, hi) in bands.items())
            rep.append({"mouse": m.mouse, "pair": f"{i}-{j}", "n_windows": int(good.sum()), "n_windows_saved": int(r.n_windows),
                        "max_abs_diff_vs_saved_spectrum": dspec, "max_abs_diff_vs_saved_bands": dband})
        d.update(wpli_ours=np.vstack(W), wpli_symhann=np.vstack(Ws), wpli2_debiased_ours=np.vstack(D), wpli2_debiased_symhann=np.vstack(Ds))
        savemat(out / f"mouse_{m.mouse:02d}.mat", d, do_compression=False)
        print(f"mouse {m.mouse}: n {n} samples, {good.size} windows, {int(good.sum())} kept, channels kept {[nkeep[a] for a in IO.AREAS]}, saved", flush=True)
    R = pd.DataFrame(rep)
    R.to_csv(out / "export_reproduction_check.csv", index=False)
    print(R.to_string(index=False))
    (out / "export_config.json").write_text(json.dumps({"q05_run": str(run), "config": cfg, "mice": mice, "written": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    print("done", out)


if __name__ == "__main__":
    main()
