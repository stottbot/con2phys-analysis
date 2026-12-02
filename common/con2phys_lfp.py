"""Mains line-noise removal for the LFP analyses.

The mains frequency differs between mice (50 Hz in some, 60 Hz in others, none visible in a few), so it is found per mouse from the data, never from any label:
  score(f0) = the larger of the spectral peak at f0 and at 2*f0, where peak = mean log10 PSD at that frequency minus the median over the flanks 2 to 5 Hz away,
  taken as the maximum over the three regions (spectra: the per-channel Welch PSDs saved by the Q2 run). mains = 50 or 60, whichever scores higher,
  if that score exceeds DETECT_THR (0.08 log10 units); otherwise the mouse is left unfiltered and that is said in the receipt.
Filter: scipy iirnotch at f0 and every harmonic below 245 Hz (50: 50, 100, 150, 200; 60: 60, 120, 180, 240), Q = 30, applied forwards and backwards (zero phase)
to every channel over the whole recording. The filtered LFP is written ONCE to a cache outside the raw data (float64, same shape as the original), and
`use_notched(m)` swaps a loaded Mouse's LFP for the cached arrays. No silent fallback: a missing cache raises.

Build the cache:   python con2phys_lfp.py            (skips mice already done; each mouse is written to .tmp files and renamed)
In a question script:   LF.use_notched(m, cfg.mains_notch)   right after the mouse is loaded (it appends a line to m.warnings, which the scripts copy to the receipt).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable

VERSION = "v1"
CACHE = Path("D:/analysis/con2phys/working") / f"lfp_notched_{VERSION}"
Q2_PSD = Path("D:/analysis/con2phys/working/q02_lfp_power/20261018_133904/channel_psd_0_250Hz.npz")
DETECT_THR = 0.08
NOTCH_Q = 30.0
MAX_HARMONIC_HZ = 245.0
AREAS = (1, 2, 3)


def harmonics(f0):
    return [f0 * k for k in range(1, 10) if f0 * k < MAX_HARMONIC_HZ]


def detect_mains():
    """One row per mouse: peak scores at 50/100 and 60/120 Hz and the chosen mains frequency (0 = none found)."""
    z = np.load(Q2_PSD)
    rows = []
    for mo in range(1, 19):
        pk = {}
        for f0 in (50.0, 100.0, 60.0, 120.0):
            vals = []
            for a in AREAS:
                f, P = z[f"m{mo}_a{a}_freq"], np.log10(z[f"m{mo}_a{a}_psd"]).mean(axis=0)
                fl = (np.abs(f - f0) >= 2) & (np.abs(f - f0) <= 5)
                vals.append(float(P[np.argmin(np.abs(f - f0))] - np.median(P[fl])))
            pk[f0] = max(vals)
        s50, s60 = max(pk[50.0], pk[100.0]), max(pk[60.0], pk[120.0])
        mains = 0 if max(s50, s60) <= DETECT_THR else (50 if s50 > s60 else 60)
        rows.append({"mouse": mo, "peak_50": pk[50.0], "peak_100": pk[100.0], "peak_60": pk[60.0], "peak_120": pk[120.0], "score_50": s50, "score_60": s60,
                     "mains_hz": mains, "notched_hz": ",".join(f"{h:g}" for h in harmonics(mains)) if mains else ""})
    return pd.DataFrame(rows)


def mains_table():
    p = CACHE / "mains_table.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing: build the notched LFP cache first (python con2phys_lfp.py)")
    return pd.read_csv(p).set_index("mouse")


def use_notched(m, on=True):
    """Swap m.lfp for the cached mains-notched arrays (in place) and record what was done in m.warnings. on=False leaves the LFP as released and says so."""
    if not on:
        m.warnings.append("LFP: mains notch OFF (config mains_notch=False); LFP as released")
        return m
    row = mains_table().loc[m.mouse]
    if int(row["mains_hz"]) == 0:
        m.warnings.append(f"LFP: no mains line found (scores 50 Hz {row['score_50']:.2f}, 60 Hz {row['score_60']:.2f}, threshold {DETECT_THR}); LFP as released")
        return m
    d = CACHE / f"mouse_{m.mouse:02d}"
    if not (d / "done.json").exists():
        raise FileNotFoundError(f"notched LFP cache for mouse {m.mouse} is missing or unfinished ({d}); run python con2phys_lfp.py")
    for a in AREAS:
        x = np.load(d / f"lfp_{a}.npy", mmap_mode="r")
        if x.shape != m.lfp[a].shape:
            raise ValueError(f"mouse {m.mouse} area {a}: cached shape {x.shape} != released shape {m.lfp[a].shape}")
        m.lfp[a] = x
    m.warnings.append(f"LFP: mains notch applied at {row['notched_hz']} Hz (mains {int(row['mains_hz'])} Hz found from the data; iirnotch Q={NOTCH_Q:g}, zero phase; cache {CACHE.name})")
    return m


def build():
    from scipy import signal

    import con2phys_io as IO
    import con2phys_paths as P
    P.assert_not_in_raw(CACHE) if hasattr(P, "assert_not_in_raw") else None
    CACHE.mkdir(parents=True, exist_ok=True)
    tab = detect_mains()
    tab.to_csv(CACHE / "mains_table.csv", index=False)
    print(tab[["mouse", "score_50", "score_60", "mains_hz", "notched_hz"]].round(2).to_string(index=False), flush=True)
    for _, r in tab.iterrows():
        mo, mains = int(r["mouse"]), int(r["mains_hz"])
        if mains == 0:
            print(f"mouse {mo}: no mains line, nothing cached", flush=True)
            continue
        d = CACHE / f"mouse_{mo:02d}"
        if (d / "done.json").exists():
            print(f"mouse {mo}: already done", flush=True)
            continue
        d.mkdir(exist_ok=True)
        m = IO.load_mouse(mo)
        filt = [signal.iirnotch(h, NOTCH_Q, IO.LFP_FS) for h in harmonics(mains)]
        for a in AREAS:
            src = m.lfp[a]
            tmp = d / f"lfp_{a}.tmp.npy"
            out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float64, shape=src.shape)
            for c in range(src.shape[0]):
                x = np.asarray(src[c], dtype=np.float64)
                for b, aa in filt:
                    x = signal.filtfilt(b, aa, x)
                out[c] = x
            out.flush()
            del out
            tmp.replace(d / f"lfp_{a}.npy")
        (d / "done.json").write_text(json.dumps({"mouse": mo, "mains_hz": mains, "notched_hz": harmonics(mains), "q": NOTCH_Q, "version": VERSION,
                                                 "shapes": {str(a): list(m.lfp[a].shape) for a in AREAS}}), encoding="utf-8")
        print(f"mouse {mo}: notched at {harmonics(mains)} Hz", flush=True)
    print("#DONE", flush=True)


if __name__ == "__main__":
    build()
