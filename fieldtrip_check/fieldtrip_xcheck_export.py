"""FieldTrip cross-check for Q5/Q6, step 1 of 3: export the exact LFP signals that the Python Q5/Q6 analysis used.

Why: Q5/Q6 were computed with hand-written Python (scipy STFT cross-spectra; time-domain bivariate Granger). A FieldTrip (MATLAB) cross-check of the
same quantities on the same data tests this. Step 1 (this file): write, per mouse, the per-area LFP signal exactly as q05_q06_connectivity.py builds it
(median across at most max_channels evenly spaced channels) and the indices
of the random 2 s Granger windows (same rng stream), to a .mat file. Step 2: fieldtrip_xcheck_q5q6.m (MATLAB, FieldTrip 20251218) recomputes coherence, imaginary coherence, wPLI, PSI and Granger with FieldTrip. Step 3: compare_fieldtrip_q5q6.py reads both and reports.
Nothing here changes any saved result; it only reads the raw data (read-only) and writes into D:/analysis/con2phys/working/fieldtrip_xcheck/<stamp>/.
"""
import dataclasses
import sys
import time

import numpy as np
from scipy.io import savemat

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_io as IO  # noqa: E402
import con2phys_paths as P  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402


@dataclasses.dataclass(frozen=True)
class XConfig(StrictConfig):
    fmt: str = "py"
    mice: str = ""                 # comma list; '' = all 18
    max_channels: int = 12         # must equal the Q5/Q6 primary (QConnConfig.max_channels)
    win_s: float = 2.0             # must equal QConnConfig.win_s
    max_windows: int = 150         # must equal QConnConfig.max_windows
    seed: int = 0                  # must equal QConnConfig.seed


def main(cfg_dict=None):
    cfg = XConfig.from_dict(cfg_dict)
    fs = IO.LFP_FS
    nper = int(cfg.win_s * fs)
    out = P.make_run_dir("working", "fieldtrip_xcheck")
    print("export folder:", out, flush=True)
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else None
    for m in IO.all_mice(cfg.fmt, mice):
        rng = np.random.default_rng([cfg.seed, m.mouse])          # the same per-mouse stream as q05_q06_connectivity.py
        sig = {}
        for a in IO.AREAS:
            nch = m.lfp[a].shape[0]
            chans = np.unique(np.linspace(0, nch - 1, min(cfg.max_channels, nch)).round().astype(int))
            sig[a] = np.median(np.asarray(m.lfp[a][chans], dtype=float), axis=0)
        n_lfp = min(len(s) for s in sig.values())
        nwin_all = n_lfp // nper
        widx = np.sort(rng.choice(nwin_all, min(cfg.max_windows, nwin_all), replace=False))     # same draw as the Q5/Q6 primary Granger windows
        d = {"fs": float(fs), "nper": nper, "n_lfp": n_lfp, "widx0": widx.astype(float), "mouse": m.mouse}
        for a in IO.AREAS:
            d[f"sig{a}"] = sig[a][:n_lfp]
        savemat(out / f"mouse_{m.mouse:02d}.mat", d, do_compression=False)
        print(f"mouse {m.mouse}: n_lfp {n_lfp}, {len(widx)} Granger windows, saved", flush=True)
    (out / "export_config.txt").write_text(f"{cfg}\nwritten {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    print("done", out)
    return out


if __name__ == "__main__":
    main()
