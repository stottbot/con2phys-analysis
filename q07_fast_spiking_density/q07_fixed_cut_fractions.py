"""Q7 exploration: narrow-unit fraction per region at fixed trough-to-peak cut-offs, mean over mice with a bootstrap 95% CI over mice.

Companion to q07_separating_plane.py. Reads the saved Q7 unit table; inverted (positive-going) units are left out and counted, as in the companion.
The script reports estimates and confidence intervals and does not pick an answer.
Run: python q07_fixed_cut_fractions.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_paths as P  # noqa: E402

SRC = Path("D:/analysis/con2phys/working/q07_fast_spiking_density/20261018_131747/unit_table.csv")
CUTS = [0.35, 0.40, 0.45]      # ms
N_BOOT, SEED = 10000, 0


def main():
    U = pd.read_csv(SRC)
    D = U[~U.inverted.astype(bool) & U.t2p_ms.notna()].copy()
    rng = np.random.default_rng(SEED)
    rows = []
    for cut in CUTS:
        W = D.assign(n=D.t2p_ms < cut).groupby(["mouse", "area"]).n.mean().unstack()
        assert W.shape == (18, 3) and W.notna().all().all(), W.shape
        top = W.idxmax(axis=1)
        for reg in W.columns:
            v = W[reg].to_numpy()
            boot = v[rng.integers(0, 18, size=(N_BOOT, 18))].mean(1)
            rows.append({"cut_ms": cut, "region": reg, "n_units": int((D.area == reg).sum()), "frac_narrow_pooled": float((D[D.area == reg].t2p_ms < cut).mean()),
                         "frac_narrow_mouse_mean": float(v.mean()), "ci_lo": float(np.percentile(boot, 2.5)), "ci_hi": float(np.percentile(boot, 97.5)),
                         "n_mice_highest": int((top == reg).sum())})
    T = pd.DataFrame(rows)
    out = P.make_run_dir("working", "q07_fixed_cut_fractions")
    T.to_csv(out / "narrow_fraction_by_cut_and_region.csv", index=False)
    print("OUT", out, "| units used", len(D), "of", len(U), "| inverted left out", int(U.inverted.astype(bool).sum()))
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
