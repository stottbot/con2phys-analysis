"""Load one mouse into a common structure (Python, .npy set). Read-only on the data.

Time base: every time is in seconds on the clock of the spike file and the trial table (they agree with each other in all 18 mice;
phase2_alignment test A). LFP sample i is at time i / 500 s on the LFP clock, which equals the spike clock in 17 of 18 mice. In mouse 2
the LFP clock runs about 6.5 s behind the spikes (phase2_alignment test B). The offset is reported here and never applied silently:
lfp_offset_s carries it and callers decide (default policy in each script: exclude mouse 2 from analyses that need spike-to-LFP or trial-to-LFP alignment).
"""
import json
from dataclasses import dataclass, field
from typing import Dict

import numpy as np
import pandas as pd

import con2phys_paths as P

LFP_FS = 500.0
AREAS = (1, 2, 3)
TRIAL_TIMES = ["trial_start", "stim_start", "outcome", "trial_end"]
# Measured LFP-vs-spike offset (s, positive = LFP events occur later than spike events). Source:
# D:/analysis/con2phys/working/phase2_alignment/20260929_090830/test_b_spikes_vs_lfp.csv (areas 1,2,3: 6.5, 6.7, 6.5).
KNOWN_LFP_OFFSET_S = {2: 6.5}
MAX_PLAUSIBLE_SEGMENT_S = 100.0


@dataclass
class Mouse:
    mouse: int
    duration_s: float                       # LFP samples / 500 Hz (the recording length used for all rates)
    units: pd.DataFrame                     # cluster_id, area, n_spikes, rate_hz (n_spikes / duration_s)
    spikes: Dict[int, np.ndarray]           # cluster_id -> sorted spike times (s)
    waveforms: np.ndarray                   # [n_units x 128], row order = units
    lfp: Dict[int, np.ndarray]              # area -> memmap [channels x samples] (float64)
    trials: pd.DataFrame                    # complete, correctly ordered trials only
    trials_raw_n: int
    trial_exclusions: Dict[str, int]
    lfp_offset_s: float
    warnings: list = field(default_factory=list)

    def area_units(self, area):
        return self.units.loc[self.units.area == area, "cluster_id"].to_numpy()

    def area_spikes(self, area):
        ids = self.area_units(area)
        return np.sort(np.concatenate([self.spikes[i] for i in ids])) if len(ids) else np.array([])


def load_mouse(m, fmt="py"):
    if fmt != "py":
        raise NotImplementedError(f"load_mouse reads the .npy set only (fmt='py'); fmt={fmt!r} is not supported")
    d = P.mouse_data_dir(m, fmt)
    w = []
    ba = np.load(d / "brain_area.npy", allow_pickle=True).item()  # the dataset's pickled dict
    cid, area = np.asarray(ba["cluster_id"]), np.asarray(ba["brain_area"])
    cl = np.load(d / "clusters.npy")
    sp = np.load(d / "spikes.npy")
    wf = np.load(d / "waveforms.npy")
    lfp = {a: np.load(d / f"lfp_{a}.npy", mmap_mode="r") for a in AREAS}
    n_samp = {a: lfp[a].shape[1] for a in AREAS}
    if len(set(n_samp.values())) != 1:
        w.append(f"LFP sample counts differ across areas {n_samp}; using the minimum")
    dur = min(n_samp.values()) / LFP_FS

    order = np.argsort(cl, kind="stable")             # stable: keeps time order within a cluster
    cl_s, sp_s = cl[order], sp[order]
    ids, starts = np.unique(cl_s, return_index=True)
    groups = np.split(sp_s, starts[1:])
    spikes = {int(i): g for i, g in zip(ids, groups)}
    missing = [int(c) for c in cid if int(c) not in spikes]
    if missing:
        w.append(f"{len(missing)} units in brain_area have no spikes")
        for c in missing:
            spikes[c] = np.array([])
    units = pd.DataFrame({"cluster_id": cid.astype(int), "area": area.astype(int)})
    inside = [int(((spikes[int(c)] >= 0) & (spikes[int(c)] < dur)).sum()) for c in units.cluster_id]
    units["n_spikes_all"] = [len(spikes[int(c)]) for c in units.cluster_id]
    units["n_spikes"] = inside
    units["n_spikes_outside_window"] = units.n_spikes_all - units.n_spikes
    units["rate_hz"] = units.n_spikes / dur
    if int(units.n_spikes_outside_window.sum()):
        w.append(f"{int(units.n_spikes_outside_window.sum())} spikes lie outside the recording window [0, {dur:.1f} s) and are excluded from rates")
    units["waveform_row"] = np.arange(len(units))

    tr = pd.read_csv(d / "trial_data.csv")
    tr["raw_row"] = np.arange(len(tr))
    n0 = len(tr)
    ok = tr[TRIAL_TIMES].notna().all(axis=1)
    n_nan = int((~ok).sum())
    ordered = (tr["trial_start"] <= tr["stim_start"]) & (tr["stim_start"] <= tr["outcome"]) & (tr["outcome"] <= tr["trial_end"])
    n_order = int((ok & ~ordered).sum())
    with np.errstate(invalid="ignore"):
        too_long = ((tr["stim_start"] - tr["trial_start"] > MAX_PLAUSIBLE_SEGMENT_S) | (tr["outcome"] - tr["stim_start"] > MAX_PLAUSIBLE_SEGMENT_S)
                    | (tr["trial_end"] - tr["outcome"] > MAX_PLAUSIBLE_SEGMENT_S))
    n_long = int((ok & ordered & too_long).sum())
    tr = tr[ok & ordered & ~too_long].reset_index(drop=True)
    excl = {"nan_times": n_nan, "times_out_of_order": n_order, "implausible_segment_over_100s": n_long}
    if n_nan or n_order or n_long:
        w.append(f"trial exclusions: {excl} of {n0}")
    return Mouse(mouse=m, duration_s=dur, units=units, spikes=spikes, waveforms=wf, lfp=lfp, trials=tr,
                 trials_raw_n=n0, trial_exclusions=excl, lfp_offset_s=KNOWN_LFP_OFFSET_S.get(m, 0.0), warnings=w)


def all_mice(fmt="py", mice=None):
    for m in (mice or range(1, 19)):
        yield load_mouse(m, fmt)
