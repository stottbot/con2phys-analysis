"""Unit exclusions for sensitivity runs (duplicate units and a minimum spike count). The default runs exclude nothing.

drop_units config value in a question script:
    ''        no units dropped (the default)
    'latest'  drop_list.csv of the newest complete find_duplicate_units.py run
    <path>    a specific drop_list.csv (columns mouse, cluster_id, ...)
Dropped units are removed from the loaded Mouse's unit table, so every later step (area_units, match_units, rates, waveforms by
waveform_row) sees only the kept units. Every drop is counted and warned into the run's receipt; nothing is dropped silently.
"""
import glob
import os

import pandas as pd

DUP_ROOT = "D:/analysis/con2phys/working/duplicate_units"


def load_drop_list(spec, run):
    """DataFrame of units to drop, or None. Records the list used in the receipt (run.extra)."""
    if not spec:
        return None
    if spec == "latest":
        cands = sorted(p for p in glob.glob(f"{DUP_ROOT}/2*/drop_list.csv") if os.path.exists(os.path.join(os.path.dirname(p), "receipt.json")))
        if not cands:
            raise FileNotFoundError("drop_units='latest' but no complete find_duplicate_units.py run exists")
        path = cands[-1]
    else:
        path = spec
    D = pd.read_csv(path)
    run.extra["drop_units_list"] = path.replace("\\", "/")
    run.extra["drop_units_n_listed"] = int(len(D))
    run.extra.setdefault("drop_units_dropped_by_mouse", {})
    run.warn(f"SENSITIVITY: {len(D)} units listed for removal from {path} (duplicate units)")
    return D


def apply_min_spikes(m, min_spikes, run):
    """remove units of mouse m with fewer than min_spikes spikes inside the recording window (m.units.n_spikes), in place.
    min_spikes = 0 removes nothing (the default). Every removal is counted into the receipt; nothing is dropped silently."""
    if not min_spikes:
        return 0
    low = m.units.n_spikes < min_spikes
    n = int(low.sum())
    m.units = m.units[~low].reset_index(drop=True)
    run.extra.setdefault("min_spikes_removed_by_mouse", {})[str(m.mouse)] = n
    run.extra["min_spikes"] = int(min_spikes)
    if n:
        run.warn(f"mouse {m.mouse}: {n} units with fewer than {min_spikes} spikes removed (min_spikes)")
    return n


def apply_drop_list(m, D, run):
    """remove the listed units of mouse m from m.units (in place). Returns the number removed."""
    if D is None:
        return 0
    ids = set(D.loc[D.mouse == m.mouse, "cluster_id"].astype(int))
    if not ids:
        return 0
    present = m.units.cluster_id.astype(int).isin(ids)
    n = int(present.sum())
    if n != len(ids):
        run.warn(f"mouse {m.mouse}: drop list names {len(ids)} units but {n} are in the unit table")
    m.units = m.units[~present].reset_index(drop=True)
    run.extra["drop_units_dropped_by_mouse"][str(m.mouse)] = n
    return n
