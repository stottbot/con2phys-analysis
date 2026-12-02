"""Per-mouse inventory of the extracted .npy data, checked against the dataset description (the study website).

Read-only on the data. Writes one new timestamped run folder under
D:/analysis/con2phys/working/phase1_inventory/ with:
  inventory_mouse.csv   one row per mouse
  inventory_area.csv    one row per mouse x area
  trial_checks.csv      per-mouse trial-table checks
  receipt.json          config, versions, git hash, every warning, site-claim checks
Every failed check is a warning recorded in the receipt and printed; nothing is silently skipped.

Claims checked (as stated in the dataset description):
  18 mice; 1449 units in total; >=5 units per area; LFP >=20 channels per area (site also says 10);
  recording length 55 to 101 min; LFP sampled at 500 Hz; Variable C has levels 1 to 3.
"""
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_paths as P  # noqa: E402

# ---- config: every choice exposed ------------------------------------------------------------
FMT = "py"
N_MICE_EXPECTED = 18
N_UNITS_EXPECTED = 1449
MIN_UNITS_PER_AREA = 5
LFP_MIN_CHANNELS_STRICT = 20   # site summary
LFP_MIN_CHANNELS_LOOSE = 10    # site LFP section
LFP_FS = 500.0
DURATION_RANGE_MIN = (55.0, 101.0)
AREAS = (1, 2, 3)
SPIKE_TIME_TOL_S = 1.0         # spikes/trials may exceed LFP duration by this much before a warning
# ----------------------------------------------------------------------------------------------

warnings = []


def warn(mouse, msg):
    w = f"mouse {mouse}: {msg}"
    warnings.append(w)
    print("WARNING:", w, flush=True)


def git_hash(repo):
    try:
        return subprocess.run(["git", "-c", "safe.directory=*", "-C", repo, "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
    except Exception as e:
        return f"unavailable: {e}"


def inspect_mouse(m):
    d = P.mouse_data_dir(m, FMT)
    row = {"mouse": m}
    arow = []
    trow = {"mouse": m}

    ba = np.load(d / "brain_area.npy", allow_pickle=True)  # the dataset's pickled dict
    ba = ba.item() if ba.dtype == object and ba.shape == () else ba
    cid, area = np.asarray(ba["cluster_id"]), np.asarray(ba["brain_area"])
    cl = np.load(d / "clusters.npy")
    sp = np.load(d / "spikes.npy")
    wf = np.load(d / "waveforms.npy", mmap_mode="r")
    lfp = {a: np.load(d / f"lfp_{a}.npy", mmap_mode="r") for a in AREAS}

    row["n_units"] = int(len(cid))
    row["n_spikes"] = int(sp.size)
    row["spike_min_s"], row["spike_max_s"] = float(sp.min()), float(sp.max())
    row["spikes_sorted"] = bool(np.all(np.diff(sp) >= 0))
    row["spikes_len_eq_clusters_len"] = bool(sp.size == cl.size)
    row["clusters_subset_of_brain_area_ids"] = bool(set(np.unique(cl)) <= set(cid.tolist()))
    row["brain_area_ids_all_have_spikes"] = bool(set(cid.tolist()) <= set(np.unique(cl).tolist()))
    row["waveform_shape"] = "x".join(map(str, wf.shape))
    row["waveform_rows_eq_units"] = bool(wf.shape[0] == len(cid))
    row["waveform_all_finite"] = bool(np.isfinite(np.asarray(wf)).all())
    row["area_labels"] = ",".join(map(str, sorted(set(area.tolist()))))

    n_samp = {a: lfp[a].shape[1] for a in AREAS}
    row["lfp_samples_equal_across_areas"] = bool(len(set(n_samp.values())) == 1)
    dur_s = min(n_samp.values()) / LFP_FS
    row["lfp_duration_s"] = dur_s
    row["lfp_duration_min"] = dur_s / 60
    row["lfp_dtype"] = str(lfp[1].dtype)
    if not row["spikes_sorted"]:
        warn(m, "spike times not sorted")
    if not row["clusters_subset_of_brain_area_ids"]:
        warn(m, "clusters.npy has cluster ids missing from brain_area")
    if not row["waveform_rows_eq_units"]:
        warn(m, f"waveform rows {wf.shape[0]} != units {len(cid)}")
    if not row["lfp_samples_equal_across_areas"]:
        warn(m, f"LFP sample counts differ across areas: {n_samp}")
    if not (DURATION_RANGE_MIN[0] <= row["lfp_duration_min"] <= DURATION_RANGE_MIN[1]):
        warn(m, f"LFP duration {row['lfp_duration_min']:.1f} min outside site range {DURATION_RANGE_MIN}")
    if row["spike_max_s"] > dur_s + SPIKE_TIME_TOL_S:
        warn(m, f"last spike {row['spike_max_s']:.1f} s beyond LFP duration {dur_s:.1f} s")
    if row["spike_min_s"] < 0:
        warn(m, "negative spike time")

    for a in AREAS:
        nu = int((area == a).sum())
        nch = int(lfp[a].shape[0])
        spk_a = int(np.isin(cl, cid[area == a]).sum())
        arow.append({"mouse": m, "area": a, "n_units": nu, "n_spikes": spk_a, "lfp_channels": nch,
                     "mean_rate_hz_lfp_duration": (spk_a / max(nu, 1)) / dur_s})
        if nu < MIN_UNITS_PER_AREA:
            warn(m, f"area {a} has {nu} units (< {MIN_UNITS_PER_AREA})")
        if nch < LFP_MIN_CHANNELS_LOOSE:
            warn(m, f"area {a} has {nch} LFP channels (< {LFP_MIN_CHANNELS_LOOSE})")
        elif nch < LFP_MIN_CHANNELS_STRICT:
            warn(m, f"area {a} has {nch} LFP channels (< {LFP_MIN_CHANNELS_STRICT}; site summary says >=20, LFP section says >=10)")

    tr = pd.read_csv(d / "trial_data.csv")
    tcols = ["trial_start", "stim_start", "outcome", "trial_end"]
    missing = [c for c in tcols + ["variable_A", "variable_B", "variable_C"] if c not in tr.columns]
    if missing:
        warn(m, f"trial table missing columns {missing}")
        return row, arow, trow
    trow["n_trials"] = len(tr)
    trow["n_nan"] = int(tr[tcols + ["variable_A", "variable_B", "variable_C"]].isna().sum().sum())
    for c in tcols:
        trow[f"{c}_min"], trow[f"{c}_max"] = float(tr[c].min()), float(tr[c].max())
    order_pairs = [("trial_start", "stim_start"), ("stim_start", "outcome"), ("outcome", "trial_end")]
    for a, b in order_pairs:
        trow[f"n_rows_{a}_gt_{b}"] = int((tr[a] > tr[b]).sum())
    nxt = (tr["trial_start"].shift(-1) < tr["trial_end"]).iloc[:-1]
    trow["n_overlap_with_next_trial"] = int(nxt.sum())
    trow["n_trial_start_not_increasing"] = int((tr["trial_start"].diff().dropna() <= 0).sum())
    trow["n_rows_any_time_beyond_lfp"] = int((tr[tcols].max(axis=1) > dur_s + SPIKE_TIME_TOL_S).sum())
    trow["n_rows_any_time_negative"] = int((tr[tcols].min(axis=1) < 0).sum())
    trow["trial_span_frac_of_recording"] = float((tr["trial_end"].max() - tr["trial_start"].min()) / dur_s)
    for seg, (a, b) in zip(("pre_stim", "stim_to_outcome", "outcome_to_end"), order_pairs):
        s = (tr[b] - tr[a])
        trow[f"{seg}_dur_median_s"] = float(s.median())
        trow[f"{seg}_dur_min_s"], trow[f"{seg}_dur_max_s"] = float(s.min()), float(s.max())
    for v in ("variable_A", "variable_B", "variable_C"):
        vc = tr[v].value_counts(dropna=False).sort_index()
        trow[f"{v}_levels"] = json.dumps({str(k): int(n) for k, n in vc.items()})
    if trow["n_nan"]:
        warn(m, f"trial table has {trow['n_nan']} NaN cells")
    for a, b in order_pairs:
        if trow[f"n_rows_{a}_gt_{b}"]:
            warn(m, f"{trow[f'n_rows_{a}_gt_{b}']} trials with {a} > {b}")
    if trow["n_overlap_with_next_trial"]:
        warn(m, f"{trow['n_overlap_with_next_trial']} trials end after the next trial starts")
    if trow["n_trial_start_not_increasing"]:
        warn(m, f"{trow['n_trial_start_not_increasing']} trials whose start is not after the previous start")
    if trow["n_rows_any_time_beyond_lfp"]:
        warn(m, f"{trow['n_rows_any_time_beyond_lfp']} trials with a time beyond the LFP duration")
    levels_c = sorted(tr["variable_C"].dropna().unique().tolist())
    if levels_c != [1, 2, 3]:
        warn(m, f"variable_C levels are {levels_c}, not the site's 1-3")
    return row, arow, trow


def main():
    run = P.make_run_dir("working", "phase1_inventory")
    print("run folder:", run, flush=True)
    rows, arows, trows = [], [], []
    for m in range(1, N_MICE_EXPECTED + 1):
        try:
            r, a, t = inspect_mouse(m)
        except Exception as e:  # never silent
            warn(m, f"FAILED to inspect: {type(e).__name__}: {e}")
            continue
        rows.append(r)
        arows += a
        trows.append(t)
        print(f"mouse {m}: units {r['n_units']}, spikes {r['n_spikes']}, LFP {r['lfp_duration_min']:.1f} min, "
              f"trials {t.get('n_trials')}", flush=True)
    mdf, adf, tdf = pd.DataFrame(rows), pd.DataFrame(arows), pd.DataFrame(trows)
    mdf.to_csv(run / "inventory_mouse.csv", index=False)
    adf.to_csv(run / "inventory_area.csv", index=False)
    tdf.to_csv(run / "trial_checks.csv", index=False)

    site = {
        "n_mice_found": int(len(mdf)), "n_mice_expected": N_MICE_EXPECTED,
        "total_units_found": int(mdf["n_units"].sum()), "total_units_expected": N_UNITS_EXPECTED,
        "duration_min_range_found": [float(mdf["lfp_duration_min"].min()), float(mdf["lfp_duration_min"].max())],
        "duration_min_range_site": list(DURATION_RANGE_MIN),
        "min_lfp_channels_found": int(adf["lfp_channels"].min()),
    }
    if site["n_mice_found"] != N_MICE_EXPECTED:
        warn("ALL", f"found {site['n_mice_found']} mice, site says {N_MICE_EXPECTED}")
    if site["total_units_found"] != N_UNITS_EXPECTED:
        warn("ALL", f"total units {site['total_units_found']} != site's {N_UNITS_EXPECTED}")
    receipt = {"script": "phase1_inventory.py", "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
               "code_git_hash": git_hash("D:/code/Github_repositories/con2phys-code"),
               "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
               "config": {k: v for k, v in globals().items() if k.isupper() and not k.startswith("_")},
               "site_claim_checks": site, "n_warnings": len(warnings), "warnings": warnings}
    (run / "receipt.json").write_text(json.dumps(receipt, indent=2, default=str))
    print("site checks:", json.dumps(site))
    print("warnings:", len(warnings), "| receipt:", run / "receipt.json")


if __name__ == "__main__":
    main()
