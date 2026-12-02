"""Q1: which region has the lowest firing rate over the entire recording?

Rate per unit = spikes / recording duration (LFP samples / 500 Hz). All units are used as given; exclusions (low-rate floor,
minimum spike count, drop list) appear only as sensitivity analyses. Per mouse and region, five averages over units are computed
(arithmetic mean, geometric mean, median, arithmetic mean without units below a rate floor, arithmetic mean with the last spike time
as the duration) and each gets a mouse-level bootstrap mean with 95% CI. The script reports estimates and confidence intervals and
does not pick one average. A unit-level bootstrap (units treated as independent) is saved beside the mouse-level result.
Second path: rates recomputed from the raw arrays with np.bincount (no shared grouping code) and compared with the main path.
Writes per_mouse.csv, per_unit_rates.csv, groups_*.csv, paired_*.csv, sensitivity_pooled_units_bootstrap.csv and figures into the run folder.
"""
import dataclasses
import sys

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_io as IO  # noqa: E402
import con2phys_paths as P  # noqa: E402
import con2phys_results as R  # noqa: E402
import con2phys_units as UN  # noqa: E402
import con2phys_stats as S  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Q01Config(StrictConfig):
    fmt: str = "py"
    n_boot: int = 10000
    seed: int = 0
    low_rate_floor_hz: float = 0.1
    areas: str = "1,2,3"
    run_suffix: str = ""
    min_spikes: int = 0
    drop_units: str = ""


def unit_rates_second_path(m):
    """Second path: unit rates via np.bincount on the raw cluster ids (does not use Mouse.spikes)."""
    d = P.mouse_data_dir(m.mouse, "py")
    cl = np.load(d / "clusters.npy")
    sp = np.load(d / "spikes.npy")
    inside = (sp >= 0) & (sp < m.duration_s)
    ba = np.load(d / "brain_area.npy", allow_pickle=True).item()
    cid = np.asarray(ba["cluster_id"])
    lookup = np.full(int(cid.max()) + 1, -1, dtype=int)
    lookup[cid.astype(int)] = np.arange(len(cid))
    per_unit = np.bincount(lookup[cl[inside].astype(int)], minlength=len(cid)).astype(float)
    return per_unit / m.duration_s, cid


def main(cfg_dict=None):
    cfg = Q01Config.from_dict(cfg_dict)
    if cfg.fmt != "py":
        raise NotImplementedError("q01 second path reads the .npy files only; fmt='mat' is not supported")
    run = R.Run("working", "q01_firing_rate" + cfg.run_suffix, "q01_firing_rate.py", cfg.to_dict(),
                notes="Firing rate per region over the whole recording; five averages reported side by side.")
    rows, unit_rows, mismatches = [], [], []
    last_spike_variant = []
    DROP = UN.load_drop_list(cfg.drop_units, run)
    for m in IO.all_mice(cfg.fmt):
        UN.apply_drop_list(m, DROP, run)
        UN.apply_min_spikes(m, cfg.min_spikes, run)
        for w in m.warnings:
            run.warn(f"mouse {m.mouse}: {w}")
        # second path check
        r2, cid2 = unit_rates_second_path(m)
        kept = np.isin(cid2, m.units.cluster_id.to_numpy())
        r2, cid2 = r2[kept], cid2[kept]
        r1 = m.units.set_index("cluster_id").loc[cid2, "rate_hz"].to_numpy()
        maxdiff = float(np.max(np.abs(r1 - r2)))
        if maxdiff > 1e-9:
            mismatches.append((m.mouse, maxdiff))
            run.warn(f"mouse {m.mouse}: second-path rate mismatch {maxdiff}")
        last = max((s.max() for s in m.spikes.values() if len(s)), default=np.nan)
        for a in [int(x) for x in cfg.areas.split(",")]:
            u = m.units[m.units.area == a]
            rate = u.rate_hz.to_numpy()
            pos = rate[rate > 0]
            n_zero = int((rate == 0).sum())
            if n_zero:
                run.warn(f"mouse {m.mouse} area {a}: {n_zero} units with zero spikes (excluded from the geometric mean only)")
            rows.append({"mouse": m.mouse, "group": a, "n_units": len(rate), "n_zero_rate_units": n_zero,
                         "arith_mean_hz": float(rate.mean()), "geo_mean_hz": float(np.exp(np.log(pos).mean())) if len(pos) else np.nan,
                         "median_hz": float(np.median(rate)),
                         "arith_mean_hz_excl_lt_floor": float(rate[rate >= cfg.low_rate_floor_hz].mean()) if (rate >= cfg.low_rate_floor_hz).any() else np.nan,
                         "n_units_lt_floor": int((rate < cfg.low_rate_floor_hz).sum()),
                         "arith_mean_hz_last_spike_denominator": float((u.n_spikes / last).mean())})
            for c, r in zip(u.cluster_id, rate):
                unit_rows.append({"mouse": m.mouse, "group": a, "cluster_id": int(c), "rate_hz": float(r)})
    pm = pd.DataFrame(rows)
    run.table(pm, "per_mouse.csv")
    run.table(pd.DataFrame(unit_rows), "per_unit_rates.csv")
    measures = {"arith_mean_hz": "Mean firing rate (Hz), arithmetic mean over units",
                "geo_mean_hz": "Mean firing rate (Hz), geometric mean over units",
                "median_hz": "Median unit firing rate (Hz)",
                "arith_mean_hz_excl_lt_floor": f"Mean rate (Hz), units below {cfg.low_rate_floor_hz} Hz excluded",
                "arith_mean_hz_last_spike_denominator": "Mean rate (Hz), denominator = last spike time (organisers' loader way)"}
    summary = {}
    for col, label in measures.items():
        gt = R.group_table(pm, col, n_boot=cfg.n_boot, seed=cfg.seed)
        pt = R.paired_table(pm, col, n_boot=cfg.n_boot, seed=cfg.seed)
        run.table(gt, f"groups_{col}.csv")
        run.table(pt, f"paired_{col}.csv")
        R.dots_figure(pm, col, label, f"Q1 {label}", str(run.dir / f"fig_{col}"), footer=run.footer(),
                      log_y=(col == "geo_mean_hz"), n_boot=cfg.n_boot, seed=cfg.seed)
        summary[col] = gt.round(4).to_dict(orient="records")
    # pooled-unit sensitivity: unit-level bootstrap within area (units treated as independent; shown beside the mouse-level result)
    ur = pd.DataFrame(unit_rows)
    rng = np.random.default_rng(cfg.seed)
    pooled = []
    for a, g in ur.groupby("group"):
        v = g.rate_hz.to_numpy()
        boots = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(cfg.n_boot)])
        pooled.append({"group": a, "n_units": len(v), "mean_hz": float(v.mean()), "lo": float(np.percentile(boots, 2.5)),
                       "hi": float(np.percentile(boots, 97.5))})
    run.table(pd.DataFrame(pooled), "sensitivity_pooled_units_bootstrap.csv")
    run.finish(second_path_max_rate_mismatch=(max((d for _, d in mismatches), default=0.0)),
               second_path_mismatching_mice=[m for m, _ in mismatches], summary_arith_geo={k: summary[k] for k in ("arith_mean_hz", "geo_mean_hz")},
               pooled_units=pooled)


if __name__ == "__main__":
    main()
