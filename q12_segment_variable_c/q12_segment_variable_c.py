"""Q12: in which trial segment is variable C best decoded?

Whole-segment firing rates are primary and fixed-length windows are a sensitivity. All units from all areas are pooled per mouse (primary), with
per-area decoders as a sensitivity. Classes and chance are read from the data. Cross-validation uses blocked held-out trials (the default) and random
stratified held-out trials (always shown). Groups here are segments (pre = trial_start->stim_start, stim_outcome, post = outcome->trial_end).
Classes with fewer than min_class_trials trials in a mouse are dropped and counted (e.g. class 1 of variable C in mouse 7 has 7 trials).
Chance level per mouse and segment = mean balanced accuracy after permuting the labels through the same CV (n_perm permutations).
Segments differ in duration and spike count; the fixed-window variant addresses that. Raw output: trial_predictions.csv.
"""
import dataclasses
import sys

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_io as IO  # noqa: E402
import con2phys_results as R  # noqa: E402
import con2phys_units as UN  # noqa: E402
import trial_common as T  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Q12Config(StrictConfig):
    fmt: str = "py"
    mice: str = ""
    variable: str = "variable_C"
    segments: str = "pre,stim_outcome,post"
    cv_kinds: str = "blocked,random"
    n_folds: int = 5
    C: float = 1.0
    window_s: float = 0.3              # fixed-length window from the START of each segment (sensitivity); shorter segments drop the trial
    min_class_trials: int = 20
    n_perm: int = 20
    n_shuffle_mi: int = 20
    n_boot: int = 10000
    seed: int = 0
    run_suffix: str = ""               # non-empty writes to its own folder (sweep / alternative runs)
    drop_units: str = ""


def decode_one(X, y, classes, kind, cfg, rng, folds=None):
    if folds is None:
        folds = T.make_folds(y, cfg.n_folds, kind, rng)
    P = T.oof_proba(X, y, folds, classes, cfg.C)
    mt = T.metrics(y, P, classes, rng, cfg.n_shuffle_mi)
    cen = T.oof_centroid(X, y, folds, classes)
    mt["bal_acc_centroid"] = T.bal_acc(y, cen)
    perm = []
    for _ in range(cfg.n_perm):
        yp = rng.permutation(y)
        Pp = T.oof_proba(X, yp, T.make_folds(yp, cfg.n_folds, kind, rng), classes, cfg.C)
        ok = np.isfinite(Pp).all(axis=1)
        if ok.any():
            perm.append(T.bal_acc(yp[ok], np.asarray(classes)[np.argmax(Pp[ok], axis=1)].astype(float)))
    mt["chance_bal_acc"] = float(np.nanmean(perm)) if perm else np.nan
    mt["bal_acc_minus_chance"] = mt["bal_acc"] - mt["chance_bal_acc"]
    n = len(y)
    circ = []
    for _ in range(cfg.n_perm):
        yc = np.roll(y, int(rng.integers(max(1, n // 10), max(2, n - n // 10))))
        Pc = T.oof_proba(X, yc, T.make_folds(yc, cfg.n_folds, kind, rng), classes, cfg.C)
        ok = np.isfinite(Pc).all(axis=1)
        if ok.any():
            circ.append(T.bal_acc(yc[ok], np.asarray(classes)[np.argmax(Pc[ok], axis=1)].astype(float)))
    mt["chance_bal_acc_circshift"] = float(np.nanmean(circ)) if circ else np.nan
    mt["bal_acc_minus_chance_circshift"] = mt["bal_acc"] - mt["chance_bal_acc_circshift"]
    return mt, P


def main(cfg_dict=None):
    cfg = Q12Config.from_dict(cfg_dict)
    segs = cfg.segments.split(",")
    kinds = cfg.cv_kinds.split(",")
    run = R.Run("working", "q12_segment_variable_c" + cfg.run_suffix, "q12_segment_variable_c.py", cfg.to_dict(),
                notes="Decoding of variable C per trial segment; segments are the groups; chance from label permutations.")
    rng = np.random.default_rng(cfg.seed)
    rows, trial_rows, class_rows = [], [], []
    max_auc_diff = 0.0
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else None
    DROP = UN.load_drop_list(cfg.drop_units, run)
    for m in IO.all_mice(cfg.fmt, mice):
        UN.apply_drop_list(m, DROP, run)
        rng = np.random.default_rng([cfg.seed, m.mouse])
        for w in m.warnings:
            run.warn(f"mouse {m.mouse}: {w}")
        all_ids = m.units.cluster_id.to_numpy()
        for variant in ("pooled_whole", "pooled_window", "per_area_whole"):
            win = cfg.window_s if variant == "pooled_window" else None
            _, keep = T.segment_rates(m, all_ids, segs, window_s=win)
            y_full = m.trials[cfg.variable].to_numpy()[keep].astype(int)
            vals, cnts = np.unique(y_full, return_counts=True)
            good = vals[cnts >= cfg.min_class_trials]
            if variant == "pooled_whole":
                class_rows.append((m.mouse, dict(zip(vals.tolist(), cnts.tolist())), good.tolist()))
                dropped = {int(v): int(c) for v, c in zip(vals, cnts) if v not in good}
                if dropped:
                    run.warn(f"mouse {m.mouse}: classes dropped for < {cfg.min_class_trials} trials: {dropped}")
            if len(good) < 2:
                run.warn(f"mouse {m.mouse} {variant}: fewer than 2 usable classes; skipped")
                continue
            if (~keep).sum() and variant == "pooled_whole":
                run.warn(f"mouse {m.mouse} pooled_whole: {int((~keep).sum())} of {len(keep)} trials dropped (a segment shorter than 0.05 s)")
            if (~keep).sum() and variant != "pooled_whole":
                dv, dc = np.unique(m.trials[cfg.variable].to_numpy()[~keep], return_counts=True)
                run.warn(f"mouse {m.mouse} {variant}: {int((~keep).sum())} of {len(keep)} trials dropped (segment shorter than the window / 0.05 s); "
                         f"dropped per class of C: {dict(zip(dv.tolist(), dc.tolist()))}")
            sel = np.isin(y_full, good)
            y = y_full[sel]
            trial_idx = m.trials.raw_row.to_numpy()[keep][sel]
            area_sets = {"all": all_ids} if variant.startswith("pooled") else {a: m.area_units(a) for a in IO.AREAS}
            for aname, ids in area_sets.items():
                if len(ids) < 3:
                    run.warn(f"mouse {m.mouse} {variant} area {aname}: {len(ids)} units < 3; skipped")
                    continue
                Xs, _ = T.segment_rates(m, ids, segs, window_s=win)
                for kind in kinds:
                    shared_folds = T.make_folds(y, cfg.n_folds, kind, rng)
                    for s in segs:
                        mt, P = decode_one(Xs[s][sel], y, good, kind, cfg, rng, folds=shared_folds)
                        if np.isfinite(mt["auc_diff_manual"]):
                            max_auc_diff = max(max_auc_diff, mt["auc_diff_manual"])
                        rows.append({"mouse": m.mouse, "group": s, "variant": variant, "area": aname, "cv": kind, "n_trials": len(y),
                                     "n_classes": len(good), "n_units": len(ids), **mt})
                        if variant == "pooled_whole":
                            pred = good[np.argmax(np.nan_to_num(P), axis=1)]
                            trial_rows.extend((m.mouse, kind, s, int(ti), int(t), int(p)) for ti, t, p in zip(trial_idx, y, pred))
        print(f"mouse {m.mouse} done", flush=True)
    pm = pd.DataFrame(rows)
    pm = pm.groupby(["mouse", "group", "variant", "cv"], as_index=False).mean(numeric_only=True) if (pm.area.astype(str) != "all").any() else pm
    run.table(pd.DataFrame(rows), "per_mouse_area_all.csv")
    run.table(pm, "per_mouse_all.csv")
    run.table(pd.DataFrame(trial_rows, columns=["mouse", "cv", "segment", "raw_trial_row", "true_class", "predicted_class"]), "trial_predictions.csv")
    run.table(pd.DataFrame(class_rows, columns=["mouse", "class_counts", "classes_used"]), "class_counts.csv")
    summary = {}
    for variant in pm.variant.unique():
        for kind in kinds:
            sub = pm[(pm.variant == variant) & (pm.cv == kind)]
            for col, lab in (("bal_acc", "balanced accuracy"), ("bal_acc_minus_chance", "balanced accuracy minus permutation chance"),
                             ("bal_acc_minus_chance_circshift", "balanced accuracy minus circular-shift chance (keeps C's slow blocks)"),
                             ("auc", "AUC"), ("mi_bits", "bias-corrected bits")):
                if sub.loc[sub[col].notna(), "mouse"].nunique() < 6:
                    run.warn(f"{col}_{variant}_{kind}: fewer than 6 mice with a value; group table and figure not produced")
                    continue
                name = f"{col}_{variant}_{kind}"
                gt = R.group_table(sub, col, n_boot=cfg.n_boot, seed=cfg.seed)
                run.table(gt, f"groups_{name}.csv")
                run.table(R.paired_table(sub, col, n_boot=cfg.n_boot, seed=cfg.seed), f"paired_{name}.csv")
                R.dots_figure(sub, col, lab, f"Q12 {lab}: variable C, {variant}, {kind} folds", str(run.dir / f"fig_{name}"),
                              group_order=segs, footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
                summary[name] = gt[["group", "n_mice", "estimate", "lo", "hi", "n_mice_highest"]].round(4).to_dict(orient="records")
    run.finish(second_path_max_abs_diff_auc_manual_vs_sklearn=max_auc_diff,
               per_area_whole_note="variant per_area_whole: one decoder per area; per_mouse_all.csv/groups_* average the three areas' values per mouse and segment (NaN-skipping); "
                                   "the per-area values are in per_mouse_area_all.csv",
               summary=summary)


if __name__ == "__main__":
    main()
