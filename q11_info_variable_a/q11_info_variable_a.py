"""Q11: which area contains the most information about variable A?

Cross-validated decoding accuracy (balanced accuracy), AUC and mutual information (bits) are all computed. Results are reported for all three trial segments
and for the best segment, chosen without the held-out trials (nested). Inter-trial intervals are excluded. Unit counts are matched across areas within each
mouse (primary); unmatched is the sensitivity. Two cross-validation types are computed, blocked folds (the default) and random folds.
Decoder: L2 logistic regression on z-scored segment firing rates, balanced class weights (see trial_common.py).
Second paths: (1) AUC by ranks vs sklearn; (2) balanced accuracy from a hand-written nearest-class-mean classifier.
Raw-level output: trial_predictions.csv (per trial, per fold type, area, segment: the out-of-fold probability of A=1).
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
class Q11Config(StrictConfig):
    fmt: str = "py"
    mice: str = ""                     # comma list for testing; empty = all 18
    variable: str = "variable_A"
    segments: str = "pre,stim_outcome,post"
    cv_kinds: str = "blocked,random"   # first is the primary (default: blocked)
    n_folds: int = 5
    inner_folds: int = 4
    C: float = 1.0
    n_draws: int = 10                  # random unit subsets per area for the matched variant
    min_units_matched: int = 8
    min_minority_trials: int = 10
    n_shuffle_mi: int = 20
    n_boot: int = 10000
    seed: int = 0
    run_suffix: str = ""               # non-empty writes to its own folder (sweep / alternative runs)
    drop_units: str = ""


def nested_best(Xs, y, kind, cfg, classes, rng):
    """Outer folds; inside each, choose the segment with the best inner-CV balanced accuracy on training trials only."""
    n = len(y)
    P = np.full((n, len(classes)), np.nan)
    chosen = []
    outer = T.make_folds(y, cfg.n_folds, kind, rng)
    for te in outer:
        tr = np.setdiff1d(np.arange(n), te)
        best, best_s = None, -np.inf
        inner = T.make_folds(y[tr], cfg.inner_folds, kind, rng)
        for s, X in Xs.items():
            Pi = T.oof_proba(X[tr], y[tr], inner, classes, cfg.C)
            ok = np.isfinite(Pi).all(axis=1)
            sc = T.bal_acc(y[tr], np.asarray(classes)[np.argmax(np.nan_to_num(Pi), axis=1)].astype(float)) if ok.any() else -np.inf
            if sc > best_s:
                best, best_s = s, sc
        chosen.append(best)
        P[te] = T.fit_predict_proba(Xs[best][tr], y[tr], Xs[best][te], classes, cfg.C)
    return P, chosen


def main(cfg_dict=None):
    cfg = Q11Config.from_dict(cfg_dict)
    segs = cfg.segments.split(",")
    kinds = cfg.cv_kinds.split(",")
    run = R.Run("working", "q11_info_variable_a" + cfg.run_suffix, "q11_info_variable_a.py", cfg.to_dict(),
                notes="Decoding of variable A per area; blocked folds are the default, random folds are also run; unit counts matched within mouse.")
    rng = np.random.default_rng(cfg.seed)
    rows, trial_rows, choice_rows = [], [], []
    max_auc_diff, second_path = 0.0, []
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else None
    DROP = UN.load_drop_list(cfg.drop_units, run)
    for m in IO.all_mice(cfg.fmt, mice):
        UN.apply_drop_list(m, DROP, run)
        rng = np.random.default_rng([cfg.seed, m.mouse])
        for w in m.warnings:
            run.warn(f"mouse {m.mouse}: {w}")
        counts = {a: len(m.area_units(a)) for a in IO.AREAS}
        K = min(counts.values())
        if K < cfg.min_units_matched:
            run.warn(f"mouse {m.mouse}: smallest area has {K} units < {cfg.min_units_matched}; matched variant skipped")
        _, keep0 = T.segment_rates(m, m.area_units(1), segs)
        y_all = m.trials[cfg.variable].to_numpy()[keep0].astype(int)
        classes = np.unique(y_all)
        if len(classes) < 2 or np.bincount(np.searchsorted(classes, y_all)).min() < cfg.min_minority_trials:
            run.warn(f"mouse {m.mouse}: {cfg.variable} classes {dict(zip(*np.unique(y_all, return_counts=True)))}: too few trials of one class; mouse skipped")
            continue
        if (~keep0).sum():
            run.warn(f"mouse {m.mouse}: {int((~keep0).sum())} of {len(keep0)} trials dropped (a segment shorter than 0.05 s)")
        trial_idx = m.trials.raw_row.to_numpy()[keep0]
        for variant in ("matched", "unmatched"):
            if variant == "matched" and K < cfg.min_units_matched:
                continue
            n_draw = cfg.n_draws if variant == "matched" else 1
            for a in IO.AREAS:
                acc = {}
                for d in range(n_draw):
                    ids = (T.match_units(m, K, rng)[a] if variant == "matched" else m.area_units(a))
                    Xs, _ = T.segment_rates(m, ids, segs)
                    for kind in kinds:
                        folds = T.make_folds(y_all, cfg.n_folds, kind, rng)
                        per_seg = {}
                        for s in segs:
                            P = T.oof_proba(Xs[s], y_all, folds, classes, cfg.C)
                            per_seg[s] = P
                            mt = T.metrics(y_all, P, classes, rng, cfg.n_shuffle_mi)
                            cen = T.oof_centroid(Xs[s], y_all, folds, classes)
                            mt["bal_acc_centroid"] = T.bal_acc(y_all, cen)
                            if np.isfinite(mt["auc_diff_manual"]):
                                max_auc_diff = max(max_auc_diff, mt["auc_diff_manual"])
                            acc.setdefault((kind, s), []).append(mt)
                            if d == 0 and variant == "matched":
                                for ti, p in zip(trial_idx, P[:, -1]):
                                    trial_rows.append((m.mouse, a, kind, s, int(ti), float(p)))
                        Pn, chosen = nested_best(Xs, y_all, kind, cfg, classes, rng)
                        mt = T.metrics(y_all, Pn, classes, rng, cfg.n_shuffle_mi)
                        mt["bal_acc_centroid"] = np.nan
                        acc.setdefault((kind, "best_nested"), []).append(mt)
                        for fi, s in enumerate(chosen):
                            choice_rows.append((m.mouse, a, variant, kind, d, fi, s))
                for (kind, s), lst in acc.items():
                    df = pd.DataFrame(lst)
                    rows.append({"mouse": m.mouse, "group": a, "variant": variant, "cv": kind, "segment": s, "n_units_used": (K if variant == "matched" else counts[a]),
                                 "n_trials": len(y_all), "n_draws": n_draw, **df.mean(numeric_only=True).to_dict()})
        print(f"mouse {m.mouse} done", flush=True)
    pm = pd.DataFrame(rows)
    run.table(pm, "per_mouse_all.csv")
    run.table(pd.DataFrame(trial_rows, columns=["mouse", "area", "cv", "segment", "raw_trial_row", "p_A1_out_of_fold"]), "trial_predictions.csv")
    run.table(pd.DataFrame(choice_rows, columns=["mouse", "area", "variant", "cv", "draw", "outer_fold", "chosen_segment"]), "nested_segment_choices.csv")
    summary = {}
    for variant in ("matched", "unmatched"):
        for kind in kinds:
            for s in segs + ["best_nested"]:
                sub = pm[(pm.variant == variant) & (pm.cv == kind) & (pm.segment == s)]
                for col, lab in (("bal_acc", "balanced accuracy"), ("auc", "AUC"), ("mi_bits", "bias-corrected bits")):
                    if sub.loc[sub[col].notna(), "mouse"].nunique() < 6:
                        run.warn(f"{col}_{s}_{kind}_{variant}: fewer than 6 mice with a value; group table and figure not produced")
                        continue
                    name = f"{col}_{s}_{kind}_{variant}"
                    gt = R.group_table(sub, col, n_boot=cfg.n_boot, seed=cfg.seed)
                    run.table(gt, f"groups_{name}.csv")
                    run.table(R.paired_table(sub, col, n_boot=cfg.n_boot, seed=cfg.seed), f"paired_{name}.csv")
                    if variant == "matched" or col == "bal_acc":
                        R.dots_figure(sub, col, lab, f"Q11 {lab}: A, {s}, {kind} folds, {variant} units", str(run.dir / f"fig_{name}"), footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
                    summary[name] = gt[["group", "n_mice", "estimate", "lo", "hi", "n_mice_highest"]].round(4).to_dict(orient="records")
    run.finish(second_path_max_abs_diff_auc_manual_vs_sklearn=max_auc_diff, summary=summary)


if __name__ == "__main__":
    main()
