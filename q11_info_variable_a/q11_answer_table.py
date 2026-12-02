"""Q11 answer block (choice, table, note) from the saved Q11 run, written into knowledge_base/questionnaire_answers.json.

Choice 4 = "Not enough data / no differences". Table = mutual information (bits) between the true variable A and the decoder's guess on held-out trials,
mean over mice per region with the run's 95% bootstrap CI over mice; best trial part chosen inside the training trials only; blocked held-out trials;
unit counts matched across regions within a mouse (14 mice; 4 have a region under 8 units).
Tests: Friedman across regions on the mice with all three, then paired Wilcoxon signed-rank tests with Holm correction (the mouse is the unit).
Source: q11_info_variable_a run 20261018_132554 (receipt, groups tables, per-mouse table, nested segment choices); tests recomputed here and cross-checked against
q11_region_tests run 20261201_211931 (second path). Every claim in the note is asserted.
Run: python q11_answer_table.py [--write]
"""
import argparse
import datetime
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_paths as P  # noqa: E402
import note_layout as NL  # noqa: E402

SRC = Path("D:/analysis/con2phys/working/q11_info_variable_a/20261018_132554")
RT = Path("D:/analysis/con2phys/working/q11_region_tests/20261201_211931/region_tests.csv")
ANS = Path("D:/projects/con2phys/knowledge_base/questionnaire_answers.json")
CHOICE = 4          # "Not enough data / no differences" (the same index Q3 and Q6 use)
MEAS, CV, VAR = "mi_bits", "blocked", "matched"


def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [None] * len(ps), 0.0
    for rank, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def build():
    rc = json.loads((SRC / "receipt.json").read_text(encoding="utf-8"))
    cfg = rc["config"]
    assert (cfg["variable"], cfg["segments"], cfg["cv_kinds"].split(",")[0], cfg["n_folds"], cfg["inner_folds"], cfg["n_draws"], cfg["min_units_matched"], cfg["n_shuffle_mi"], cfg["n_boot"], cfg["mice"]) \
        == ("variable_A", "pre,stim_outcome,post", "blocked", 5, 4, 10, 8, 20, 10000, "")
    pm = pd.read_csv(SRC / "per_mouse_all.csv")
    d = pm[(pm.variant == VAR) & (pm.cv == CV) & (pm.segment == "best_nested")]
    W = d.pivot(index="mouse", columns="group", values=MEAS)
    g = pd.read_csv(SRC / f"groups_{MEAS}_best_nested_{CV}_{VAR}.csv").set_index("group")
    chk = max(abs(float(W[r].mean()) - float(g.loc[r, "estimate"])) for r in (1, 2, 3))          # second path: the per-mouse values reproduce the saved estimates
    assert chk < 1e-9, chk
    rows = [[f"{g.loc[r, 'estimate']:.2f}", f"{g.loc[r, 'lo']:.2f} to {g.loc[r, 'hi']:.2f}", "bits"] for r in (1, 2, 3)]
    # --- claims in the note ---
    comp = W.dropna()
    assert len(comp) == 14 and int(g.n_mice.min()) == 14
    skipped = sorted(set(range(1, 19)) - set(comp.index))
    assert len(skipped) == 4
    fr = stats.friedmanchisquare(comp[1], comp[2], comp[3])
    assert 0.3 < fr.pvalue < 0.35, fr
    pr = [(1, 2), (1, 3), (2, 3)]
    ps = [float(stats.wilcoxon(comp[a] - comp[b]).pvalue) for a, b in pr]
    ph = holm(ps)
    assert min(ph) > 0.3, ph
    top = {r: int((comp.idxmax(axis=1) == r).sum()) for r in (1, 2, 3)}
    assert top[3] == 6 and top[2] == 6 and top[1] == 2, top
    rt = pd.read_csv(RT)                                                                         # second path: the saved tests agree, and no variant reaches p < 0.05
    r0 = rt[(rt.variant == VAR) & (rt.cv == CV) & (rt.measure == MEAS)].iloc[0]
    assert abs(float(r0.friedman_p) - fr.pvalue) < 1e-9 and abs(float(r0.holm_p_1v3) - ph[1]) < 1e-9
    assert len(rt) == 12 and rt.friedman_p.min() > 0.1 and rt[[c for c in rt.columns if c.startswith("holm_p")]].min().min() > 0.1
    ng = pd.read_csv(SRC / "nested_segment_choices.csv")
    ng = ng[(ng.variant == VAR) & (ng.cv == CV)]
    assert 0.95 < (ng.chosen_segment == "post").mean() < 0.98                                  # the after-outcome part was chosen in about 96% of folds
    gu = pd.read_csv(SRC / f"groups_{MEAS}_best_nested_{CV}_unmatched.csv").set_index("group")  # with all units the nominal order changes
    assert gu.estimate.idxmax() != 3 and int(gu.n_mice.min()) == 18
    note = (
        "I measured information about variable A as the mutual information between the true value of A and the value predicted from the population "
        "firing rates of one region, on trials not used to fit the decoder. For each trial I took every unit's firing rate in one part of the trial "
        "(before the stimulus, stimulus to outcome, or after the outcome). I left out the time between trials. A linear decoder was fitted on four "
        "fifths of the trials and tested on the remaining fifth, a block of consecutive trials, in five rounds so each trial was held out once. "
        "I picked the trial part with the most information by a second round of cross-validation inside the fitting trials, so the held-out trials "
        "never influenced the choice.\n"
        "I took the mutual information in bits between the true and the predicted values of A, minus what randomly shuffled predictions give (20 "
        "shuffles), so zero means chance. Within each mouse every "
        "region got the same number of units (random subsets, 10 draws). Four mice with a region under 8 units are left out, which leaves 14. The "
        "table shows the mean over mice with a percentile bootstrap 95% CI over mice (10,000 resamples).\n"
        f"The result was inconclusive. Region 3 had the most bits, but it was highest in only {top[3]} of 14 mice, the same as Region 2. The regions did "
        f"not differ (Friedman p = {fr.pvalue:.2f}; paired Wilcoxon signed-rank tests with Holm correction, all p > 0.3). With all units, not matched, "
        "the order changed. None of 12 variants of the analysis (three measures, blocked or random held-out trials, matched or all units) gave p < 0.05. "
        "Almost all the information was after the outcome."
    )
    spaced = note.replace("\n", "\n\n")                                                          # a blank line between paragraphs when the box has room for it
    if len(NL.layout_note(spaced).split("\n")) <= 18:
        note = spaced
    n_lines = len(NL.layout_note(note).split("\n"))
    assert n_lines <= 18, n_lines
    return rows, note, chk, n_lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows, note, chk, n_lines = build()
    out = Path(P.make_run_dir("working", "q11_answer_table"))
    (out / "q11_table_and_note.txt").write_text(f"source: {SRC}\nchoice {CHOICE}; {MEAS} {CV} {VAR}\nsecond path max abs diff: {chk}\nlaid-out lines: {n_lines}\nrows: {rows}\n\n{note}\n", encoding="utf-8")
    print("OUT", out, "lines", n_lines)
    print(rows)
    print(note)
    if a.write:
        bk = Path("D:/analysis/con2phys/working/answers_live/backups")
        shutil.copyfile(ANS, bk / f"questionnaire_answers_before_q11_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        d = json.loads(ANS.read_text(encoding="utf-8"))
        q = d["questions"].setdefault("11", {})
        q["choice"], q["rows"], q["note"] = CHOICE, rows, note
        tmp = ANS.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ANS)
        import page_questionnaire_draft as PG
        PG.refresh()
        print("written and refreshed; choice", q.get("choice"))


if __name__ == "__main__":
    main()
