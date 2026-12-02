"""Q12 answer block (choice, table, note) from the saved Q12 run, written into knowledge_base/questionnaire_answers.json.

Answer = stimulus to outcome, from whole-segment firing rates; the fixed 300 ms window gives a different answer and is reported as a check.
Primary measure = mutual information (bits) between the true variable C and the decoder's guess on held-out trials, blocked held-out trials, all units of
all regions pooled per mouse. Choice 2 = stimulus start to outcome (the form's options are trial start - stimulus start / stimulus start - outcome /
outcome - trial end / not enough data). Table rows are the three segments in the form's order, not regions.
Source: q12_segment_variable_c run 20261018_133828. Tests recomputed here (Friedman across the three segments, paired Wilcoxon, Holm; mouse = unit). Every claim is asserted.
Second path: the per-mouse values are averaged again and compared with the saved group estimates.
Run: python q12_answer_table.py [--write]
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

SRC = Path("D:/analysis/con2phys/working/q12_segment_variable_c/20261018_133828")
ANS = Path("D:/projects/con2phys/knowledge_base/questionnaire_answers.json")
CHOICE = 2
MEAS, CV = "mi_bits", "blocked"
SEGS = ["pre", "stim_outcome", "post"]


def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [None] * len(ps), 0.0
    for rank, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def wide(pm, variant):
    d = pm[(pm.variant == variant) & (pm.cv == CV)]
    return d.pivot(index="mouse", columns="group", values=MEAS)[SEGS]


def main_build():
    rc = json.loads((SRC / "receipt.json").read_text(encoding="utf-8"))
    cfg = rc["config"]
    assert (cfg["variable"], cfg["segments"], cfg["cv_kinds"].split(",")[0], cfg["n_folds"], cfg["window_s"], cfg["min_class_trials"], cfg["n_shuffle_mi"], cfg["n_boot"], cfg["mice"]) \
        == ("variable_C", "pre,stim_outcome,post", "blocked", 5, 0.3, 20, 20, 10000, "")
    pm = pd.read_csv(SRC / "per_mouse_all.csv")
    W = wide(pm, "pooled_whole")
    g = pd.read_csv(SRC / f"groups_{MEAS}_pooled_whole_{CV}.csv").set_index("group")
    assert W.shape == (18, 3) and W.notna().all().all()
    chk = max(abs(float(W[s].mean()) - float(g.loc[s, "estimate"])) for s in SEGS)              # second path: the per-mouse values reproduce the saved estimates
    assert chk < 1e-9, chk
    rows = [[f"{g.loc[s, 'estimate']:.3f}", f"{g.loc[s, 'lo']:.3f} to {g.loc[s, 'hi']:.3f}", "bits"] for s in SEGS]   # three decimals: the first part is 0.003, which two decimals would show as 0.00
    assert float(W.pre.max()) < 0.02                                                                # "near zero in every mouse"
    # --- claims in the note ---
    assert g.estimate.idxmax() == "stim_outcome" and int((W.idxmax(axis=1) == "stim_outcome").sum()) == 15
    fr = stats.friedmanchisquare(W.pre, W.stim_outcome, W.post)
    assert fr.pvalue < 0.001, fr
    pr = [("stim_outcome", "pre"), ("stim_outcome", "post"), ("post", "pre")]
    ps = [float(stats.wilcoxon(W[a] - W[b]).pvalue) for a, b in pr]
    ph = dict(zip(pr, holm(ps)))
    assert ph[("stim_outcome", "pre")] < 0.001 and 0.001 <= ph[("stim_outcome", "post")] < 0.05, ph
    assert g.loc["pre", "estimate"] < 0.01 and int((W.pre < W.stim_outcome).sum()) == 18 and int((W.pre < W.post).sum()) == 18   # before the stimulus is near zero in every mouse
    Ww = wide(pm, "pooled_window")                                                                # the fixed 300 ms window flips the answer
    gw = pd.read_csv(SRC / f"groups_{MEAS}_pooled_window_{CV}.csv").set_index("group")
    assert gw.estimate.idxmax() == "post" and int((Ww.idxmax(axis=1) == "post").sum()) == 16
    Wa = wide(pm, "per_area_whole")                                                               # with each region on its own, whole segments still favour stimulus to outcome
    ga = pd.read_csv(SRC / f"groups_{MEAS}_per_area_whole_{CV}.csv").set_index("group")
    assert ga.estimate.idxmax() == "stim_outcome" and int((Wa.idxmax(axis=1) == "stim_outcome").sum()) == 16
    wr = pd.read_csv(SRC / f"groups_{MEAS}_pooled_whole_random.csv").set_index("group")           # random held-out trials: same answer
    assert wr.estimate.idxmax() == "stim_outcome"
    cc = pd.read_csv(SRC / "class_counts.csv")
    import ast
    n_left_out = sum(1 for _, r in cc.iterrows() if len(ast.literal_eval(r.classes_used)) < len(ast.literal_eval(r.class_counts)))
    assert n_left_out == 5, n_left_out                                                             # 5 mice have a class with under 20 trials left out
    note = (
        "I decoded variable C in each of the three trial parts (trial start to stimulus, stimulus to outcome, outcome to trial end). For each "
        "trial and each part I took every unit's firing rate over the whole part (spike count divided by the part's length), with the units from "
        "all three regions pooled. I fitted a linear decoder on four fifths of the trials and tested it on the remaining fifth, a block of "
        "consecutive trials, in five rounds so each trial was held out once.\n"
        "My measure is the mutual information, in bits, between the true value of C and the decoder's prediction on the held-out trials, minus "
        "what shuffled predictions give (20 shuffles), so zero means chance. I left out any value of C with fewer than 20 trials in a mouse (5 "
        "mice). The table shows the mean over the 18 mice, with a percentile bootstrap 95% CI over mice (10,000 resamples).\n"
        "In 15 of 18 mice, information about C was highest from stimulus to outcome, so I answered stimulus to outcome. The parts differed "
        "(Friedman p < 0.001). By paired Wilcoxon signed-rank tests with Holm correction, information was higher from stimulus to outcome than "
        f"from trial start to stimulus (p < 0.001) and than from outcome to trial end (p = {ph[('stim_outcome', 'post')]:.3f}). From trial "
        "start to stimulus there was almost none in any mouse."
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
    rows, note, chk, n_lines = main_build()
    out = Path(P.make_run_dir("working", "q12_answer_table"))
    (out / "q12_table_and_note.txt").write_text(f"source: {SRC}\nchoice {CHOICE}; {MEAS} {CV} pooled_whole\nsecond path max abs diff: {chk}\nlaid-out lines: {n_lines}\nrows: {rows}\n\n{note}\n", encoding="utf-8")
    print("OUT", out, "lines", n_lines)
    print(rows)
    print(note)
    if a.write:
        bk = Path("D:/analysis/con2phys/working/answers_live/backups")
        shutil.copyfile(ANS, bk / f"questionnaire_answers_before_q12_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        d = json.loads(ANS.read_text(encoding="utf-8"))
        q = d["questions"].setdefault("12", {})
        q["choice"], q["rows"], q["note"] = CHOICE, rows, note
        tmp = ANS.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ANS)
        import page_questionnaire_draft as PG
        PG.refresh()
        print("written and refreshed; choice", q.get("choice"))


if __name__ == "__main__":
    main()
