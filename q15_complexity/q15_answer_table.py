"""Q15 answer block (choice, table, note) from the saved Q15 run, written into the questionnaire answers JSON file.

Choice 1 = Region 1, which had the highest LFP permutation entropy. Table = LFP permutation entropy (order 4, delay 1, normalised by ln 4!) in 0.5 s windows tiling
stimulus to trial end, mean over 17 mice per Region with the run's 95% bootstrap CI over mice (mouse 2 left out: its LFP is offset from the spikes).
Percent differences within mouse: geometric mean of per-mouse ratios.
Reads the saved q15_complexity run (computed before the mains notch was added).
Every claim in the note is asserted against the run's tables before the text is built.
Second path: the per-mouse values are checked to reproduce the saved group estimates.
Run: python q15_answer_table.py [--write]
"""
import argparse
import datetime
import glob
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_paths as P  # noqa: E402
import con2phys_stats as S  # noqa: E402
import note_layout as NL  # noqa: E402

SRC = Path("D:/analysis/con2phys/working/q15_complexity/20261018_145331")
ANS = Path("D:/projects/con2phys/knowledge_base/questionnaire_answers.json")
CHOICE = 1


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
    assert (cfg["win_s"], cfg["lfp_policy"], cfg["max_trials"], cfg["max_channels"], cfg["pe_order"], cfg["pe_delay"], cfg["n_boot"], cfg["mice"]) == (0.5, "exclude", 200, 8, 4, 1, 10000, "")
    pm = pd.read_csv(sorted(glob.glob(str(SRC / "per_mouse*.csv")))[0])
    W = pm.pivot(index="mouse", columns="group", values="perm_ent").reindex(range(1, 19))
    g = pd.read_csv(SRC / "groups_perm_ent.csv").set_index("group")
    chk = max(abs(float(np.nanmean(W[r])) - float(g.loc[r, "estimate"])) for r in (1, 2, 3))        # second path: the per-mouse values reproduce the saved estimates
    assert chk < 1e-9, chk
    rows = [[f"{g.loc[r, 'estimate']:.3f}", f"{g.loc[r, 'lo']:.3f} to {g.loc[r, 'hi']:.3f}", "normalised entropy"] for r in (1, 2, 3)]
    comp = W.dropna()
    assert len(comp) == 17 and W[1].isna().sum() == 1 and set(W.index[W[1].isna()]) == {2}        # mouse 2 has no LFP value; 17 mice
    assert int((comp.idxmax(axis=1) == 1).sum()) == 17
    fr = stats.friedmanchisquare(comp[1], comp[2], comp[3])
    assert fr.pvalue < 0.001, fr
    pr = [(1, 2), (1, 3), (2, 3)]
    ps = [float(stats.wilcoxon(comp[a] - comp[b]).pvalue) for a, b in pr]
    ph = dict(zip(pr, holm(ps)))
    assert ph[(1, 2)] < 0.001 and ph[(1, 3)] < 0.001 and ph[(2, 3)] > 0.05, ph
    p12 = S.paired_percent_difference_ci(comp[1].to_numpy(), comp[2].to_numpy())
    p13 = S.paired_percent_difference_ci(comp[1].to_numpy(), comp[3].to_numpy())
    assert p12["lo"] > 0 and p13["lo"] > 0
    gw = pd.read_csv(SRC / "groups_perm_ent_whole.csv").set_index("group")                          # whole segment instead of 0.5 s windows: same answer
    assert gw.estimate.idxmax() == 1 and int(gw.loc[1, "n_mice_highest"]) == 17
    gs = pd.read_csv(SRC / "groups_spec_ent.csv").set_index("group")                                 # spectral entropy agrees
    assert gs.estimate.idxmax() == 1 and int(gs.loc[1, "n_mice_highest"]) == 16 and int(gs.loc[1, "n_mice"]) == 17
    gl = pd.read_csv(SRC / "groups_lz_norm.csv").set_index("group")                                  # normalised Lempel-Ziv does not separate Region 1 from Region 3
    assert gl.loc[1, "lo"] < gl.loc[3, "hi"] and gl.loc[3, "lo"] < gl.loc[1, "hi"]
    note = (
        "I measured complexity as the permutation entropy of the LFP, as defined by Bandt and Pompe (2002). The LFP from stimulus to trial end was "
        "cut into 0.5 s windows. In each window I took every run of four successive samples and noted the order of their sizes, counted how often "
        "each of the 24 possible orders occurred, and took the entropy of those counts, scaled so that 1 means all orders are equally common. I "
        "averaged windows and up to 8 channels within a trial, then trials (up to 200 per mouse) within a mouse.\n"
        "The table shows the mean over 17 mice with a percentile bootstrap 95% CI over mice (10,000 resamples). Mouse 2 is left out because its "
        "LFP is not aligned with the spikes.\n"
        f"I answered Region 1. It had the highest permutation entropy in all 17 mice. Within each mouse it was {p12['estimate']:.0f}% higher than "
        f"Region 2 (95% CI {p12['lo']:.0f}% to {p12['hi']:.0f}%) and {p13['estimate']:.0f}% higher than Region 3 (CI {p13['lo']:.0f}% to "
        f"{p13['hi']:.0f}%). The regions differed (Friedman p < 0.001), and Region 1 differed from each of the others (paired Wilcoxon signed-rank "
        f"tests, Holm p < 0.001 for both). Regions 2 and 3 did not differ (Holm p = {ph[(2, 3)]:.2f}). The result was the same for whole segments "
        "instead of windows. Spectral entropy agreed (Region 1 highest in 16 of 17 mice), but Lempel-Ziv complexity did not separate Region 1 from "
        "Region 3, so the answer depends on the definition of complexity."
    )
    spaced = note.replace("\n", "\n\n")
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
    out = Path(P.make_run_dir("working", "q15_answer_table"))
    (out / "q15_table_and_note.txt").write_text(f"source: {SRC}\nchoice {CHOICE}; LFP permutation entropy\nsecond path max abs diff: {chk}\nlaid-out lines: {n_lines}\nrows: {rows}\n\n{note}\n", encoding="utf-8")
    print("OUT", out, "lines", n_lines)
    print(rows)
    print(note)
    if a.write:
        bk = Path("D:/analysis/con2phys/working/answers_live/backups")
        shutil.copyfile(ANS, bk / f"questionnaire_answers_before_q15_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        d = json.loads(ANS.read_text(encoding="utf-8"))
        q = d["questions"].setdefault("15", {})
        q["choice"], q["rows"], q["note"] = CHOICE, rows, note
        tmp = ANS.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ANS)
        import page_questionnaire_draft as PG
        PG.refresh()
        print("written and refreshed; choice", q.get("choice"))


if __name__ == "__main__":
    main()
