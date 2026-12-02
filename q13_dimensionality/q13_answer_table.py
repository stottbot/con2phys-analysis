"""Q13 answer block (choice, table, note) from the saved Q13 run, written into the questionnaire answers JSON file.

Choice 1 = Region 1; the unit of the table cells is "dimension". Table = participation ratio of the raw spike-count covariance, 50 ms bins,
stimulus to outcome (each stretch up to 3 s), the same number of units per Region within a mouse (10 random draws, at least 8 units), mean over 14 mice
with the run's 95% bootstrap CI over mice. Percent differences within mouse: geometric mean of per-mouse ratios.
The note cites Gao et al. 2017 and Mazzucato et al. 2016 for the participation ratio.
Reads the saved q13_dimensionality run. Every claim in the note is asserted against the run's tables before the text is built.
Second path: the per-mouse values are checked to reproduce the saved group estimates.
Run: python q13_answer_table.py [--write]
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

SRC = Path("D:/analysis/con2phys/working/q13_dimensionality/20261018_140017")
ANS = Path("D:/projects/con2phys/knowledge_base/questionnaire_answers.json")
UNIT = "dimension"
CHOICE = 1


def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [None] * len(ps), 0.0
    for rank, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def build():
    rc = json.loads((SRC / "receipt.json").read_text(encoding="utf-8"))
    cfg = rc["config"]
    assert (cfg["bin_s"], cfg["max_seg_s"], cfg["min_units"], cfg["n_draws"], cfg["n_boot"], cfg["mice"]) == (0.05, 3.0, 8, 10, 10000, "")
    pm = pd.read_csv(sorted(glob.glob(str(SRC / "per_mouse*.csv")))[0])
    M = pm[pm.variant == "matched"]
    W = M.pivot(index="mouse", columns="group", values="pr_raw")
    g = pd.read_csv(SRC / "groups_pr_raw_matched.csv").set_index("group")
    chk = max(abs(float(np.nanmean(W[r])) - float(g.loc[r, "estimate"])) for r in (1, 2, 3))      # second path: per-mouse values reproduce the saved estimates
    assert chk < 1e-9 and int(g.n_mice.min()) == 14, chk
    rows = [[f"{g.loc[r, 'estimate']:.1f}", f"{g.loc[r, 'lo']:.1f} to {g.loc[r, 'hi']:.1f}", UNIT] for r in (1, 2, 3)]
    comp = W.dropna()
    assert len(comp) == 14 and len(set(range(1, 19)) - set(comp.index)) == 4
    assert int((comp.idxmax(axis=1) == 1).sum()) == 13
    fr = stats.friedmanchisquare(comp[1], comp[2], comp[3])
    pr = [(1, 2), (1, 3), (2, 3)]
    ps = [float(stats.wilcoxon(comp[a] - comp[b]).pvalue) for a, b in pr]
    ph = dict(zip(pr, holm(ps)))
    assert fr.pvalue < 0.05 and ph[(1, 2)] < 0.05 and ph[(1, 3)] < 0.05 and ph[(2, 3)] > 0.05, (fr, ph)
    p12 = S.paired_percent_difference_ci(comp[1].to_numpy(), comp[2].to_numpy())
    p13 = S.paired_percent_difference_ci(comp[1].to_numpy(), comp[3].to_numpy())
    assert p12["lo"] > 0 and p13["lo"] > 0
    for name in ("pcs_to_frac", "pr_zscored"):                                                      # the two checks that agree: Region 1 highest in 13 of 14 mice
        gg = pd.read_csv(SRC / f"groups_{name}_matched.csv").set_index("group")
        assert gg.estimate.idxmax() == 1 and int(gg.loc[1, "n_mice_highest"]) == 13, name
    fa = M.pivot(index="mouse", columns="group", values="fa_dim").dropna()                         # factor analysis does not separate the regions
    assert len(fa) == 14 and stats.friedmanchisquare(fa[1], fa[2], fa[3]).pvalue > 0.05
    gu = pd.read_csv(SRC / "groups_pr_raw_unmatched.csv").set_index("group")                       # with all units (not matched) Region 1 is highest in 16 of 18 mice
    assert gu.estimate.idxmax() == 1 and int(gu.loc[1, "n_mice_highest"]) == 16 and int(gu.n_mice.min()) == 18
    note = (
        "I measured dimensionality as the participation ratio of each region's population activity. For each unit I counted spikes in 50 ms bins "
        "from stimulus to outcome (up to 3 s per trial) and joined all trials of a mouse. I took the covariance between the units and its "
        "eigenvalues, which give the variance along each pattern of units firing together. I used the participation ratio, the "
        "squared sum of the eigenvalues divided by the sum of their squares (Gao et al. 2017; Mazzucato et al. 2016 applied it to binned "
        "single-unit counts). It is about 1 if one pattern carries almost everything and 10 if ten patterns carry equal variance.\n"
        "Within each mouse every region got the same number of units (random subsets, 10 draws, at least 8 units). Four mice with a region under 8 units are left out, which leaves 14. The table is the mean over mice with a "
        "bootstrap 95% CI over mice (10,000 resamples).\n"
        f"I answered Region 1. It had the highest participation ratio in 13 of 14 mice. Within each mouse it was {p12['estimate']:.0f}% higher "
        f"than Region 2 (95% CI {p12['lo']:.0f}% to {p12['hi']:.0f}%) and {p13['estimate']:.0f}% higher than Region 3 (CI {p13['lo']:.0f}% to "
        f"{p13['hi']:.0f}%). The regions differed (Friedman {fmt_p(fr.pvalue)}), and Region 1 differed from each of the others (paired Wilcoxon "
        f"signed-rank tests, Holm {fmt_p(max(ph[(1, 2)], ph[(1, 3)]))} for both). Regions 2 and 3 did not differ (Holm p = {ph[(2, 3)]:.2f}). "
        "The number of components needed for 80% of the variance and the participation ratio of z-scored counts agreed (Region 1 highest in 13 of "
        "14 mice each). Factor analysis, which counts only patterns shared across units, did not separate the regions. Raw counts also reflect "
        "each unit's own spiking variability, so Region 1 may not have richer coordinated activity."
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
    out = Path(P.make_run_dir("working", "q13_answer_table"))
    (out / "q13_table_and_note.txt").write_text(f"source: {SRC}\nchoice {CHOICE}; participation ratio, matched units\nsecond path max abs diff: {chk}\nlaid-out lines: {n_lines}\nrows: {rows}\n\n{note}\n", encoding="utf-8")
    print("OUT", out, "lines", n_lines)
    print(rows)
    print(note)
    if a.write:
        bk = Path("D:/analysis/con2phys/working/answers_live/backups")
        shutil.copyfile(ANS, bk / f"questionnaire_answers_before_q13_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        d = json.loads(ANS.read_text(encoding="utf-8"))
        q = d["questions"].setdefault("13", {})
        q["choice"], q["rows"], q["note"] = CHOICE, rows, note
        tmp = ANS.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ANS)
        import page_questionnaire_draft as PG
        PG.refresh()
        print("written and refreshed; choice", q.get("choice"))


if __name__ == "__main__":
    main()
