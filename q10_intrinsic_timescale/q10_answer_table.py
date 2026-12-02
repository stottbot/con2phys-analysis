"""Q10 answer block (choice, table, note) from the saved Q10 run, written into knowledge_base/questionnaire_answers.json.

Choice 3 = Region 3 (the shortest timescale). Table = median tau (ms) of a mouse's valid units, mean over mice with the run's 95% bootstrap CI over mice,
pre-stimulus baseline (trial start to stimulus start). Region 2 has no value in 2 of 18 mice (no unit gave a valid fit); that is stated in the note.
Source: q10_intrinsic_timescale run 20261018_131821 and its sweeps. Every claim in the note is asserted.
Tests: Friedman on the mice with all three regions, paired Wilcoxon on the mice with both regions of a pair, Holm over three pairs.
Percent differences: geometric mean of the within-mouse ratios (con2phys_stats.paired_percent_difference_ci).
Second path: the per-mouse values are averaged again and compared with the saved group estimates.
Citations: Murray et al. 2014 (intrinsic timescales), Gao et al. 2020 (the definition of tau), Zeraati et al. 2023 (bias of the sample autocorrelation).
Run: python q10_answer_table.py [--write]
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

SRC = Path("D:/analysis/con2phys/working/q10_intrinsic_timescale/20261018_131821")
WORK = Path("D:/analysis/con2phys/working")
ANS = Path("D:/projects/con2phys/knowledge_base/questionnaire_answers.json")
CHOICE = 3
COL, BASE = "tau_ms_median_valid", "prestim"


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
    assert (cfg["baselines"].split(",")[0], cfg["acg_bin_s"], cfg["acg_max_lag_s"], cfg["acg_fit_start_s"], cfg["r2_min"], cfg["tau_min_s"], cfg["tau_max_s"], cfg["n_boot"], cfg["mice"]) \
        == ("prestim", 0.005, 0.25, 0.01, 0.5, 0.003, 0.9, 10000, "")
    assert rc["second_path_max_abs_diff_acg_pairs_bruteforce"] < 1e-9
    pm = pd.read_csv(SRC / "per_mouse_all.csv")
    d = pm[pm.baseline == BASE]
    W = d.pivot(index="mouse", columns="group", values=COL)
    g = pd.read_csv(SRC / f"groups_tau_ms_{'median_valid'}_{BASE}.csv").set_index("group")
    assert W.shape == (18, 3)
    chk = max(abs(float(W[r].mean()) - float(g.loc[r, "estimate"])) for r in (1, 2, 3))          # second path: the per-mouse values reproduce the saved estimates
    assert chk < 1e-6, chk
    rows = [[f"{g.loc[r, 'estimate']:.0f}", f"{g.loc[r, 'lo']:.0f} to {g.loc[r, 'hi']:.0f}", "ms"] for r in (1, 2, 3)]
    # --- claims in the note ---
    n_nan2 = int(W[2].isna().sum())
    assert n_nan2 == 2 and W[1].notna().all() and W[3].notna().all()
    comp = W.dropna()
    assert len(comp) == 16 and int((comp.idxmin(axis=1) == 3).sum()) == 15                        # Region 3 shortest in 15 of the 16 mice with all three Regions
    assert int((W[3] < W[1]).sum()) == 18                                                         # and below Region 1 in every one of the 18 mice
    fr = stats.friedmanchisquare(comp[1], comp[2], comp[3])
    assert fr.pvalue < 0.001, fr
    pairs, pcts = [(3, 1), (3, 2), (1, 2)], {}
    ps = []
    for a, b in pairs:
        x = W[[a, b]].dropna()
        ps.append(float(stats.wilcoxon(x[a] - x[b]).pvalue))
        if (a, b) != (1, 2):
            pcts[(a, b)] = S.paired_percent_difference_ci(x[a].to_numpy(), x[b].to_numpy())        # percent that Region 3 (a) is above b within each mouse: negative = shorter
    ph = dict(zip(pairs, holm(ps)))
    assert ph[(3, 1)] < 0.001 and ph[(3, 2)] < 0.001 and ph[(1, 2)] > 0.5, ph                   # Region 3 differs from both (the note says Holm p < 0.001 for both); Regions 1 and 2 do not differ
    for (a, b), t in pcts.items():
        assert t["hi"] < 0, (a, b, t)                                                              # both CIs exclude zero (Region 3 shorter)
    p1, p2 = pcts[(3, 1)], pcts[(3, 2)]
    # the other baseline and the sweeps: Region 3 has the lowest mean and the most "shortest" mice every time
    alt = pd.read_csv(SRC / "groups_tau_ms_median_valid_iti.csv").set_index("group")
    assert alt.estimate.idxmin() == 3
    folders = sorted(glob.glob(str(WORK / "q10_intrinsic_timescale_sweep_*"))) + [str(WORK / "q10_intrinsic_timescale_alt_dupsremoved")]
    assert len(folders) == 13
    for f in folders:
        r = sorted(glob.glob(f + "/2*"))[-1]
        t = pd.read_csv(r + f"/groups_tau_ms_median_valid_{BASE}.csv").set_index("group")
        assert t.estimate.idxmin() == 3 and int(t.n_mice_lowest.idxmax()) == 3, f
    u = pd.read_csv(SRC / "unit_acg_fits.csv")
    u = u[u.baseline == BASE]
    valid = u.groupby("area").valid.mean() * 100
    assert valid[2] < 25 and valid[1] > 60 and valid[3] > 55, valid.to_dict()                     # Region 2: about 19% of units gave a valid fit
    note = (
        "I measured the intrinsic timescale as defined in Gao et al. (2020), following Murray et al. (2014). It is the time constant (tau) of an "
        "exponential decay fitted to a unit's autocorrelogram. Tau is how long a unit's firing stays correlated with its own earlier firing.\n"
        "I took baseline to be the time from trial start to stimulus onset. For each unit I made an autocorrelogram of its baseline "
        "spikes (5 ms bins, lags up to 250 ms), using only pairs of spikes from the same baseline period. I fitted an exponential decay plus a "
        "constant from 10 ms onward. I kept a fit if R squared was at least 0.5, the fitted curve was decaying, and tau was between 3 and 900 ms. "
        "For each mouse I took the median tau over the units I kept in each region. The table is the mean over mice, with a bootstrap "
        "95% CI over mice (10,000 resamples).\n"
        "Region 3 had the shortest tau, so I answered Region 3. Its tau was shorter than Region 1's in all 18 mice, and the shortest of the "
        f"three in 15 of the 16 mice with a value for every region. Within each mouse it was {-p1['estimate']:.0f}% shorter than Region 1's "
        f"(95% CI {-p1['hi']:.0f}% to {-p1['lo']:.0f}%) and {-p2['estimate']:.0f}% shorter than Region 2's (CI {-p2['hi']:.0f}% to {-p2['lo']:.0f}%). "
        "The regions differed (Friedman p < 0.001), and Region 3 differed from each of the others (paired Wilcoxon signed-rank tests, Holm p < 0.001 "
        "for both). Its tau was still the shortest with an inter-trial baseline and with every fit setting I varied. Only about a fifth of "
        "Region 2's units gave a fit I kept, and two mice had no Region 2 value. Fitting the autocorrelogram directly can bias tau (Zeraati et al. 2023). "
        "I have never calculated tau before, and I do not know what checks to run."
    )
    spaced = note.replace("\n", "\n\n")                                                          # a blank line between paragraphs when the box has room for it
    if len(NL.layout_note(spaced).split("\n")) <= 18:
        note = spaced
    n_lines = len(NL.layout_note(note).split("\n"))
    assert n_lines <= 18, n_lines
    return rows, note, chk, n_lines, (p1, p2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows, note, chk, n_lines, pc = build()
    out = Path(P.make_run_dir("working", "q10_answer_table"))
    (out / "q10_table_and_note.txt").write_text(f"source: {SRC}\nchoice {CHOICE}; {COL} {BASE}\nsecond path max abs diff: {chk}\nlaid-out lines: {n_lines}\nrows: {rows}\npercent (3 vs 1, 3 vs 2): {pc}\n\n{note}\n", encoding="utf-8")
    print("OUT", out, "lines", n_lines)
    print(rows)
    print(note)
    if a.write:
        bk = Path("D:/analysis/con2phys/working/answers_live/backups")
        shutil.copyfile(ANS, bk / f"questionnaire_answers_before_q10_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        d = json.loads(ANS.read_text(encoding="utf-8"))
        q = d["questions"].setdefault("10", {})
        q["choice"], q["rows"], q["note"] = CHOICE, rows, note
        tmp = ANS.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ANS)
        import page_questionnaire_draft as PG
        PG.refresh()
        print("written and refreshed; choice", q.get("choice"))


if __name__ == "__main__":
    main()
