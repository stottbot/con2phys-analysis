"""Q4 answer table: reads the saved run tables, checks them by a second path, and writes the answer block (table and method note).

The table and note report the +-100 ms spike-train cross-correlation strength of every within-region pair (Wilson and McNaughton 1994), with slow
shared rate changes removed by a flank baseline (the centre-versus-flanking idea of Mizuseki and Buzsaki 2014):
strength = (spike pairs within +-100 ms minus the mean of the pairs expected from the 100-300 ms flanks each side) / sqrt(n_i n_j).
Source: q04_alt_crosscorr run 20261201_174311, column mean_strength_flank; the slow-removed count correlation run is read for the closing sentence of the note.
Second path: per_mouse.csv means and within-mouse differences must equal the saved group and paired estimates (1e-9).
CHOICE = 3 is the region reported as the answer; the script asserts that the saved tables support it (highest estimate, confidence intervals above zero).
Run: python q04_answer_table.py [--write]     (--write backs up and updates the answers file, then refreshes the questionnaire page)
"""
import argparse
import datetime
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_paths as P  # noqa: E402

RUN = Path("D:/analysis/con2phys/working/q04_alt_crosscorr/20261201_174311")
COL = "mean_strength_flank"
ANS = Path("D:/projects/con2phys/knowledge_base/questionnaire_answers.json")
CHOICE = 3


def fmt(v):
    return f"{v:.3f}"


def build():
    g = pd.read_csv(RUN / f"groups_{COL}.csv").set_index("group")
    pm = pd.read_csv(RUN / "per_mouse.csv")
    chk = {a: abs(float(pm.loc[pm.group == a, COL].mean()) - float(g.loc[a, "estimate"])) for a in (1, 2, 3)}
    assert max(chk.values()) < 1e-9, chk
    assert int(g["n_nan"].sum()) == 0 and int(g["n_mice"].min()) == 18, g[["n_mice", "n_nan"]]
    rows = [[fmt(g.loc[a, "estimate"]), f"{fmt(g.loc[a, 'lo'])} - {fmt(g.loc[a, 'hi'])}", "excess pairs"] for a in (1, 2, 3)]
    top = {a: int(g.loc[a, "n_mice_highest"]) for a in (1, 2, 3)}
    pr = pd.read_csv(RUN / f"paired_{COL}.csv").set_index(["a", "b"])
    wide = pm.pivot(index="mouse", columns="group", values=COL)
    d = {}
    for a, b in ((3, 2), (3, 1), (2, 1)):
        est = float(pr.loc[(a, b), "mean_a_minus_b"])
        chk[f"paired_{a}_minus_{b}"] = abs(float((wide[a] - wide[b]).mean()) - est)
        assert chk[f"paired_{a}_minus_{b}"] < 1e-9, chk
        d[(a, b)] = (est, float(pr.loc[(a, b), "lo"]), float(pr.loc[(a, b), "hi"]))
    import con2phys_stats as S
    pct = {k: S.paired_percent_difference_ci(wide[k[0]], wide[k[1]]) for k in ((3, 2), (3, 1))}
    assert all(v["lo"] > 0 for v in pct.values()), pct          # "neither CI included zero" in the note
    assert all(d[k][1] > 0 for k in d), d
    assert g["estimate"].idxmax() == 3 and g["estimate"].idxmin() == 1 and top[1] == 0, (g["estimate"].to_dict(), top)
    S = Path("D:/analysis/con2phys/working/q04_alt_slow_removed/20261201_175026")
    sg = pd.read_csv(S / "groups_mean_r_slow_0p5s.csv").set_index("group")["estimate"]
    s32 = pd.read_csv(S / "paired_mean_r_slow_0p5s.csv").set_index(["a", "b"]).loc[(3, 2)]
    assert sg[3] > sg[2] > sg[1] and s32["lo"] < 0 < s32["hi"], (sg.to_dict(), s32.to_dict())
    note = (
        "The question does not define \"pairwise spike train interactions\". I used the cross-correlogram of spike trains within 100 ms, a measure used for "
        "pairwise interactions at this timescale before (Wilson and McNaughton 1994). For every pair of units in a region, I counted the spike pairs (one "
        "from each unit) under 100 ms apart.\n\n"
        "Two units can also fire close together just because their rates rise and fall together slowly. To leave that out, I subtracted the count "
        "expected from the adjacent time windows (100-300 ms on either side), similar to the synchrony index of Mizuseki and Buzsaki (2014). Strength is this "
        "excess divided by the square root of the product of the two units' spike counts. x is the mean strength over all pairs for one mouse and region. "
        "The table shows the mean of x across the 18 mice (95% bootstrap CI over mice).\n\n"
        f"Region 3 was strongest and Region 1 weakest. Comparing brain regions within each mouse, Region 3 averaged {pct[(3, 2)]['estimate']:.0f}% higher than Region 2 and "
        f"{pct[(3, 1)]['estimate']:.0f}% higher than Region 1, and neither CI included zero. It was highest in {top[3]} of 18 mice. A second measure, the correlation "
        "of spike counts in 100 ms bins with slow rate changes removed, gave the same order, but Regions 3 and 2 were not clearly different there.\n\n"
        "Code (obs, adjacent: spike pairs within 100 ms and expected from the adjacent windows; n1, n2: spike counts):\n"
        "strength = (obs - adjacent) / np.sqrt(n1 * n2)   # one value per pair of units\n"
        "x[mouse] = strength.mean()   # then the mean and bootstrap CI over mice"
    )
    return rows, note, chk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows, note, chk = build()
    out = Path(P.make_run_dir("working", "q04_answer_table"))
    (out / "q04_table_and_note.txt").write_text(f"source: {RUN} column {COL}\nsecond path abs diffs: {chk}\nrows: {rows}\n\n{note}\n", encoding="utf-8")
    print("OUT", out)
    print(rows)
    print(note)
    if a.write:
        bk = Path("D:/analysis/con2phys/working/answers_live/backups")
        shutil.copyfile(ANS, bk / f"questionnaire_answers_before_q4_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        d = json.loads(ANS.read_text(encoding="utf-8"))
        q = d["questions"].setdefault("4", {})
        q["choice"], q["rows"], q["note"] = CHOICE, rows, note
        tmp = ANS.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ANS)
        import page_questionnaire_draft as PG
        PG.refresh()
        print("written and refreshed; choice", q.get("choice"))


if __name__ == "__main__":
    main()
