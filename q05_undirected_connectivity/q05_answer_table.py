"""Builds the Q5 answer block (choice, table, note) from a saved q05_lfp_wpli.py run and writes it into questionnaire_answers.json (with --write).

Choice 2 = "Brain area 1 <-> Brain area 3". The measure is the weighted phase-lag index (wPLI; Vinck et al. 2011), chosen because it ignores zero-lag
coupling from a shared source or reference.
Source: broadband 1-100 Hz wPLI per mouse and region pair (channels with outlier power dropped and averaged, artifact windows left out, mains notched).
Table = mean wPLI over the 18 mice with the run's 95% bootstrap CI. Second path: per_mouse.csv means and within-mouse differences must equal the saved
group and paired estimates (1e-9). Every claim the note's wording depends on is asserted from the run's tables.
Citations: Vinck et al. 2011; Nolte et al. 2004 (the imaginary coherency, as described in Vinck et al. 2011); Catanese, Carmichael and van der Meer 2016
(band definitions).
Run: python q05_answer_table.py [--write]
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

RUN = Path("D:/analysis/con2phys/working/q05_lfp_wpli/20261201_190937")
ANS = Path("D:/projects/con2phys/knowledge_base/questionnaire_answers.json")
CHOICE = 2
COL = "wpli_broad_1_100"
PAIRS = ["1-2", "1-3", "2-3"]


def fmt(v):
    return f"{v:.3f}"


def build():
    g = pd.read_csv(RUN / f"groups_{COL}.csv").set_index("group").loc[PAIRS]
    pm = pd.read_csv(RUN / "per_mouse.csv")
    chk = {p: abs(float(pm.loc[pm.group == p, COL].mean()) - float(g.loc[p, "estimate"])) for p in PAIRS}
    assert max(chk.values()) < 1e-9, chk
    assert int(g["n_nan"].sum()) == 0 and int(g["n_mice"].min()) == 18
    rows = [[fmt(g.loc[p, "estimate"]), f"{fmt(g.loc[p, 'lo'])} - {fmt(g.loc[p, 'hi'])}", "wPLI"] for p in PAIRS]
    top = {p: int(g.loc[p, "n_mice_highest"]) for p in PAIRS}
    pr = pd.read_csv(RUN / f"paired_{COL}.csv").set_index(["a", "b"])
    wide = pm.pivot(index="mouse", columns="group", values=COL)
    d = {}
    for a, b in (("1-3", "2-3"), ("1-3", "1-2")):
        est = float(pr.loc[(a, b), "mean_a_minus_b"])
        chk[f"paired_{a}_minus_{b}"] = abs(float((wide[a] - wide[b]).mean()) - est)
        assert chk[f"paired_{a}_minus_{b}"] < 1e-9, chk
        d[(a, b)] = (est, float(pr.loc[(a, b), "lo"]), float(pr.loc[(a, b), "hi"]))
    assert all(d[k][1] > 0 for k in d), d                                      # 1-3 above both others, CIs exclude zero
    assert g["estimate"].idxmax() == "1-3" and g["estimate"].idxmin() == "1-2", g["estimate"].to_dict()
    sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
    import con2phys_stats as S
    pct = {k: S.paired_percent_difference_ci(wide[k[0]], wide[k[1]]) for k in (("1-3", "2-3"), ("1-3", "1-2"))}
    assert pct[("1-3", "1-2")]["lo"] > 0 and pct[("1-3", "2-3")]["estimate"] > 0
    assert pct[("1-3", "2-3")]["lo"] < 0, "the wording below reports a CI that includes zero; revise the wording if this changes"
    # gamma bands agree; theta does not separate the pairs (stated in the note)
    for band in ("wpli_lowgamma_45_65", "wpli_highgamma_70_90"):
        gb = pd.read_csv(RUN / f"groups_{band}.csv").set_index("group")["estimate"]
        pb = pd.read_csv(RUN / f"paired_{band}.csv").set_index(["a", "b"])
        assert gb.idxmax() == "1-3" and pb.loc[("1-3", "2-3"), "lo"] > 0 and pb.loc[("1-3", "1-2"), "lo"] > 0, band
    pt = pd.read_csv(RUN / "paired_wpli_theta_7_10.csv").set_index(["a", "b"])
    assert pt.loc[("1-3", "2-3"), "lo"] < 0 < pt.loc[("1-3", "2-3"), "hi"] and pt.loc[("1-3", "1-2"), "lo"] < 0 < pt.loc[("1-3", "1-2"), "hi"], "theta separates pairs"
    mt = pd.read_csv("D:/analysis/con2phys/working/lfp_notched_v1/mains_table.csv")
    n50, n60, n0 = int((mt.mains_hz == 50).sum()), int((mt.mains_hz == 60).sum()), int((mt.mains_hz == 0).sum())
    assert n50 + n60 + n0 == 18, (n50, n60, n0)
    ic = pd.read_csv(RUN / "groups_icoh_broad_1_100.csv").set_index("group")
    icp = pd.read_csv(RUN / "paired_icoh_broad_1_100.csv").set_index(["a", "b"])
    assert ic["estimate"].idxmax() == "1-3" and icp.loc[("1-3", "2-3"), "lo"] > 0 and icp.loc[("1-3", "1-2"), "lo"] > 0
    icd = float(icp.loc[("1-3", "2-3"), "mean_a_minus_b"])
    ic_lo, ic_hi = float(icp.loc[("1-3", "2-3"), "lo"]), float(icp.loc[("1-3", "2-3"), "hi"])
    note = (
        "The question does not define \"undirected functional connectivity\". I took it to mean how consistently the LFPs of two regions keep a fixed "
        "timing offset (a stable phase relationship), without saying which region leads. I measured it with the weighted phase-lag index (wPLI; Vinck et al. 2011).\n"        "I chose the wPLI because coherence can be inflated when one source reaches both recording sites with no delay (volume conduction or a shared "
        "reference), a real risk when recording sites are close together (Nolte et al. 2004; Vinck et al. 2011); in the rat, for example, gamma in the ventral striatum LFP is largely volume conducted from the adjacent piriform cortex (Carmichael et al. 2017, 2019). The wPLI uses only the delayed part of the coupling, so a shared "
        "source cannot create it (Vinck et al. 2011). The cost is that it ignores coupling at exactly zero delay.\n"
        "For each mouse and region, I dropped channels with outlier 1-100 Hz power, averaged the rest, notched out mains line noise and its harmonics "
        f"({n50} mice had 50 Hz, {n60} had 60 Hz, {n0} had none, found from each mouse's spectrum), and cut the signal into "
        "2 s windows (50% overlap), leaving out windows with outlier broadband power. The wPLI was computed at each frequency and averaged over 1-100 Hz. "
        "The table shows the mean across the 18 mice (95% bootstrap CI over mice).\n"
        f"Regions 1 and 3 had the strongest wPLI: within each mouse it averaged {pct[('1-3', '2-3')]['estimate']:.0f}% higher than for Regions 2 and 3 (95% CI "
        f"{pct[('1-3', '2-3')]['lo']:.0f}% to {pct[('1-3', '2-3')]['hi']:.0f}%) and {pct[('1-3', '1-2')]['estimate']:.0f}% higher than for Regions 1 and 2, and it was the highest pair in {top['1-3']} of 18 mice. The same held in low and high gamma "
        "(45-65 and 70-90 Hz; band definitions from Catanese et al. 2016), but not in theta (7-10 Hz), where the pairs were not clearly different. "
        "Imaginary coherence (Nolte et al. 2004) gave the same answer. I computed the wPLI in Python (my own code on SciPy's Fourier transforms) and confirmed "
        "it with the FieldTrip implementation in MATLAB (Oostenveld et al. 2011)."
    )
    return rows, note, chk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows, note, chk = build()
    out = Path(P.make_run_dir("working", "q05_answer_table"))
    (out / "q05_table_and_note.txt").write_text(f"source: {RUN} column {COL}\nchoice {CHOICE}\nsecond path abs diffs: {chk}\nrows: {rows}\n\n{note}\n", encoding="utf-8")
    print("OUT", out)
    print(rows)
    print(note)
    if a.write:
        bk = Path("D:/analysis/con2phys/working/answers_live/backups")
        shutil.copyfile(ANS, bk / f"questionnaire_answers_before_q5_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        d = json.loads(ANS.read_text(encoding="utf-8"))
        q = d["questions"].setdefault("5", {})
        q["choice"], q["rows"], q["note"] = CHOICE, rows, note
        tmp = ANS.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ANS)
        import page_questionnaire_draft as PG
        PG.refresh()
        print("written and refreshed; choice", q.get("choice"))


if __name__ == "__main__":
    main()
