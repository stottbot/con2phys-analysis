"""Q7 answer block (choice, table, note) from the saved Q7 unit table, written into knowledge_base/questionnaire_answers.json.

Choice 3 = Region 3. Table = percentage of units that are narrow-spiking (trough-to-peak under 0.40 ms; one cut for all regions), mean over the 18 mice
with a 95% bootstrap CI over mice. Tests on the per-mouse percentages: Friedman across the three regions, then paired Wilcoxon signed-rank tests on
each pair with Holm correction (the mouse is the unit). Positive-going units are left out because their width can only be measured after flipping the waveform.
Trough-to-peak time alone defines the cut; half-width and rate are checked in q07_separating_plane.
Sources: Q7 unit table of q07_fast_spiking_density run 20261018_131747 (waveform measures; no recomputation), q07_separating_plane run 20261201_205002
(the Region 2 boundary and the mixture results), q07_region_tests run 20261201_205702 (second path for the tests). Every claim in the note is asserted.
Second path for the table: the per-mouse percentages are recounted with a plain loop.
Run: python q07_answer_table.py [--write]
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

UT = Path("D:/analysis/con2phys/working/q07_fast_spiking_density/20261018_131747/unit_table.csv")
SP = Path("D:/analysis/con2phys/working/q07_separating_plane/20261201_205002/separating_boundary_by_region.csv")
RT = Path("D:/analysis/con2phys/working/q07_region_tests/20261201_205702/region_tests.csv")
ANS = Path("D:/projects/con2phys/knowledge_base/questionnaire_answers.json")
CHOICE = 3
CUTS_MS = {1: 0.40, 2: 0.40, 3: 0.40}
N_BOOT, SEED = 10000, 0


def per_mouse(D, cuts):
    W = D.assign(n=D.t2p_ms < D.area.map(cuts)).groupby(["mouse", "area"]).n.mean().unstack()
    assert W.shape == (18, 3) and W.notna().all().all(), W.shape
    return W


def region_tests(W):
    """Friedman across Regions, then paired Wilcoxon on each pair with Holm over the three pairs."""
    fr = stats.friedmanchisquare(W[1], W[2], W[3])
    rows = []
    for a, b in ((3, 2), (3, 1), (2, 1)):
        d = (W[a] - W[b]).to_numpy()
        rows.append({"pair": (a, b), "p": float(stats.wilcoxon(d, alternative="two-sided").pvalue), "n_up": int((d > 0).sum()), "n_down": int((d < 0).sum())})
    o = sorted(range(3), key=lambda i: rows[i]["p"])
    run = 0.0
    for rank, i in enumerate(o):
        run = max(run, min(1.0, (3 - rank) * rows[i]["p"]))
        rows[i]["p_holm"] = run
    return float(fr.statistic), float(fr.pvalue), rows


def build():
    U = pd.read_csv(UT)
    assert len(U) == 1449 and U.t2p_ms.notna().all()
    inv = U.inverted.astype(bool)
    assert int(inv.sum()) == 42
    D = U[~inv]
    W = per_mouse(D, CUTS_MS)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, 18, size=(N_BOOT, 18))
    rows, est = [], {}
    for reg in (1, 2, 3):
        v = W[reg].to_numpy() * 100.0
        lo, hi = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
        est[reg] = (v.mean(), lo, hi)
        rows.append([f"{v.mean():.1f}", f"{lo:.1f} to {hi:.1f}", "%"])
    # second path: recount with a plain loop
    chk = 0.0
    for (m, a), d in D.groupby(["mouse", "area"]):
        chk = max(chk, abs(sum(1 for t in d.t2p_ms if t < CUTS_MS[a]) / len(d) - W.loc[m, a]))
    assert chk < 1e-12, chk
    # --- claims in the note ---
    n_top = int((W.idxmax(axis=1) == 3).sum())
    assert est[3][0] > est[2][0] > est[1][0] and n_top >= 12, (est, n_top)
    chi, pf, tt = region_tests(W)
    by = {t["pair"]: t for t in tt}
    assert pf < 0.001 and all(t["p_holm"] < 0.05 for t in tt), (pf, tt)               # Regions differ; every pair, including 3 against 2, passes Holm
    rt = pd.read_csv(RT)                                                               # second path: the separately saved tests (same cut, same method)
    rt = rt[rt.cuts == "one 0.40 ms cut"].set_index("pair")
    for (a, b), t in by.items():
        assert abs(float(rt.loc[f"{a} vs {b}", "wilcoxon_p_holm"]) - t["p_holm"]) < 1e-9, (a, b)
    dd = (W[3] - W[2]).to_numpy() * 100.0
    sp = pd.read_csv(SP).set_index(["region", "measures"])
    r2 = sp.loc[(2, "t2p")]
    assert 0.40 <= r2.t2p_cut_ms_1d <= 0.42 and r2.bic_gain_2_vs_1 > 10                # Region 2: two groups, meeting at about 0.41 ms
    assert sp.loc[(2, "t2p+halfwidth+rate"), "agree_with_1d_cut"] > 0.99               # half-width and rate change almost no labels in Region 2
    assert sp.loc[(3, "t2p"), "bic_gain_2_vs_1"] < 0                                   # Region 3: one group fits better than two
    assert sp.loc[(1, "t2p"), "frac_narrow_pooled"] < 0.06                             # Region 1: only a small narrow group
    for cut in (0.35, 0.45):                                                           # also highest at the other two cuts
        Wc = per_mouse(D, {1: cut, 2: cut, 3: cut})
        assert Wc.mean().idxmax() == 3, cut
        assert {t["pair"]: t for t in region_tests(Wc)[2]}[(3, 2)]["p_holm"] < 0.05, cut
    Wi = per_mouse(U, CUTS_MS)                                                         # with the positive-going units kept in (the unit table holds their width after flipping)
    assert Wi.mean().idxmax() == 3 and all(t["p_holm"] < 0.05 for t in region_tests(Wi)[2])
    note = (
        "I took \"fast-spiking interneurons\" to mean narrow-spiking units, and \"density\" to mean their share of the units recorded in a region. "
        "For each unit I took the mean waveform on its best channel, interpolated it to a finer time grid, and measured the time from the trough to the "
        "following peak. I called a unit narrow-spiking if that time was under 0.40 ms. I left out 42 of 1,449 units with a positive-going waveform. "
        "Their width can only be measured after flipping the waveform, and I did not treat that as the same measure. Keeping them in did not change "
        "the result.\n"
        "I chose the cut from Region 2. A two-group Gaussian mixture fitted to its trough-to-peak times put the boundary at about 0.41 ms, and adding "
        "half-width and firing rate changed almost no labels. Region 3 did not split into two groups and Region 1 had only a small narrow group, so I "
        "used the same cut for all three regions.\n"
        "For each mouse I took the percentage of units in each region that were narrow-spiking (18 values per region). The table shows the mean of "
        "those values. The 95% CI is a percentile bootstrap over mice (10,000 resamples). I compared regions across mice with a Friedman test, then "
        "paired Wilcoxon signed-rank tests with Holm correction.\n"
        f"Region 3 had the highest percentage, and it was the highest region in {n_top} of 18 mice. The regions differed (Friedman p < 0.001). "
        f"Region 3 was higher than Region 2 by {dd.mean():.0f} percentage points (Holm p = {by[(3, 2)]['p_holm']:.3f}) and higher than Region 1 "
        f"(Holm p = {by[(3, 1)]['p_holm']:.3f}). To check that this did not depend on the exact cut, I repeated it with 0.35 ms and with 0.45 ms in "
        "place of 0.40 ms. Region 3 was still the highest and still above Region 2."
    )
    spaced = note.replace("\n", "\n\n")                                                # a blank line between paragraphs when the box has room for it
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
    out = Path(P.make_run_dir("working", "q07_answer_table"))
    (out / "q07_table_and_note.txt").write_text(f"source: {UT}, {SP}, {RT}\nchoice {CHOICE}; cuts {CUTS_MS} ms\nsecond path max abs diff: {chk}\nlaid-out lines: {n_lines}\nrows: {rows}\n\n{note}\n", encoding="utf-8")
    print("OUT", out, "lines", n_lines)
    print(rows)
    print(note)
    if a.write:
        bk = Path("D:/analysis/con2phys/working/answers_live/backups")
        shutil.copyfile(ANS, bk / f"questionnaire_answers_before_q7_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        d = json.loads(ANS.read_text(encoding="utf-8"))
        q = d["questions"].setdefault("7", {})
        q["choice"], q["rows"], q["note"] = CHOICE, rows, note
        tmp = ANS.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ANS)
        import page_questionnaire_draft as PG
        PG.refresh()
        print("written and refreshed; choice", q.get("choice"))


if __name__ == "__main__":
    main()
