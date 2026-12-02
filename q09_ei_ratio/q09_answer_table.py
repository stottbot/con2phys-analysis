"""Q9 answer block (choice, table, note) from the saved Q9 run, written into knowledge_base/questionnaire_answers.json.

Choice 1 = Region 1 (the region with the most relative excitation = the lowest aperiodic exponent). Table = LFP aperiodic exponent (30-70 Hz fit) per region,
mean over the 18 mice with the run's 95% bootstrap CI over mice. The spike-based ratio (broad / narrow units) is measured too and is the second measure.
The LFP exponent is primary because it uses every LFP channel and does not depend on sorting units into cell types.
Source: q09_ei_ratio run 20261018_132554 (a run without the mains notch and LFP cleaning; its Q7 unit table is run 20261018_131747 with the 0.40 ms narrow cut).
Tests on the per-mouse exponents: Friedman across regions, then paired Wilcoxon signed-rank tests with Holm correction. Every claim in the note is asserted.
Second path: the per-mouse values are averaged again and compared with the saved group estimates.
Run: python q09_answer_table.py [--write]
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

SRC = Path("D:/analysis/con2phys/working/q09_ei_ratio/20261018_132554")
ANS = Path("D:/projects/con2phys/knowledge_base/questionnaire_answers.json")
CHOICE = 1
PRIMARY = "lfp_exponent"


def tests(W):
    fr = stats.friedmanchisquare(W[1], W[2], W[3])
    rows = []
    for a, b in ((1, 2), (1, 3), (2, 3)):
        d = (W[a] - W[b]).to_numpy()
        rows.append({"pair": (a, b), "p": float(stats.wilcoxon(d, alternative="two-sided").pvalue), "n_lower": int((d < 0).sum()), "n_higher": int((d > 0).sum()), "mean_diff": float(d.mean())})
    o = sorted(range(3), key=lambda i: rows[i]["p"])
    run = 0.0
    for rank, i in enumerate(o):
        run = max(run, min(1.0, (3 - rank) * rows[i]["p"]))
        rows[i]["p_holm"] = run
    return float(fr.statistic), float(fr.pvalue), rows


def build():
    rc = json.loads((SRC / "receipt.json").read_text(encoding="utf-8"))
    cfg = rc["config"]
    assert (cfg["fs"], cfg["nperseg_s"], cfg["fit_lo_hz"], cfg["fit_hi_hz"], cfg["notch_bands_hz"], cfg["n_boot"], cfg["mice"]) == (500.0, 2.0, 30.0, 70.0, "49-51,59-61", 10000, "")
    assert "20261018_131747" in rc["q07_unit_table_used"] and rc["second_path_max_abs_diff_exponent_manual_fft_vs_welch"] < 1e-3
    pm = pd.read_csv(SRC / "per_mouse.csv")
    assert pm.mouse.nunique() == 18
    g = pd.read_csv(SRC / f"groups_{PRIMARY}.csv").set_index("group")
    W = pm.pivot(index="mouse", columns="group", values=PRIMARY)
    chk = max(abs(float(W[r].mean()) - float(g.loc[r, "estimate"])) for r in (1, 2, 3))          # second path: the per-mouse values reproduce the saved estimates
    assert chk < 1e-9 and int(g[["n_nan"]].sum().iloc[0]) == 0, chk
    rows = [[f"{g.loc[r, 'estimate']:.2f}", f"{g.loc[r, 'lo']:.2f} to {g.loc[r, 'hi']:.2f}", "exponent"] for r in (1, 2, 3)]
    # --- claims in the note ---
    assert int(g.loc[1, "n_mice_lowest"]) == 18 and int(g.loc[1, "n_mice_lowest_tied"]) == 0       # Region 1 has the lowest exponent in all 18 mice
    chi, pf, tt = tests(W)
    by = {t["pair"]: t for t in tt}
    assert pf < 0.001 and by[(1, 2)]["p_holm"] < 0.001 and by[(1, 3)]["p_holm"] < 0.001, (pf, tt)
    U7 = pd.read_csv(rc["q07_unit_table_used"])
    assert len(U7) == 1449 and (U7.is_narrow_cutoff.astype(bool) == (U7.t2p_ms < 0.40)).all()      # (it includes the 42 positive-going units the Q7 answer left out, so the note does not say "as in Q7")
    assert by[(2, 3)]["p_holm"] > 0.05, by[(2, 3)]                                                 # Regions 2 and 3 are not separated
    for name in ("lfp_exponent_robust", "lfp_exponent_fit_40-90", "lfp_exponent_fit_20-50", "lfp_exponent_fit_10-40"):   # lowest in all 18 mice with a robust fit and every other fit range
        t = pd.read_csv(SRC / f"groups_{name}.csv").set_index("group")
        assert int(t.loc[1, "n_mice_lowest"]) == 18, name
    sp = pd.read_csv(SRC / "groups_log10_count_ratio_cutoff_pseudo.csv").set_index("group")        # the spike-based ratio agrees on the order
    assert sp["estimate"].idxmax() == 1 and sp.loc[1, "estimate"] > sp.loc[2, "estimate"] > sp.loc[3, "estimate"] and int(sp.loc[1, "n_mice_highest"]) == 15
    note = (
        "Excitation and inhibition cannot be measured directly from these recordings, so I used two indirect measures. My primary one is the slope "
        "of the LFP power spectrum. Excitatory (AMPA) currents decay faster than inhibitory (GABA-A) currents, so more excitation puts relatively "
        "more power at higher frequencies and flattens the spectrum. Gao et al. (2017) showed this in a model for the range 30 to 70 Hz, and found "
        "support for it in rat and monkey recordings. I report the slope as an exponent. A lower exponent means a flatter spectrum, which I read as more excitation. I "
        "made this the primary measure because it uses every LFP channel and does not depend on sorting units into cell types.\n"
        "For each channel I computed the power spectrum (Welch's method, 2 s windows) and fitted a straight line to log power against log frequency "
        "from 30 to 70 Hz, leaving out 49-51 and 59-61 Hz because of line noise. The exponent is minus the slope. For each mouse I took the mean "
        "over the channels in each region. The table shows the mean over the 18 mice, with a percentile bootstrap 95% CI over mice (10,000 "
        "resamples). I compared regions with a Friedman test, then paired Wilcoxon signed-rank tests with Holm correction.\n"
        "My second measure is the ratio of broad-spiking to narrow-spiking units. Narrow spikes mark putative inhibitory interneurons and broad "
        "spikes putative excitatory cells (Barthó et al. 2004), so a higher ratio means more excitatory units per inhibitory unit. Narrow meant a "
        "trough-to-peak time under 0.40 ms. I used it only as a check, because it counts cells, not synaptic drive.\n"
        "Region 1 had the lowest exponent in all 18 mice, so I answered Region 1. It differed from Region 2 and from Region 3 (Friedman p < 0.001; "
        "Holm p < 0.001 for both). Regions 2 and 3 did not differ. Region 1 was also lowest with a "
        "robust fit and with three other fit ranges. The unit ratio agreed. It was highest in Region 1, then Region 2, then Region 3."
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
    out = Path(P.make_run_dir("working", "q09_answer_table"))
    (out / "q09_table_and_note.txt").write_text(f"source: {SRC}\nchoice {CHOICE}; primary {PRIMARY}\nsecond path max abs diff: {chk}\nlaid-out lines: {n_lines}\nrows: {rows}\n\n{note}\n", encoding="utf-8")
    print("OUT", out, "lines", n_lines)
    print(rows)
    print(note)
    if a.write:
        bk = Path("D:/analysis/con2phys/working/answers_live/backups")
        shutil.copyfile(ANS, bk / f"questionnaire_answers_before_q9_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        d = json.loads(ANS.read_text(encoding="utf-8"))
        q = d["questions"].setdefault("9", {})
        q["choice"], q["rows"], q["note"] = CHOICE, rows, note
        tmp = ANS.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ANS)
        import page_questionnaire_draft as PG
        PG.refresh()
        print("written and refreshed; choice", q.get("choice"))


if __name__ == "__main__":
    main()
