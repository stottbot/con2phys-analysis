"""Q8 answer block (choice, table, note) from the saved Q8 run, written into knowledge_base/questionnaire_answers.json.

Choice 3 = Region 3. Table = pairwise phase consistency (PPC) per region, mean over the 17 mice with the run's 95% bootstrap CI over mice
(high 4-10 Hz power epochs only; reference = the strongest 4-10 Hz channel of the unit's own region). PPC is used because, unlike the vector length,
it is not inflated by units with few spikes (Vinck et al.).
Source: q08_phase_locking run 20261018_132204 (a run without the mains notch and LFP cleaning; mouse 2 is excluded for its LFP clock offset).
Tests on the per-mouse values: Friedman across regions, then paired Wilcoxon signed-rank tests with Holm correction. Every claim in the note is asserted.
Second path: the per-mouse values are averaged again and compared with the saved group estimates.
Run: python q08_answer_table.py [--write]
"""
import argparse
import datetime
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_paths as P  # noqa: E402
import note_layout as NL  # noqa: E402
import q07_answer_table as Q7  # noqa: E402  (region_tests: Friedman, then Holm-corrected Wilcoxon)

SRC = Path("D:/analysis/con2phys/working/q08_phase_locking/20261018_132204")
ANS = Path("D:/projects/con2phys/knowledge_base/questionnaire_answers.json")
CHOICE = 3
REF, VAR = "strongest_channel", "epochs_p75"


def build():
    rc = json.loads((SRC / "receipt.json").read_text(encoding="utf-8"))
    cfg = rc["config"]
    assert (cfg["band_lo"], cfg["band_hi"], cfg["min_epoch_s"], cfg["min_spikes"], cfg["max_channels"], cfg["lfp_policy"]) == (4.0, 10.0, 0.25, 50, 12, "exclude")
    assert cfg["power_pcts"].split(",")[0] == "75" and cfg["n_boot"] == 10000 and cfg["mice"] == ""
    assert rc["second_path_max_abs_diff_ppc_closed_form_vs_pairwise"] < 1e-12
    assert any("mouse 2: LFP clock offset 6.5 s; mouse excluded from Q8" in w for w in rc["warnings"])
    pm_all = pd.read_csv(SRC / "per_mouse_all.csv")
    pm = pm_all[(pm_all.reference == REF) & (pm_all.variant == VAR)]
    assert pm.mouse.nunique() == 17 and 2 not in set(pm.mouse)
    n_used, n_all = int(pm.n_units.sum()), int(pm.n_units_all.sum())
    assert (n_used, n_all) == (1366, 1370)
    g = pd.read_csv(SRC / f"groups_ppc_{REF}_{VAR}.csv").set_index("group")
    W = pm.pivot(index="mouse", columns="group", values="ppc")
    chk = max(abs(float(W[r].mean()) - float(g.loc[r, "estimate"])) for r in (1, 2, 3))          # second path: the per-mouse values reproduce the saved estimates
    assert chk < 1e-9, chk
    rows = [[f"{g.loc[r, 'estimate']:.4f}", f"{g.loc[r, 'lo']:.4f} to {g.loc[r, 'hi']:.4f}", "PPC"] for r in (1, 2, 3)]
    # --- claims in the note ---
    assert int(g.loc[3, "n_mice_highest"]) == 17
    chi, pf, tt = Q7.region_tests(W)
    by = {t["pair"]: t for t in tt}
    assert pf < 0.001 and by[(3, 2)]["p_holm"] < 0.001 and by[(3, 1)]["p_holm"] < 0.001, (pf, tt)
    for name in (f"plv_{REF}_{VAR}", f"frac_sig_{REF}_{VAR}", f"ppc_{REF}_all_data"):               # the other measures, and all spikes, also put Region 3 first in all 17 mice
        t = pd.read_csv(SRC / f"groups_{name}.csv").set_index("group")
        assert int(t.loc[3, "n_mice_highest"]) == 17 and int(t.loc[3, "n_mice_highest_tied"]) == 0, name
    note = (
        "I measured phase locking with the pairwise phase consistency (PPC; Vinck et al. 2012). It compares the LFP phases of every pair of a unit's "
        "spikes. Unlike the vector length, it is not inflated when a unit has few spikes.\n"
        "For each region I band-pass filtered the LFP at 4-10 Hz (3rd-order Butterworth, run forwards and backwards) and took the phase and amplitude "
        "from the Hilbert transform. I used the channel with the most 4-10 Hz power, out of 12 channels spread across the region, so each unit was "
        "compared with its own region's LFP. I only used spikes in periods of strong 4-10 Hz activity: runs of at least 0.25 s with the amplitude "
        "above its 75th percentile. A unit needed at least 50 spikes in those periods (4 of 1,370 units did not have them). I left out one mouse whose "
        "LFP clock was offset from its spike clock by about 6.5 s. That left 17 mice.\n"
        "For each mouse I took the mean PPC over the units in each region. The table shows the mean over the 17 mice. The 95% CI is a percentile "
        "bootstrap over mice (10,000 resamples). I compared regions across mice with a Friedman test, then paired Wilcoxon signed-rank tests with "
        "Holm correction.\n"
        "Region 3 had the highest PPC in all 17 mice (Friedman p < 0.001; Region 3 against each other region, Holm p < 0.001). The vector length and "
        "the share of significantly locked units (Rayleigh test, p < 0.05) also put Region 3 first in all 17 mice. So did the PPC computed from all "
        "spikes instead of only the strong periods."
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
    out = Path(P.make_run_dir("working", "q08_answer_table"))
    (out / "q08_table_and_note.txt").write_text(f"source: {SRC}\nchoice {CHOICE}; reference {REF}; variant {VAR}\nsecond path max abs diff: {chk}\nlaid-out lines: {n_lines}\nrows: {rows}\n\n{note}\n", encoding="utf-8")
    print("OUT", out, "lines", n_lines)
    print(rows)
    print(note)
    if a.write:
        bk = Path("D:/analysis/con2phys/working/answers_live/backups")
        shutil.copyfile(ANS, bk / f"questionnaire_answers_before_q8_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        d = json.loads(ANS.read_text(encoding="utf-8"))
        q = d["questions"].setdefault("8", {})
        q["choice"], q["rows"], q["note"] = CHOICE, rows, note
        tmp = ANS.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ANS)
        import page_questionnaire_draft as PG
        PG.refresh()
        print("written and refreshed; choice", q.get("choice"))


if __name__ == "__main__":
    main()
