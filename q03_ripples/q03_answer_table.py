"""Q3 answer block (choice, table, note) built from saved run tables and written into the questionnaire answers file.

The choice is "Not enough data / no differences". The table reports what the standard ripple-band detector found (primary settings: 100-200 Hz,
3 SD threshold): events per minute per region, mean and 95% bootstrap CI over mice. The note text is assembled in build().
Sources: q03_ripples run 20261018_143448 (groups_density_per_min.csv, groups_noise_floor_per_min.csv), q03_event_checks run 20261201_162433 (groups_*.csv).
Second path: the per-mouse mean from per_mouse_all.csv (band 100-200, thr 3.0) must equal the saved estimate (1e-9).
Run: python q03_answer_table.py [--write]   (--write backs up and updates the answers file)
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

RUN = Path("D:/analysis/con2phys/working/q03_ripples/20261018_143448")
CHECKS = Path("D:/analysis/con2phys/working/q03_event_checks/20261201_162433")
ANS = Path("D:/projects/con2phys/knowledge_base/questionnaire_answers.json")
CHOICE = 4     # "Not enough data / no differences"


def build():
    g = pd.read_csv(RUN / "groups_density_per_min.csv").set_index("group")
    fl = pd.read_csv(RUN / "groups_noise_floor_per_min.csv").set_index("group")
    pm = pd.read_csv(RUN / "per_mouse_all.csv")
    pm = pm[(pm["band"] == "100-200") & (pm["thr"] == 3.0)]
    chk = {a: abs(float(pm.loc[pm.group == a, "density_per_min"].mean()) - float(g.loc[a, "estimate"])) for a in (1, 2, 3)}
    assert max(chk.values()) < 1e-9, chk
    mua = pd.read_csv(CHECKS / "groups_mua_ratio_event_over_control.csv").set_index("group")
    rows = [[f"{g.loc[a, 'estimate']:.1f}", f"{g.loc[a, 'lo']:.1f} - {g.loc[a, 'hi']:.1f}", "events/min"] for a in (1, 2, 3)]
    top = {a: int(g.loc[a, "n_mice_highest"]) for a in (1, 2, 3)}
    note = (
        "Inconclusive. Most of what I know about ripples comes from the hippocampus, and I can't judge how well it applies to these regions. "
        "If any of them is cortex: as far as I know, cortical ripples are most common in NREM sleep and quiet rest (Khodagholy et al. 2017), and these "
        "data were recorded during a behavioral task.\n\n"
        "I ran a standard detector anyway (code below), on the channel with the most 100-200 Hz power in each region. "
        "The table shows events per minute (mean and 95% bootstrap CI over the 18 mice). "
        f"Region 3 had the most events in {top[3]} of 18 mice.\n\n"
        "I am not confident that these events are ripples. "
        "(1) At the events, power rose across most frequencies, most at 100-130 Hz. I think that may be below the ripple band reported for mouse cortex "
        "(140-200 Hz; Nitzan et al. 2020), and I saw no narrow peak inside 140-200 Hz. "
        "The 100-130 Hz bump could instead be fast (\"high\") gamma, which can overlap with ripples (Buzsaki 2015). "
        "(2) Ripples are expected in pauses, but events were no more common in the gaps between trials than during trials. "
        "(3) If one of the areas were hippocampus, I would expect a stronger signature in the hippocampal ripple band (110-180 Hz in rodents; Liu et al. 2022).\n\n"
        "Code (x is one channel of LFP, median across channels subtracted):\n"
        "envelope = np.abs(hilbert(sosfiltfilt(bandpass_100_200, x)))\n"
        "z = (envelope - envelope.mean()) / envelope.std()   # an event: z > 3 for at least 15 ms"
    )
    return rows, note, chk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows, note, chk = build()
    out = Path(P.make_run_dir("working", "q03_answer_table"))
    (out / "q03_table_and_note.txt").write_text(f"sources: {RUN}; {CHECKS}\nchoice {CHOICE}\nsecond path abs diffs: {chk}\nrows: {rows}\n\n{note}\n", encoding="utf-8")
    print("OUT", out)
    print(rows)
    print(note)
    if a.write:
        bk = Path("D:/analysis/con2phys/working/answers_live/backups")
        shutil.copyfile(ANS, bk / f"questionnaire_answers_before_q3_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        d = json.loads(ANS.read_text(encoding="utf-8"))
        q = d["questions"].setdefault("3", {})
        q["choice"], q["rows"], q["note"] = CHOICE, rows, note
        tmp = ANS.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ANS)
        import page_questionnaire_draft as PG
        PG.refresh()
        print("written and refreshed")


if __name__ == "__main__":
    main()
