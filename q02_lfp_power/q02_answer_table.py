"""Q2 answer table: reads the saved run tables, checks them by a second path, and writes the answer block (table in uV^2 and method note).

The method is Welch power per channel (flagged artefact segments removed), then the mean over channels of log10 power, per mouse and region.
Source run: working/q02_lfp_power/20261018_133904 (groups_*, paired_*, per_mouse.csv). Nothing is recomputed from the raw LFP.
Unit: the data set gives no LFP unit; the data are assumed to be volts (typical value 3.8e-5), so log10 uV^2 = saved log10 (data units)^2 + 12 (1 V^2 = 1e12 uV^2).
The table value is 10 ** (mean over mice of per-mouse log10 power) = the geometric mean over mice; CI endpoints are the saved percentile-bootstrap endpoints transformed.
Second path: the mean over mice recomputed straight from per_mouse.csv must equal the saved estimate (1e-9).
Run: python q02_answer_table.py [--write]     (--write backs up and updates the answers file, then refreshes the questionnaire page)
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

RUN = Path("D:/analysis/con2phys/working/q02_lfp_power/20261018_133904")
M = "m1_artefact_segments_removed_log10"
ANS = Path("D:/projects/con2phys/knowledge_base/questionnaire_answers.json")
SHIFT = 12.0          # log10 uV^2 = log10 V^2 + 12 (volts assumed)


def sig3(v):
    return f"{float(f'{v:.3g}'):,.0f}"


def build():
    g = pd.read_csv(RUN / f"groups_{M}.csv").set_index("group")
    pt = pd.read_csv(RUN / f"paired_{M}.csv")
    pm = pd.read_csv(RUN / "per_mouse.csv")
    chk = {a: abs(float(pm.loc[pm.group == a, M].mean()) - float(g.loc[a, "estimate"])) for a in (1, 2, 3)}
    assert max(chk.values()) < 1e-9, chk
    rows = [[sig3(10 ** (g.loc[a, "estimate"] + SHIFT)), f"{sig3(10 ** (g.loc[a, 'lo'] + SHIFT))} - {sig3(10 ** (g.loc[a, 'hi'] + SHIFT))}", "µV²"] for a in (1, 2, 3)]

    def ratio(a, b):
        r = pt[(pt.a == a) & (pt.b == b)].iloc[0]
        return 10 ** r.mean_a_minus_b, 10 ** r.lo, 10 ** r.hi
    r31, r32 = ratio(3, 1), ratio(3, 2)
    n_top = int(g.loc[3, "n_mice_highest"])
    pct = 100.0 * float(pm["frac_segments_flagged"].mean())          # share of 2 s windows left out, mean over mouse-region cells
    note = (
        f"I computed a Welch power spectrum for each channel (2 s windows), leaving out the {pct:.1f}% of windows with unusually high power "
        "(over 5 median absolute deviations above the median), and took the area under it from 1 to 100 Hz. "
        "For each mouse, I averaged the log10 of that power over each region's channels, giving x.\n\n"
        "The table shows the mean of x across mice, converted back from log10 (a geometric mean), with a 95% percentile bootstrap CI over mice "
        "(10,000 resamples). The site gives no LFP unit; the values look like volts (typical 3.8e-5), so I assumed volts and report µV².\n\n"
        f"Region 3 had the highest power in {n_top} of 18 mice. Comparing regions within each mouse, Region 3's power was {r31[0]:.1f} times Region 1's "
        f"(geometric mean; 95% CI {r31[1]:.1f} to {r31[2]:.1f}) and {r32[0]:.1f} times Region 2's ({r32[1]:.1f} to {r32[2]:.1f}). "
        "Region 3 was also highest in four checks: the median trace across channels; neighbouring-channel differences (bipolar); "
        "the squared Hilbert envelope of the 1-100 Hz signal; and the aperiodic (1/f) fit to the spectrum.\n\n"
        "Code (x is the log power for each mouse in one region):\n"
        "f, S = welch(lfp[chs], fs=500, nperseg=1000, noverlap=500)   # power spectrum, 2 s windows\n"
        "power = trapezoid(S[:, band], f[band], axis=1)   # area under 1-100 Hz, per channel\n"
        "x[mouse] = np.log10(power * 1e12).mean()   # to µV², log10, mean over channels\n"
        "bootstrap = x[rng.integers(0, 18, (10000, 18))].mean(axis=1)   # resample the 18 mice"
    )
    return rows, note, chk, (r31, r32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows, note, chk, ratios = build()
    out = Path(P.make_run_dir("working", "q02_answer_table"))
    (out / "q02_table_and_note.txt").write_text(f"source run: {RUN}\nmeasure: {M}; shift +{SHIFT} (volts assumed)\nsecond path (mean from per_mouse.csv vs saved), abs diffs: {chk}\nrows: {rows}\n\n{note}\n", encoding="utf-8")
    print("OUT", out)
    print(rows)
    print(note)
    if a.write:
        bk = Path("D:/analysis/con2phys/working/answers_live/backups")
        bk.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ANS, bk / f"questionnaire_answers_before_q2_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        d = json.loads(ANS.read_text(encoding="utf-8"))
        q = d["questions"].setdefault("2", {})
        q["rows"], q["note"] = rows, note
        tmp = ANS.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ANS)
        import page_questionnaire_draft as PG
        PG.refresh()
        print("written and refreshed")


if __name__ == "__main__":
    main()
