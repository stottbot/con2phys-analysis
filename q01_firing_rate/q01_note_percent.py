"""Q1 answer note: restate the within-mouse comparison as percentages instead of absolute rate differences.

Absolute rates depend on the unit of measurement, so the note gives the relative difference. This one-off patch replaces one sentence of the Q1 note
in the questionnaire answers file:
  old: "The within-mouse difference was 2.67 Hz for Region 1 minus Region 2 (95% CI 1.34 to 4.11) and 1.67 Hz for Region 3 minus Region 2 (0.65 to 2.74)."
  new: "Within each mouse, Region 1 fired X% faster than Region 2 (95% CI a% to b%) and Region 3 Y% faster (c% to d%)."
X, Y and the CIs come from con2phys_stats.paired_percent_difference_ci (geometric mean of the per-mouse ratios, bootstrap over mice, 10,000 resamples,
seed 0) on the per-mouse arithmetic mean rates of the run with a 500-spike minimum (column arith_mean_hz). The script asserts that the old sentence is
present (so it cannot patch twice) and that the absolute differences in it still match the run (2.67 and 1.67 Hz).
With --write it backs up the answers file, writes the new sentence and refreshes the questionnaire page; without it, it only prints the new sentence.
Run: python q01_note_percent.py [--write]
"""
import argparse
import datetime
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_stats as S  # noqa: E402

RUN = Path("D:/analysis/con2phys/working/q01_firing_rate_alt_min500/20261201_150459")
ANS = Path("D:/projects/con2phys/knowledge_base/questionnaire_answers.json")
OLD = "The within-mouse difference was 2.67 Hz for Region 1 minus Region 2 (95% CI 1.34 to 4.11) and 1.67 Hz for Region 3 minus Region 2 (0.65 to 2.74)."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    pm = pd.read_csv(RUN / "per_mouse.csv")
    w = pm.pivot(index="mouse", columns="group", values="arith_mean_hz")
    assert abs((w[1] - w[2]).mean() - 2.67) < 0.005 and abs((w[3] - w[2]).mean() - 1.67) < 0.005
    p12, p32 = S.paired_percent_difference_ci(w[1], w[2]), S.paired_percent_difference_ci(w[3], w[2])
    new = (f"Within each mouse, Region 1 fired {p12['estimate']:.0f}% faster than Region 2 (95% CI {p12['lo']:.0f}% to {p12['hi']:.0f}%) "
           f"and Region 3 fired {p32['estimate']:.0f}% faster (CI {p32['lo']:.0f}% to {p32['hi']:.0f}%).")
    d = json.loads(ANS.read_text(encoding="utf-8"))
    note = d["questions"]["1"]["note"]
    assert OLD in note, "old sentence not found (already patched?)"
    print(new)
    if a.write:
        bk = Path("D:/analysis/con2phys/working/answers_live/backups")
        shutil.copyfile(ANS, bk / f"questionnaire_answers_before_q1_pct_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        d["questions"]["1"]["note"] = note.replace(OLD, new)
        tmp = ANS.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ANS)
        sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
        import page_questionnaire_draft as PG
        PG.refresh()
        print("written and refreshed")


if __name__ == "__main__":
    main()
