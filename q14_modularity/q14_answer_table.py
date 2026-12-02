"""Q14 (lowest modularity) is skipped: the answer block has no choice and no table, only a note that says so, written into the answers JSON file.

The study form allows skipping questions that fall outside a participant's expertise. The modularity analysis (q14_modularity.py) is kept in the
repository but its results are not used for an answer.
Reads nothing from an analysis run; writes q14_note.txt into a new run folder and, with --write, updates the answers file after making a backup copy.
Run: python q14_answer_table.py [--write]
"""
import argparse
import datetime
import json
import shutil
import sys
from pathlib import Path

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_paths as P  # noqa: E402
import note_layout as NL  # noqa: E402

ANS = Path("D:/projects/con2phys/knowledge_base/questionnaire_answers.json")
NOTE = ("I skipped this question. I have never worked with modularity and have no experience with it, so I did not want to give an answer "
        "I could not stand behind.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    n_lines = len(NL.layout_note(NOTE).split("\n"))
    assert n_lines <= 18, n_lines
    out = Path(P.make_run_dir("working", "q14_answer_table"))
    (out / "q14_note.txt").write_text(f"skipped; laid-out lines {n_lines}\n\n{NOTE}\n", encoding="utf-8")
    print("OUT", out, "lines", n_lines)
    print(NOTE)
    if a.write:
        bk = Path("D:/analysis/con2phys/working/answers_live/backups")
        shutil.copyfile(ANS, bk / f"questionnaire_answers_before_q14_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        d = json.loads(ANS.read_text(encoding="utf-8"))
        d["questions"]["14"] = {"rows": [["", "", ""], ["", "", ""], ["", "", ""]], "note": NOTE}      # no choice, empty table: a skipped question
        tmp = ANS.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ANS)
        import page_questionnaire_draft as PG
        PG.refresh()
        print("written and refreshed; Q14 skipped")


if __name__ == "__main__":
    main()
