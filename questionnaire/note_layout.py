"""Lays out a method note for the Helvetica 10 pt note box of the questionnaire PDF: prose paragraphs are justified and the '=' signs of code lines are aligned.
A PDF text field has no 'justify' setting, so each line is padded with extra spaces between words until its width (Helvetica AFM metrics that ship with matplotlib)
reaches the target width; the last line of a paragraph stays left-aligned. Everything after a line that starts with "Code" is treated as code.
Used by the answers page (page_questionnaire_draft.py) so the page shows exactly what the PDF box will hold, and by the step that fills the PDF.

layout_note(text, width_pt=496.0) -> str
"""
from pathlib import Path

import matplotlib

try:
    from matplotlib.afm import AFM
except ImportError:          # matplotlib 3.9 and later moved it
    from matplotlib._afm import AFM

SIZE = 10.0
_afm = AFM(open(Path(matplotlib.get_data_path()) / "fonts/afm/phvr8a.afm", "rb"))


_BY_NAME = {181: "mu", 178: "twosuperior", 179: "threesuperior", 176: "degree", 177: "plusminus", 215: "multiply"}


def _cw(c):
    o = ord(c)
    try:
        return _afm.get_width_char(o)
    except KeyError:
        try:
            return _afm.get_width_from_char_name(_BY_NAME[o])
        except KeyError:
            return _afm.get_width_char(ord("u"))


def width(s):
    return sum(_cw(c) for c in s) * SIZE / 1000.0   # per-character widths, no kerning (form fields do not kern)


SPACE = width(" ")


def _wrap(text, W):
    lines, cur = [], []
    for w in text.split():
        if cur and width(" ".join(cur + [w])) > W:
            lines.append(cur)
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(cur)
    return lines


def _justify(words, W):
    if len(words) == 1:
        return words[0]
    gaps = len(words) - 1
    natural = sum(width(w) for w in words)
    n = max(gaps, int(round((W - natural) / SPACE)))
    while natural + n * SPACE > W and n > gaps:
        n -= 1
    base, rem = divmod(n, gaps)
    return "".join(w + " " * (base + (1 if i < rem else 0)) for i, w in enumerate(words[:-1])) + words[-1]


def layout_note(text, width_pt=496.0):
    out, in_code = [], False
    for block in text.replace("\r\n", "\n").rstrip("\n").split("\n\n"):
        first = block.split("\n")[0]
        head = []
        if first.startswith("Code"):
            in_code = True
            head, block = [first], "\n".join(block.split("\n")[1:])
        if in_code:
            rows = [l.split("=", 1) for l in block.split("\n") if "=" in l]
            if rows:
                rows = [(n.rstrip(), r.lstrip()) for n, r in rows]
                target = max(width(n) for n, _ in rows) + SPACE
                head.append("\n".join(n + " " * max(int(round((target - width(n)) / SPACE)), 1) + "= " + r for n, r in rows))
            out.append("\n".join(head))
        else:
            lines = _wrap(" ".join(block.split("\n")), width_pt)
            out.append("\n".join([_justify(l, width_pt) for l in lines[:-1]] + [" ".join(lines[-1])]))
    return "\n\n".join(out)
