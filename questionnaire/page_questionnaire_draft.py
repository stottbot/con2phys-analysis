"""Editable HTML preview of the study questionnaire PDF, so the answers can be checked before the real PDF is filled.

Each page of the blank PDF is rendered as a picture (without its form fields) and the answers are laid over it at the exact positions of the PDF's own fields,
in Helvetica 10 pt, so the page looks like the filled PDF. A small local server (127.0.0.1 only) can receive edits made on the page: typing in a table cell or the
note box, clicking a choice box, or clicking a rating number rewrites the answers JSON (after a backup) and rebuilds the page. The Section 2 ratings are only
recorded from clicks on the page; the code never fills them.

Inputs:  questionnaire_answers.json   {"questions": {"1": {"choice": 2, "rows": [[mean, ci, units] x3], "note": "..."}}, "ratings": {"confidence": {"1": 7}}}
         the blank questionnaire.pdf (read only)
Output:  D:/analysis/con2phys/working/answers_live/ (page.html, version.js, pages/*.png, backups/).
Run: python page_questionnaire_draft.py   (rebuilds the page after the JSON was edited by hand)
"""
import html
import json
import subprocess
import sys
import time
from pathlib import Path

from pypdf import PdfReader

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
from note_layout import layout_note  # noqa: E402

BLANK = Path("D:/projects/con2phys/background/site_capture_2026-09-29/questionnaire.pdf")
ANSWERS = Path("D:/projects/con2phys/knowledge_base/questionnaire_answers.json")
LIVE = Path("D:/analysis/con2phys/working/answers_live")
PDFTOPPM = "C:/Users/jstott/tools/poppler/poppler-26.02.0/Library/bin/pdftoppm"
TITLE = "CON2PHYS answers"
S = 1.4                                  # screen pixels per PDF point
PAGE_W, PAGE_H = 612, 792
RATING_KINDS = (("confidence", 0), ("experience", 10), ("consensus", 20))
ANSWER_COLOR = "#000000"
FIELD_HIGHLIGHT = True

CSS = (f"body{{margin:0;background:#d9d9d9;padding:14px 0 40px 0}}"
       f".page{{position:relative;margin:0 auto 14px auto;width:{PAGE_W * S:.0f}px;height:{PAGE_H * S:.0f}px;background:#fff;box-shadow:0 1px 6px rgba(0,0,0,.35)}}"
       f".page img{{position:absolute;left:0;top:0;width:100%;height:100%}}"
       f".f{{position:absolute;font-family:Arimo,Arial,Helvetica,sans-serif;font-size:{10 * S:.1f}px;color:{ANSWER_COLOR};box-sizing:border-box}}"
       f".cell{{display:flex;align-items:center;padding-left:{2 * S:.1f}px;white-space:pre;outline:none}}"
       f".note{{padding:{2 * S:.1f}px {2 * S:.1f}px;white-space:pre;line-height:{11.5 * S:.1f}px;overflow:hidden;outline:none}}"
       f".fld{{background:rgba(202,214,255,.85);border:1px solid #e00000}}"
       f".ed:focus{{background:rgba(255,255,255,.95);border-color:#0050e0}}"
       f".chk{{cursor:pointer}}"
       f".star{{display:flex;align-items:center;justify-content:center;font-size:{12 * S:.1f}px}}")


def widgets():
    """{page_index: [(name, (x1, y1, x2, y2))]} in PDF order, from the blank PDF."""
    out = {}
    for i, page in enumerate(PdfReader(str(BLANK)).pages):
        lst = []
        for ref in page.get("/Annots") or []:
            w = ref.get_object()
            par = w.get("/Parent")
            name = w.get("/T") or (par.get_object().get("/T") if par else None)
            r = [float(x) for x in w["/Rect"]]
            lst.append((str(name), (min(r[0], r[2]), min(r[1], r[3]), max(r[0], r[2]), max(r[1], r[3]))))
        out[i] = lst
    return out


def render_pages():
    d = LIVE / "pages"
    d.mkdir(parents=True, exist_ok=True)
    if len(list(d.glob("p-*.png"))) < 18:
        subprocess.run([PDFTOPPM, "-r", f"{S * 72:.1f}", "-hide-annotations", "-png", str(BLANK), str(d / "p")], check=True, capture_output=True)
    return sorted(d.glob("p-*.png"))


def div(rect, cls, text="", attrs=""):
    x1, y1, x2, y2 = rect
    style = f"left:{x1 * S:.1f}px;top:{(PAGE_H - y2) * S:.1f}px;width:{(x2 - x1) * S:.1f}px;height:{(y2 - y1) * S:.1f}px"
    return f"<div class='f {cls}' style='{style}' {attrs}>{html.escape(text, quote=False)}</div>"


def overlay(page_i, wlist, answers, ratings):
    parts, byname = [], {}
    for name, rect in wlist:
        byname.setdefault(name, []).append(rect)
    n = page_i + 1
    if n <= 15:
        a = answers.get(str(n), {})
        for i, rect in enumerate(byname[f"q{n}choice"], start=1):
            parts.append(div(rect, "fld chk star", "★" if a.get("choice") == i else "", f"data-q='{n}' data-i='{i}'"))
        flat = [c for row in (a.get("rows") or []) for c in row] + [""] * 9
        for k in range(1, 10):
            parts.append(div(byname[f"q{n}field{10 * (n - 1) + k}"][0], "fld cell ed", flat[k - 1], f"contenteditable='plaintext-only' data-q='{n}' data-k='{k}'"))
        parts.append(div(byname[f"q{n}field{10 * (n - 1) + 10}"][0], "fld note ed", layout_note(a["note"]) if a.get("note") else "", f"contenteditable='plaintext-only' data-q='{n}' data-k='10'"))
    else:
        for name, rect in wlist:
            letter, num = name[0], int(name[1:])
            kind, off = RATING_KINDS[(num - 1) // 10]
            q, v = "abcdefghijklmno".index(letter) + 1, num - off
            on = ratings.get(kind, {}).get(str(q)) == v
            parts.append(div(rect, "fld chk star", "★" if on else "", f"data-r='{letter}' data-n='{num}'"))
    return "".join(parts)


def build():
    data = json.loads(ANSWERS.read_text(encoding="utf-8"))
    answers, ratings = data.get("questions", {}), data.get("ratings", {})
    pages, wl = render_pages(), widgets()
    out = "".join(f"<div class='page'><img src='pages/{png.name}'>{overlay(i, wl[i], answers, ratings)}</div>" for i, png in enumerate(pages))
    return out, sorted(answers, key=int)


PAGE = ("<!doctype html><meta charset='utf-8'><title>" + TITLE + "</title><body><div id='c'></div><script>"
        "var cur=null,editing=false;"
        "function post(p,done){fetch('/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(p)})"
        ".then(function(r){return r.json()}).then(function(j){if(done)done(j)}).catch(function(e){console.log('save failed',e)});}"
        "function poll(){var s=document.createElement('script');s.src='version.js?t='+Date.now();"
        "s.onload=function(){var L=window.LIVE;if(L&&L.version!==cur&&!editing){cur=L.version;document.getElementById('c').innerHTML=L.html;}s.remove();};"
        "s.onerror=function(){s.remove();};document.head.appendChild(s);}"
        "document.addEventListener('focusin',function(e){if(e.target.dataset&&e.target.dataset.k)editing=true;});"
        "document.addEventListener('focusout',function(e){var t=e.target;if(t.dataset&&t.dataset.k){editing=false;"
        "post({q:+t.dataset.q,k:+t.dataset.k,value:t.innerText.replace(/\\r/g,'')},function(j){cur=null;poll();});}});"
        "document.addEventListener('click',function(e){var t=e.target.closest('.chk');if(!t)return;"
        "var p=t.dataset.i?{q:+t.dataset.q,choice:+t.dataset.i}:{rating:true,letter:t.dataset.r,n:+t.dataset.n};"
        "post(p,function(j){cur=null;poll();});});"
        "poll();setInterval(poll,1000);</script></body>")


def refresh():
    """Rebuild the live files from the answers file. Returns (version, answered questions)."""
    LIVE.mkdir(parents=True, exist_ok=True)
    body, answered = build()
    body = "<style>" + CSS + "</style>" + body
    version = time.strftime("%Y%m%d%H%M%S")
    (LIVE / "version.js").write_text("window.LIVE=" + json.dumps({"version": version, "html": body}) + ";", encoding="utf-8")
    (LIVE / "page.html").write_text(PAGE, encoding="utf-8")
    return version, answered


def main():
    version, answered = refresh()
    print("page:", LIVE / "page.html", "version", version, "answered:", answered)


if __name__ == "__main__":
    main()
