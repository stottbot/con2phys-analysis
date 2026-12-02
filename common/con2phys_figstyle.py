"""The one design style for every figure of the analysis: region colours, font size, dot and summary marker sizes, legend, save formats.

A figure script imports this module and never re-defines colours, fonts or the legend.
save_figure writes PNG, PDF and SVG plus a provenance text file; write_live_page keeps a small HTML viewer that refreshes without flashing.
"""
import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---- the style (change here only) ----
REGION_WORD = "Region"
REGION_COLORS = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c"}   # blue, orange, green: the same in every figure
FONT = 18                                   # every label, tick, title and legend text
DOT_SIZE = 70
DOT_ALPHA = 0.85
SUMMARY_MARKER_SIZE = 11                    # black square = mean (or the summary the figure states)
SUMMARY_BAR_WIDTH = 3.5                     # 95% CI bar
JITTER = 0.12
PAD_FRAC = 0.05                             # axis padding beyond the data and the CI bars
PNG_DPI = 200
LINK_COLOR = "#bbbbbb"                      # grey lines joining one mouse across regions (optional per figure)
PANEL_HEIGHT_IN = 8.0                       # keep a figure readable on one screen: about 3 in of width per panel, never a full-screen block
PANEL_WIDTH_IN = 4.8


def apply_style():
    plt.rcParams.update({"font.size": FONT, "axes.titlesize": FONT, "axes.labelsize": FONT, "xtick.labelsize": FONT,
                         "ytick.labelsize": FONT, "legend.fontsize": FONT, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlecolor": "black", "text.color": "black"})


def panel_figsize(n_panels):
    return (PANEL_WIDTH_IN * n_panels, PANEL_HEIGHT_IN)


def region_legend(fig, regions=(1, 2, 3), extra_handles=()):
    """Legend that names the dot colours. Full size, black, three lines (one per region), bottom left below the panels (never over data)."""
    handles = [Line2D([0], [0], marker="o", linestyle="", markersize=12, color=REGION_COLORS[r], label=f"{REGION_WORD} {r}") for r in regions]
    handles = handles + list(extra_handles)
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=1, frameon=False, fontsize=FONT, handletextpad=0.3, labelspacing=0.3)
    fig.subplots_adjust(bottom=0.27)


def save_figure(fig, stem, provenance_lines):
    """PNG + vector PDF + SVG + '<png name>.provenance.txt' beside them; nothing drawn on the figure."""
    stem = Path(stem)
    fig.savefig(f"{stem}.png", dpi=PNG_DPI)
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.svg")
    Path(f"{stem}.png.provenance.txt").write_text("\n".join(provenance_lines), encoding="utf-8")
    plt.close(fig)
    return f"{stem}.png"


PRIMARY_LIVE_DIR = Path("D:/analysis/con2phys/working/figure_iteration/q01_live")        # the main figure of the question (Q1 shown; other questions use their own folder)
SCRATCHPAD_LIVE_DIR = Path("D:/analysis/con2phys/working/figure_iteration/scratchpad_live")
PRIMARY_TITLE = "CON2PHYS figure"
SCRATCHPAD_TITLE = "CON2PHYS scratchpad"


def write_live_page(png_path, live_dir, warnings=(), title=PRIMARY_TITLE):
    """Viewer page that updates without flashing: the page itself never reloads. It polls version.js once a second and, only when the
    version changed, preloads the new figure.png in the background and swaps it in. Red full-size text only for a warning that matters."""
    import shutil
    import time
    live_dir = Path(live_dir)
    live_dir.mkdir(parents=True, exist_ok=True)
    version = time.strftime("%Y%m%d%H%M%S")
    shutil.copyfile(png_path, live_dir / f"figure_{version}.png")          # new file name per version: no cache, no flash
    for old in live_dir.glob("figure_*.png"):
        if old.name != f"figure_{version}.png" and time.time() - old.stat().st_mtime > 60:
            old.unlink()                                                     # keep the last minute's files only (a viewer may still be fetching one)
    (live_dir / "version.js").write_text(f"window.LIVE={json.dumps({'version': version, 'png': f'figure_{version}.png', 'warnings': list(warnings)})};", encoding="utf-8")
    html = ("<!doctype html><meta charset='utf-8'><title>" + title + "</title>"
            "<body style='margin:0;background:#fff'><div id='w'></div>"
            "<img id='f' style='max-width:100vw;max-height:100vh;display:block;margin:auto'>"
            "<script>var cur=null;"
            "function poll(){var s=document.createElement('script');s.src='version.js?t='+Date.now();"
            "s.onload=function(){var L=window.LIVE;if(L&&L.version!==cur){var im=new Image();im.onload=function(){cur=L.version;"
            "document.getElementById('f').src=im.src;document.getElementById('w').innerHTML=L.warnings.map(function(t){"
            "return \"<p style='color:#c00;font-size:22px;font-weight:bold;margin:4px'>\"+t+\"</p>\";}).join('');};im.src=L.png;}"
            "s.remove();};s.onerror=function(){s.remove();};document.head.appendChild(s);}"
            "poll();setInterval(poll,1000);</script></body>")
    (live_dir / "page.html").write_text(html, encoding="utf-8")
