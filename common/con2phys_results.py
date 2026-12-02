"""Shared results machinery for the per-question scripts.

For each question a script produces a long table (mouse, group, value) where group is an area, an area pair,
a direction or a trial segment. This module turns it into:
  - per-group mean and 95% CI by bootstrap over MICE (mouse-level; the default unit of analysis),
  - paired within-mouse differences between groups with CIs,
  - per-mouse rank counts (in how many mice each group is highest / lowest),
  - the standard figure (every raw point plotted, one line per mouse, axes fit ALL points and CIs),
  - a run folder with per_mouse.csv, tables, figure png+pdf+provenance and a receipt.
It reports estimates and confidence intervals and does not pick an answer.
"""
import itertools
import json
import subprocess
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import con2phys_paths as P  # noqa: E402
import con2phys_stats as S  # noqa: E402

CODE_REPO = "D:/code/Github_repositories/con2phys-code"
plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "axes.titlesize": 14, "figure.dpi": 100})


def git_hash():
    try:
        return subprocess.run(["git", "-c", "safe.directory=*", "-C", CODE_REPO, "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
    except Exception as e:
        return f"unavailable: {e}"


def git_dirty():
    """list of modified or untracked .py files in the code repo (empty = clean); None if git could not tell."""
    try:
        r = subprocess.run(["git", "-c", "safe.directory=*", "-C", CODE_REPO, "status", "--porcelain"], capture_output=True, text=True)
        return [ln[3:] for ln in r.stdout.splitlines() if ln[3:].endswith(".py")] if r.returncode == 0 else None
    except Exception:
        return None


EXPECTED_MICE = list(range(1, 19))


def wide(df, value, group="group"):
    """mouse x group matrix of `value` (NaN where a mouse has no value for that group).
    Rows are reindexed to all 18 mice when the table holds only mice from 1-18, so a mouse the script skipped entirely
    counts as NaN (n_nan) instead of vanishing from both n_mice and n_nan."""
    w = df.pivot_table(index="mouse", columns=group, values=value, aggfunc="mean", dropna=False)   # dropna=False keeps all-NaN mice and groups visible
    try:
        ok = len(w.index) and set(int(m) for m in w.index) <= set(EXPECTED_MICE) and all(float(m) == int(m) for m in w.index)
    except (TypeError, ValueError):
        ok = False
    if ok:
        w = w.reindex(EXPECTED_MICE)
    return w


def group_table(df, value, group="group", n_boot=S.N_BOOT, seed=S.SEED):
    w = wide(df, value, group)
    rows = []
    for g in w.columns:
        r = S.bootstrap_mice(w[g].to_numpy(), np.nanmean, n_boot=n_boot, seed=seed)
        r.update(group=g, median_over_mice=float(np.nanmedian(w[g])), min_over_mice=float(np.nanmin(w[g])),
                 max_over_mice=float(np.nanmax(w[g])))
        rows.append(r)
    out = pd.DataFrame(rows)
    complete = w.notna().all(axis=1).to_numpy()
    V = w.to_numpy(dtype=float)
    hi_all = np.zeros_like(V, bool)
    lo_all = np.zeros_like(V, bool)
    if complete.any():
        Vc = V[complete]
        hi_all[complete] = np.isclose(Vc, Vc.max(axis=1, keepdims=True), rtol=1e-9, atol=0)
        lo_all[complete] = np.isclose(Vc, Vc.min(axis=1, keepdims=True), rtol=1e-9, atol=0)
    tied_hi = hi_all.sum(axis=1) > 1
    tied_lo = lo_all.sum(axis=1) > 1
    col = {g: k for k, g in enumerate(w.columns)}
    out["n_mice_highest"] = [int(hi_all[:, col[g]].sum()) for g in out.group]
    out["n_mice_lowest"] = [int(lo_all[:, col[g]].sum()) for g in out.group]
    out["n_mice_highest_tied"] = [int((hi_all[:, col[g]] & tied_hi).sum()) for g in out.group]
    out["n_mice_lowest_tied"] = [int((lo_all[:, col[g]] & tied_lo).sum()) for g in out.group]
    out["n_mice_complete_for_ranks"] = int(complete.sum())
    return out[["group", "n_mice", "n_nan", "estimate", "lo", "hi", "median_over_mice", "min_over_mice", "max_over_mice",
                "n_mice_highest", "n_mice_lowest", "n_mice_highest_tied", "n_mice_lowest_tied", "n_mice_complete_for_ranks"]]


def is_full_run(receipt):
    """True for a full analysis run; False for a test run (a mouse subset or a small bootstrap). Used by the index and the curated publisher so a later
    test run can never be mistaken for the latest real run."""
    c = receipt.get("config", {}) or {}
    if c.get("mice", "") not in ("", None):
        return False
    if c.get("n_boot", S.N_BOOT) < S.N_BOOT:
        return False
    return True


def paired_table(df, value, group="group", n_boot=S.N_BOOT, seed=S.SEED):
    w = wide(df, value, group)
    rows = []
    for a, b in itertools.permutations(w.columns, 2):
        r = S.paired_difference_ci(w[a].to_numpy(), w[b].to_numpy(), n_boot=n_boot, seed=seed)
        rows.append({"a": a, "b": b, "mean_a_minus_b": r["estimate"], "lo": r["lo"], "hi": r["hi"], "n_mice": r["n_mice"]})
    return pd.DataFrame(rows)


def dots_figure(df, value, ylabel, title, path_base, group="group", group_order=None, footer="", log_y=False, n_boot=S.N_BOOT, seed=S.SEED):
    """Every raw point (one per mouse per group), a line per mouse, group mean +- 95% CI. Axes fit all data.
    n_boot / seed: pass the script's own cfg values so the figure CI equals the groups_*.csv CI."""
    w = wide(df, value, group)
    cols = list(group_order) if group_order else list(w.columns)
    w = w[cols]
    gt = group_table(df, value, group, n_boot=n_boot, seed=seed).set_index("group")
    fig, ax = plt.subplots(figsize=(1.8 * len(cols) + 3, 6.2))
    x = np.arange(len(cols))
    for m, row in w.iterrows():
        ax.plot(x, row.to_numpy(), "-", color="0.75", lw=0.8, zorder=1)
        ax.plot(x, row.to_numpy(), "o", color="0.35", ms=4.5, zorder=2)
    for xi, c in zip(x, cols):
        e, lo, hi = gt.loc[c, "estimate"], gt.loc[c, "lo"], gt.loc[c, "hi"]
        # errorbar/vlines crash natively with the pinned matplotlib and numpy versions: draw the CI with ax.plot
        xc = xi + 0.18
        ax.plot([xc, xc], [lo, hi], "-", color="C3", lw=2, zorder=3)
        ax.plot([xc - 0.06, xc + 0.06], [lo, lo], "-", color="C3", lw=2, zorder=3)
        ax.plot([xc - 0.06, xc + 0.06], [hi, hi], "-", color="C3", lw=2, zorder=3)
        ax.plot([xc], [e], "s", color="C3", ms=8, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in cols])
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    if log_y:
        ax.set_yscale("log")
    allv = np.concatenate([w.to_numpy().ravel(), gt["lo"].to_numpy(), gt["hi"].to_numpy()])
    allv = allv[np.isfinite(allv)]
    if len(allv):
        lo_, hi_ = allv.min(), allv.max()
        pad = 0.05 * (hi_ - lo_ if hi_ > lo_ else abs(hi_) or 1.0)
        if not log_y:
            ax.set_ylim(lo_ - pad, hi_ + pad)
    ax.set_xlim(-0.6, len(cols) - 0.2)
    fig.text(0.01, 0.005, "grey = mice; red = mean, 95% CI over mice", fontsize=11, weight="bold", color="black", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(f"{path_base}.{ext}", **kw)
    plt.close(fig)
    write_provenance(f"{path_base}.png", footer, f"function: con2phys_results.dots_figure; value column: {value}; title: {title}; n_boot: {n_boot}; seed: {seed}",
                     "legend: grey = mice (lines join the same mouse); red = mean, 95% CI bootstrap over mice")
    return f"{path_base}.png"


def write_provenance(fig_file, made_by, *extra):
    """Sidecar text file beside a figure or PDF: <figure file name>.provenance.txt (script, run, git hash, parameters, notes).
    Nothing of this is drawn on the figure: provenance travels with the file. A .png's file also serves the
    same-named .pdf / .eps. Lines in `extra` are written as given (sources, parameters, notes)."""
    lines = [f"figure: {fig_file}", f"written: {time.strftime('%Y-%m-%d %H:%M:%S')}", f"made by: {made_by}"] + [str(e) for e in extra if e]
    with open(f"{fig_file}.provenance.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


class Run:
    """One run folder per script execution (append-only). Collects warnings; writes the receipt."""

    def __init__(self, stage, name, script, config, notes=""):
        self.dir = P.make_run_dir(stage, name)
        self.name, self.script, self.config, self.notes = name, script, config, notes
        self.warnings = []
        self.t0 = time.time()
        self.extra = {}
        self.git_hash = git_hash()
        self.git_dirty = git_dirty()
        print(f"[{name}] run folder: {self.dir}", flush=True)
        if self.git_dirty:
            self.warn(f"code repo has uncommitted .py changes at start: {self.git_dirty}; the recorded git hash does not fully describe this run")

    def warn(self, msg):
        self.warnings.append(msg)
        print("WARNING:", msg, flush=True)

    def footer(self):
        return f"{self.script} | run {self.dir.name} | git {self.git_hash[:8]}{' +uncommitted' if self.git_dirty else ''}"

    def table(self, df, fname):
        df.to_csv(self.dir / fname, index=False)

    def finish(self, **extra):
        rc = {"question_script": self.script, "run": self.dir.name, "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
              "seconds": round(time.time() - self.t0, 1), "code_git_hash": self.git_hash, "code_uncommitted_py_at_start": self.git_dirty,
              "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
              "config": self.config, "notes": self.notes, "n_warnings": len(self.warnings),
              "warnings": self.warnings, **self.extra, **extra}
        (self.dir / "receipt.json").write_text(json.dumps(rc, indent=2, default=str))
        print(f"[{self.name}] done in {rc['seconds']} s | warnings {len(self.warnings)} | {self.dir}", flush=True)
        return self.dir
