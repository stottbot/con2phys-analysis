"""Cross-question answer-dependence views: how much the answer to each question depends on the analysis variant, and how consistent it is across mice.

For every question: rows = every saved variant (each groups_*.csv of the latest full run, plus the same file from the alternative-option runs where they exist,
tagged [ALT ...]); columns = the groups (areas, area pairs, directions or segments). Colour = rank of the group's estimate in the direction the question asks
(dark = the group the question is looking for under that variant); text = the estimate, and 'top in k/N mice' from the saved rank counts. A right-hand column says
whether the top group's 95% CI overlaps the runner-up's ('CI overlap'): a description, not a decision rule; the script does not pick an answer.
A second page per question maps, for variants whose per-mouse table was saved, which group is the top one in each mouse (mouse x variant).
An overview page shows, per question, in what fraction of variants each group is on top.
Run: python review_answer_dependence.py

Direction asked per question: Q1 lowest firing rate; Q2 highest power; Q3 highest ripple density; Q4 strongest interactions; Q5 strongest undirected connectivity;
Q6 strongest directed (offered: 1>2, 3>2, 3>1); Q7 most fast-spiking; Q8 most phase locked; Q9 most excitation (E/I ratios: higher; LFP exponent: LOWER);
Q10 shortest timescale; Q11 most information; Q12 best-decoded segment; Q13 highest dimensionality; Q14 lowest modularity; Q15 most complex.
Measures that are diagnostics, not answers (noise floors, PSD ratios, null modularity, time-reversal columns, community counts) are excluded from the grids.
"""
import dataclasses
import glob
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_results as R  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402

WORK = "D:/analysis/con2phys/working"
plt.rcParams.update({"font.size": 10})

# question label -> (script folder, filename prefix filter or None, direction 'high'/'low', offered groups or None, alternative-run folders)
QDEF = {
    "Q1": ("q01_firing_rate", None, "low", None, []),
    "Q2": ("q02_lfp_power", None, "high", None, []),
    "Q3": ("q03_ripples", None, "high", None, []),
    "Q4": ("q04_pairwise_interactions", None, "high", None, []),
    "Q5": ("q05_q06_connectivity", "Q5_", "high", None, []),
    "Q6": ("q05_q06_connectivity", "Q6_", "high", ["1>2", "3>2", "3>1"], []),
    "Q7": ("q07_fast_spiking_density", None, "high", None, []),
    "Q8": ("q08_phase_locking", None, "high", None, ["q08_phase_locking_alt_mouse2_shifted"]),
    "Q9": ("q09_ei_ratio", None, "high", None, []),
    "Q10": ("q10_intrinsic_timescale", None, "low", None, []),
    "Q11": ("q11_info_variable_a", None, "high", None, []),
    "Q12": ("q12_segment_variable_c", None, "high", None, []),
    "Q13": ("q13_dimensionality", None, "high", None, ["q13_dimensionality_alt_minunits5"]),
    "Q14": ("q14_modularity", None, "low", None, ["q14_modularity_alt_minunits5"]),
    "Q15": ("q15_complexity", None, "high", None, ["q15_complexity_alt_mouse2_shifted"]),
}
EXCLUDE = re.compile(r"noise_floor|psd_|loglog|frac_events_shared|frac_shared|q_null|n_communities|reversed_data|pcs_to|n_pairs|n_units|epoch_frac|frac_units_excluded|"
                     r"chance_bal_acc|mean_positive|r2_B|n_trials|_iti_|^density_per_min_|time_reversal")
COLORS = {1: "#2c7fb8", 2: "#7fcdbb", 3: "#edf8b1"}


@dataclasses.dataclass(frozen=True)
class DepConfig(StrictConfig):
    questions: str = "Q1,Q2,Q3,Q4,Q5,Q6,Q7,Q8,Q9,Q10,Q11,Q12,Q13,Q14,Q15"
    max_rows_per_page: int = 45
    seed: int = 0


def latest_full(folder):
    runs = sorted(d for d in glob.glob(f"{WORK}/{folder}/2*/") if os.path.exists(os.path.join(d, "receipt.json")))
    runs = [r for r in runs if R.is_full_run(json.load(open(os.path.join(r, "receipt.json"))))]
    return runs[-1].rstrip("/\\") if runs else None


def collect(run, prefix, offered, tag=""):
    rows = []
    for f in sorted(glob.glob(os.path.join(run, "groups_*.csv"))):
        name = os.path.basename(f)[len("groups_"):-4]
        if prefix and not name.startswith(prefix):
            continue
        if EXCLUDE.search(name):
            continue
        g = pd.read_csv(f)
        if offered:
            g = g[g.group.astype(str).isin(offered)]
        if len(g) < 2:
            continue
        rows.append((name + tag, g))
    return rows


def rank_direction(name, base_dir):
    return "low" if ("exponent" in name and base_dir == "high") else base_dir      # LFP exponent: lower = more excitation


def draw_grid(ax_list, rows, base_dir, title, fig):
    ax = ax_list
    groups = sorted({str(x) for _, g in rows for x in g.group})
    M = np.full((len(rows), len(groups)), np.nan)
    T = [["" for _ in groups] for _ in rows]
    right = []
    for i, (name, g) in enumerate(rows):
        d = rank_direction(name, base_dir)
        g = g.copy(); g["group"] = g.group.astype(str)
        order = g.sort_values("estimate", ascending=(d == "low")).group.tolist()
        for rk, grp in enumerate(order, 1):
            j = groups.index(grp)
            M[i, j] = rk
            r = g[g.group == grp].iloc[0]
            top_n = int(r.n_mice_lowest if d == "low" else r.n_mice_highest) if "n_mice_highest" in g else -1
            comp = int(r.n_mice_complete_for_ranks) if "n_mice_complete_for_ranks" in g else -1
            T[i][j] = f"{r.estimate:.3g}" + (f"\n{top_n}/{comp}" if comp >= 0 else "")
        best, second = g[g.group == order[0]].iloc[0], g[g.group == order[1]].iloc[0]
        if d == "low":
            overlap = best.hi >= second.lo
        else:
            overlap = best.lo <= second.hi
        right.append(f"top {order[0]}; CI {'overlaps' if overlap else 'clear of'} runner-up {order[1]}" + ("  [lower=answer]" if d != base_dir or base_dir == "low" else ""))
    cmap = matplotlib.colors.ListedColormap([COLORS[1], COLORS[2], COLORS[3]])
    ax.imshow(np.where(np.isnan(M), 3, np.minimum(M, 3)) - 1, cmap=cmap, vmin=0, vmax=2, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(groups)):
            ax.text(j, i, T[i][j], ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups); ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=7)
    ax2 = ax.twinx(); ax2.set_ylim(ax.get_ylim()); ax2.set_yticks(range(len(rows))); ax2.set_yticklabels(right, fontsize=7); ax2.tick_params(length=0)
    ax.set_title(title, loc="left", pad=28)
    return M, groups


SPLIT_COLS = ("variant", "cv", "segment", "baseline", "reference")


def filtered_pivot(tab, name):
    """Parse a groups-table name such as 'bal_acc_stim_outcome_blocked_matched' into (value column, filters on the split columns present in the per-mouse table)
    and return the mouse x group pivot; None if the name cannot be matched exactly (nothing is guessed)."""
    splits = [c for c in SPLIT_COLS if c in tab.columns]
    numeric = [c for c in tab.columns if c not in ("mouse", "group") and c not in splits and pd.api.types.is_numeric_dtype(tab[c])]
    for col in sorted(numeric, key=len, reverse=True):
        if name != col and not name.startswith(col + "_"):
            continue
        rem = name[len(col):].strip("_")
        sel = tab
        ok = True
        for sc in splits:
            vals = sorted({str(v) for v in tab[sc].dropna().unique()}, key=len, reverse=True)
            hit = None
            for v in vals:
                pat = r"(^|_)" + re.escape(v) + r"($|_)"
                if re.search(pat, rem):
                    hit = v; rem = re.sub(pat, "_", rem, count=1).strip("_"); break
            if hit is None:
                ok = False; break
            sel = sel[sel[sc].astype(str) == hit]
        if ok and rem == "":
            return sel.pivot_table(index="mouse", columns="group", values=col, aggfunc="mean", dropna=False), col
    return None


def per_mouse_consistency(run, rows, base_dir, prefix):
    """mouse x variant matrix of the top group. Variants are matched to a saved per-mouse table either directly (a column named like the variant) or by parsing the
    variant name into a column plus filters on variant / cv / segment / baseline / reference (filtered_pivot). Variants that match neither are listed (returned)."""
    cands = [os.path.join(run, n) for n in ("per_mouse.csv", "per_mouse_all.csv", "per_mouse_undirected.csv", "per_mouse_directed.csv")]
    tabs = [pd.read_csv(p) for p in cands if os.path.exists(p)]
    cols, mats, unmatched = [], [], []
    for name, g in rows:
        col = name.split(" [ALT")[0]
        col = col[len(prefix):] if prefix and col.startswith(prefix) else col
        w = None
        for t in tabs:
            if "group" not in t.columns:
                continue
            if col in t.columns and not (set(SPLIT_COLS) & set(t.columns)):
                w = t.pivot_table(index="mouse", columns="group", values=col, aggfunc="mean", dropna=False); break
            fp = filtered_pivot(t, col)
            if fp is not None:
                w = fp[0]; break
        if w is None:
            unmatched.append(name); continue
        w = w[[c for c in w.columns if str(c) in set(g.group.astype(str))]]
        d = rank_direction(name, base_dir)
        top = w.apply(lambda r: (r.idxmin() if d == "low" else r.idxmax()) if r.notna().all() else np.nan, axis=1)
        cols.append(name); mats.append(top)
    if not mats:
        return None, unmatched
    return pd.concat(mats, axis=1, keys=cols), unmatched


def main(cfg_dict=None):
    cfg = DepConfig.from_dict(cfg_dict)
    run = R.Run("working", "review_answer_dependence", "review_answer_dependence.py", cfg.to_dict(),
                notes="Cross-question grids: descriptive only, no answer is picked. Alternative-option runs shown as extra rows.")
    overview = {}
    for q in cfg.questions.split(","):
        folder, prefix, d, offered, alts = QDEF[q]
        src = latest_full(folder)
        if src is None:
            run.warn(f"{q}: no FULL run for {folder}; skipped")
            continue
        rows = collect(src, prefix, offered)
        sweep_dirs = sorted(os.path.basename(p.rstrip("/\\")) for p in glob.glob(f"{WORK}/{folder}_sweep_*/"))    # parameter-space sweeps (run_parameter_sweeps.py)
        alt_dirs = list(alts) + [os.path.basename(p.rstrip("/\\")) for p in sorted(glob.glob(f"{WORK}/{folder}_alt_*/"))
                                 if os.path.basename(p.rstrip("/\\")) not in alts]
        for af in alt_dirs + sweep_dirs:
            asrc = latest_full(af)
            if asrc is None:
                run.warn(f"{q}: alternative/sweep folder {af} has no FULL run (yet); its rows are absent from the grid")
                continue
            tag = " [ALT " + af.split("_alt_")[-1] + "]" if "_alt_" in af else " [SWEEP " + af.split("_sweep_")[-1] + "]"
            prim = {n: g for n, g in rows if "[ALT" not in n and "[SWEEP" not in n}
            n_same = 0
            for n, g in collect(asrc, prefix, offered, tag):
                base = n[:-len(tag)] if n.endswith(tag) else n
                p0 = prim.get(base)
                if p0 is not None and len(p0) == len(g) and np.allclose(
                        p0.sort_values("group").estimate.to_numpy(float), g.sort_values("group").estimate.to_numpy(float), rtol=1e-12, atol=0, equal_nan=True):
                    n_same += 1
                    continue
                rows.append((n, g))
            if n_same:
                run.warn(f"{q}: {af}: {n_same} table(s) identical to the primary skipped (this option/parameter does not change them)")
            if not any(n.endswith(tag) for n, _ in rows):
                run.warn(f"{q}: {af}: no rows in the grid (every table it changes is identical to the primary or excluded from the grid by EXCLUDE)")
        if len(rows) < 1:
            run.warn(f"{q}: no answer-relevant groups tables found in {src}")
            continue
        pages = [rows[i:i + cfg.max_rows_per_page] for i in range(0, len(rows), cfg.max_rows_per_page)]
        for pi, chunk in enumerate(pages):
            fig, ax = plt.subplots(figsize=(15, 1.5 + 0.42 * len(chunk)))
            draw_grid(ax, chunk, d, f"{q}: every saved variant. Dark blue = the group the question asks for ({'lowest' if d == 'low' else 'highest'}); cell = estimate, then top in k of N mice", fig)
            fig.tight_layout()
            fig.savefig(run.dir / f"dependence_{q}_p{pi + 1}.png", dpi=170)
            fig.savefig(run.dir / f"dependence_{q}_p{pi + 1}.pdf")
            plt.close(fig)
            R.write_provenance(run.dir / f"dependence_{q}_p{pi + 1}.png", run.footer(), f"source: {folder}/{os.path.basename(src)}", f"page {pi + 1}/{len(pages)}")
        # overview numbers: fraction of variants with each group on top
        tops = []
        for name, g in rows:
            dd = rank_direction(name, d)
            g = g.copy(); g["group"] = g.group.astype(str)
            tops.append(g.sort_values("estimate", ascending=(dd == "low")).group.iloc[0])
        overview[q] = pd.Series(tops).value_counts(normalize=True).to_dict() | {"_n_variants": len(tops)}
        pmc, unmatched_pm = per_mouse_consistency(src, [r for r in rows if "[ALT" not in r[0] and "[SWEEP" not in r[0]], d, prefix or "")
        if unmatched_pm:
            run.warn(f"{q}: {len(unmatched_pm)} variant(s) could not be matched to a saved per-mouse table and are absent from the per-mouse map: {unmatched_pm[:6]}{' ...' if len(unmatched_pm) > 6 else ''}")
        if pmc is not None and pmc.shape[1] > 0:
            codes = {g: k for k, g in enumerate(sorted({str(x) for x in pmc.stack().unique()}))}
            arr = pmc.map(lambda v: codes.get(str(v), np.nan) if pd.notna(v) else np.nan).to_numpy(float)
            fig, ax = plt.subplots(figsize=(min(18, 3 + 0.45 * pmc.shape[1]), 2 + 0.3 * pmc.shape[0]))
            im = ax.imshow(arr, cmap="Set2", vmin=0, vmax=max(len(codes) - 1, 1), aspect="auto")
            ax.set_yticks(range(pmc.shape[0])); ax.set_yticklabels([f"mouse {m}" for m in pmc.index], fontsize=7)
            ax.set_xticks(range(pmc.shape[1])); ax.set_xticklabels(pmc.columns, rotation=75, ha="right", fontsize=7)
            for i in range(arr.shape[0]):
                for j in range(arr.shape[1]):
                    if np.isfinite(arr[i, j]):
                        ax.text(j, i, list(codes)[int(arr[i, j])], ha="center", va="center", fontsize=7)
            ax.set_title(f"{q}: which group is on top in each mouse (blank = mouse missing a group)", loc="left")
            fig.tight_layout()
            fig.savefig(run.dir / f"per_mouse_top_{q}.png", dpi=170)
            plt.close(fig)
            R.write_provenance(run.dir / f"per_mouse_top_{q}.png", run.footer(), f"source: {folder}/{os.path.basename(src)}",
                               "note: cell text = the group on top; only variants with a saved per-mouse table; blank = mouse missing a group")
        else:
            run.warn(f"{q}: no variant could be matched to a saved per-mouse table; per-mouse map not made (see the grid and the review pages)")
        print(q, len(rows), "variants", flush=True)
    if overview:
        qs = list(overview)
        allg = sorted({g for v in overview.values() for g in v if g != "_n_variants"})
        fig, ax = plt.subplots(figsize=(15, 6))
        w = 0.8 / max(len(allg), 1)
        for k, g in enumerate(allg):
            ax.bar(np.arange(len(qs)) + k * w, [overview[q].get(g, 0) for q in qs], width=w, label=f"group {g}")
        ax.set_xticks(np.arange(len(qs)) + 0.4 - w / 2)
        ax.set_xticklabels([f"{q}\n({overview[q]['_n_variants']} variants)" for q in qs])
        ax.set_ylabel("fraction of variants in which the group is top"); ax.legend(ncol=len(allg), loc="upper center", bbox_to_anchor=(0.5, -0.12))
        ax.set_ylim(0, 1.05)
        ax.set_title("How often each group is on top across all saved variants (descriptive only)", loc="left")
        fig.tight_layout(); fig.savefig(run.dir / "answer_dependence_overview.png", dpi=170); fig.savefig(run.dir / "answer_dependence_overview.pdf"); plt.close(fig)
        R.write_provenance(run.dir / "answer_dependence_overview.png", run.footer(), "note: variants are not independent, and no variant is selected here.")
        pd.DataFrame(overview).T.to_csv(run.dir / "answer_dependence_overview.csv")
    run.finish(overview={k: {str(a): round(float(b), 3) for a, b in v.items()} for k, v in overview.items()})


if __name__ == "__main__":
    main()
