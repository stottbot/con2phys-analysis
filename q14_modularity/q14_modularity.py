"""Q14: which area has the lowest modularity (entire recording)?

Within each area units are nodes and spike-count correlations (100 ms bins, as in Q4) are edges. The primary graph is weighted with positive
correlations only; a thresholded graph (strongest edges) is a sensitivity analysis. A rewired-network null is subtracted, unit counts are matched
across areas within a mouse (minimum-unit rule), and raw (null-uncorrected) modularity is reported as a sensitivity analysis. Small networks limit
what can be concluded, and "not enough data" is a legitimate outcome.
Communities: Louvain (networkx, resolution 1, fixed seed), modularity Q on the same weighted graph.
Null: the same graph with edge weights randomly permuted among node pairs (n_null times), Q_null = mean of Louvain Q on those; corrected Q = Q - Q_null.
Not computed: a signed-weight modularity (negative correlations kept); this is listed in the receipt.
Second path: Q of the found partition recomputed from the definition Q = 1/(2m) sum_ij (A_ij - k_i k_j / 2m) delta(c_i, c_j).
Writes per-mouse tables, group and paired tables with bootstrap CIs over mice, dot figures, and corr_matrices.npz (draw 0 correlation matrix and
partition per mouse, area and variant) for plotting. The script reports estimates and confidence intervals and does not pick an answer.
"""
import dataclasses
import sys

import networkx as nx
import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_io as IO  # noqa: E402
import con2phys_results as R  # noqa: E402
import con2phys_units as UN  # noqa: E402
import trial_common as T  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Q14Config(StrictConfig):
    fmt: str = "py"
    mice: str = ""
    bin_s: float = 0.1
    min_units: int = 8                 # minimum units in the smallest area for the matched variant
    n_draws: int = 10
    n_null: int = 20
    top_edge_frac: float = 0.2         # thresholded variant: keep this fraction of strongest positive edges
    n_boot: int = 10000
    seed: int = 0
    run_suffix: str = ""               # non-empty writes to its own folder (alternative runs)
    drop_units: str = ""


def corr_matrix(m, ids, bin_s):
    n_bins = int(m.duration_s / bin_s)
    edges = np.arange(n_bins + 1) * bin_s
    X = np.vstack([np.histogram(m.spikes[int(i)], bins=edges)[0] for i in ids]).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.corrcoef(X)
    return np.nan_to_num(C, nan=0.0)


def to_graph(W):
    G = nx.Graph()
    n = W.shape[0]
    G.add_nodes_from(range(n))
    iu = np.triu_indices(n, 1)
    for i, j, w in zip(iu[0], iu[1], W[iu]):
        if w > 0:
            G.add_edge(int(i), int(j), weight=float(w))
    return G


def louvain_Q(G, seed):
    if G.number_of_edges() == 0:
        return np.nan, None
    comms = nx.community.louvain_communities(G, weight="weight", seed=seed)
    return float(nx.community.modularity(G, comms, weight="weight")), comms


def q_manual(G, comms):
    """Second path: modularity from the definition."""
    nodes = sorted(G.nodes())
    idx = {n: k for k, n in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)))
    for u, v, d in G.edges(data=True):
        A[idx[u], idx[v]] = A[idx[v], idx[u]] = d["weight"]
    k = A.sum(1)
    two_m = k.sum()
    lab = np.zeros(len(nodes), int)
    for c, members in enumerate(comms):
        for n in members:
            lab[idx[n]] = c
    same = lab[:, None] == lab[None, :]
    return float(((A - np.outer(k, k) / two_m) * same).sum() / two_m)


def null_Q(W, n_null, rng, seed):
    n = W.shape[0]
    iu = np.triu_indices(n, 1)
    w = W[iu]
    qs = []
    for k in range(n_null):
        Wp = np.zeros_like(W)
        Wp[iu] = rng.permutation(w)
        Wp = Wp + Wp.T
        q, _ = louvain_Q(to_graph(Wp), seed + k)
        qs.append(q)
    return float(np.nanmean(qs)) if np.isfinite(qs).any() else np.nan


def main(cfg_dict=None):
    cfg = Q14Config.from_dict(cfg_dict)
    run = R.Run("working", "q14_modularity" + cfg.run_suffix, "q14_modularity.py", cfg.to_dict(),
                notes="Weighted positive-correlation modularity with a rewired null; signed-weight modularity not computed.",)
    run.extra["not_done"] = ["signed-weight modularity (negative correlations kept)"]
    rng = np.random.default_rng(cfg.seed)
    rows, store = [], {}
    max_q_diff = 0.0
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else None
    DROP = UN.load_drop_list(cfg.drop_units, run)
    for m in IO.all_mice(cfg.fmt, mice):
        UN.apply_drop_list(m, DROP, run)
        rng = np.random.default_rng([cfg.seed, m.mouse])
        for w in m.warnings:
            run.warn(f"mouse {m.mouse}: {w}")
        counts = {a: len(m.area_units(a)) for a in IO.AREAS}
        K = min(counts.values())
        for variant in ("matched", "unmatched"):
            if variant == "matched" and K < cfg.min_units:
                run.warn(f"mouse {m.mouse}: smallest area has {K} units < min_units {cfg.min_units}; excluded from the matched variant")
                continue
            n_draw = cfg.n_draws if variant == "matched" else 1
            for a in IO.AREAS:
                acc = []
                skipped_no_edges = 0
                for d in range(n_draw):
                    ids = T.match_units(m, K, rng)[a] if variant == "matched" else m.area_units(a)
                    C = corr_matrix(m, ids, cfg.bin_s)
                    W = np.clip(C - np.diag(np.diag(C)), 0, None)
                    G = to_graph(W)
                    q, comms = louvain_Q(G, cfg.seed + d)
                    if comms is None:
                        skipped_no_edges += 1
                        continue
                    max_q_diff = max(max_q_diff, abs(q - q_manual(G, comms)))
                    qn = null_Q(W, cfg.n_null, rng, cfg.seed + 1000)
                    thr = np.quantile(W[np.triu_indices_from(W, 1)][W[np.triu_indices_from(W, 1)] > 0], 1 - cfg.top_edge_frac) if (W > 0).any() else np.inf
                    Wt = np.where(W >= thr, W, 0.0)
                    qt, _ = louvain_Q(to_graph(Wt), cfg.seed + d)
                    acc.append({"q_raw": q, "q_null": qn, "q_corrected": q - qn, "q_thresholded": qt, "n_communities": len(comms),
                                "mean_r_positive_part_all_pairs": float(W[np.triu_indices_from(W, 1)].mean())})   # negatives clipped to 0, mean over all pairs
                    if d == 0:
                        lab = np.zeros(len(ids), int)
                        for c, mem in enumerate(comms):
                            for nn in mem:
                                lab[nn] = c
                        store[f"m{m.mouse}_a{a}_{variant}_C"] = C
                        store[f"m{m.mouse}_a{a}_{variant}_labels"] = lab
                if skipped_no_edges:
                    run.warn(f"mouse {m.mouse} area {a} {variant}: {skipped_no_edges} of {n_draw} draws had no positive edge (no modularity) and were skipped")
                if acc:
                    df = pd.DataFrame(acc)
                    n_tiny = int(((df.n_communities == 1)).sum())
                    rows.append({"mouse": m.mouse, "group": a, "variant": variant, "n_units_used": K if variant == "matched" else counts[a],
                                 "n_draws": len(acc), "n_draws_skipped_no_edges": skipped_no_edges, "n_draws_single_community": n_tiny,
                                 **df.mean(numeric_only=True).to_dict()})
        print(f"mouse {m.mouse} done", flush=True)
    pm = pd.DataFrame(rows)
    run.table(pm, "per_mouse_all.csv")
    np.savez_compressed(run.dir / "corr_matrices.npz", **store)
    summary = {}
    for variant in ("matched", "unmatched"):
        sub = pm[pm.variant == variant]
        for col, lab in (("q_corrected", "modularity minus rewired null"), ("q_raw", "raw modularity"), ("q_thresholded", f"modularity, top-{cfg.top_edge_frac:.0%} edges"),
                         ("q_null", "null modularity"), ("n_communities", "number of communities")):
            if sub.loc[sub[col].notna(), "mouse"].nunique() < 6:
                run.warn(f"{col}_{variant}: fewer than 6 mice with a value; group table and figure not produced")
                continue
            name = f"{col}_{variant}"
            gt = R.group_table(sub, col, n_boot=cfg.n_boot, seed=cfg.seed)
            run.table(gt, f"groups_{name}.csv")
            run.table(R.paired_table(sub, col, n_boot=cfg.n_boot, seed=cfg.seed), f"paired_{name}.csv")
            R.dots_figure(sub, col, lab, f"Q14 {lab}, {variant} units", str(run.dir / f"fig_{name}"), footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
            summary[name] = gt[["group", "n_mice", "estimate", "lo", "hi", "n_mice_lowest"]].round(4).to_dict(orient="records")
    run.finish(second_path_max_abs_diff_Q_networkx_vs_manual=max_q_diff, summary=summary)


if __name__ == "__main__":
    main()
