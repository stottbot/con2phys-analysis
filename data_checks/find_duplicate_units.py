"""Duplicate-unit check. Read-only on the data.

A duplicate = two clusters in the same area whose spikes coincide: most spikes of the smaller unit have a spike of the other unit within
coincidence_window_s (the same neuron sorted twice). Two steps, both saved:
  1. every within-area unit pair: Pearson r of 100 ms spike counts over the recording [0, duration) (same binning as Q4);
  2. every pair with r >= r_candidate: fraction of the smaller unit's spikes with a partner within the window, next to the fraction expected
     by chance for independent firing (2 * window * partner rate, Poisson approximation).
A pair is flagged when the coincidence fraction >= dup_frac_threshold. Flagged pairs are joined into groups (a clique of several units is one
group); in each group the unit with the most spikes is kept and the rest go on the drop list (drop_list.csv), which the question scripts read for
their 'duplicates removed' sensitivity runs. Nothing is excluded from the default analyses by this script.

Run: python find_duplicate_units.py
"""
import dataclasses
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_io as IO  # noqa: E402
import con2phys_results as R  # noqa: E402
from con2phys_config import StrictConfig  # noqa: E402


@dataclasses.dataclass(frozen=True)
class DupConfig(StrictConfig):
    bin_s: float = 0.1                    # step 1 binning (Q4's bin)
    r_candidate: float = 0.3              # pairs at or above this r go to step 2 (loose on purpose: step 2 decides)
    coincidence_window_s: float = 0.0005  # +-0.5 ms
    dup_frac_threshold: float = 0.5
    mice: str = ""                        # '' = all 18


def coincidence_fraction(a, b, win):
    """fraction of spikes in a with a spike of b within +-win (a, b sorted)."""
    if len(a) == 0 or len(b) == 0:
        return np.nan
    i = np.searchsorted(b, a)
    left = np.abs(a - b[np.clip(i - 1, 0, len(b) - 1)])
    right = np.abs(b[np.clip(i, 0, len(b) - 1)] - a)
    return float((np.minimum(left, right) <= win).mean())


def main(cfg_dict=None):
    cfg = DupConfig.from_dict(cfg_dict)
    run = R.Run("working", "duplicate_units", "find_duplicate_units.py", cfg.to_dict(),
                notes="Flags same-neuron-twice pairs; writes drop_list.csv for the 'duplicates removed' sensitivity runs. No default analysis changes.")
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else list(range(1, 19))
    pairs, n_pairs_total = [], 0
    for m in IO.all_mice(mice=mice):
        for w_ in m.warnings:
            run.warn(f"mouse {m.mouse}: {w_}")
        edges = np.arange(0, m.duration_s + cfg.bin_s / 2, cfg.bin_s)
        for a in IO.AREAS:
            ids = m.area_units(a)
            if len(ids) < 2:
                continue
            sp = {int(u): m.spikes[int(u)][(m.spikes[int(u)] >= 0) & (m.spikes[int(u)] < m.duration_s)] for u in ids}
            X = np.array([np.histogram(sp[int(u)], edges)[0] for u in ids], dtype=float)
            with np.errstate(invalid="ignore", divide="ignore"):
                C = np.corrcoef(X)
            iu = np.triu_indices(len(ids), 1)
            n_pairs_total += len(iu[0])
            for i, j in zip(*iu):
                r = C[i, j]
                if not np.isfinite(r) or r < cfg.r_candidate:
                    continue
                u, v = int(ids[i]), int(ids[j])
                small, big = (u, v) if len(sp[u]) <= len(sp[v]) else (v, u)
                frac = coincidence_fraction(sp[small], sp[big], cfg.coincidence_window_s)
                chance = min(1.0, 2 * cfg.coincidence_window_s * len(sp[big]) / m.duration_s)
                pairs.append(dict(mouse=m.mouse, area=a, unit_small=small, unit_big=big, n_spikes_small=len(sp[small]), n_spikes_big=len(sp[big]),
                                  r_100ms=float(r), coincidence_frac=frac, chance_frac=chance, flagged=bool(frac >= cfg.dup_frac_threshold)))
        print(f"mouse {m.mouse} done", flush=True)
    P = pd.DataFrame(pairs)
    run.table(P, "candidate_pairs.csv")
    F = P[P.flagged] if len(P) else P
    # join flagged pairs into groups per mouse-area; keep the unit with the most spikes
    drops = []
    for (mo, ar), sub in F.groupby(["mouse", "area"]):
        parent = {}

        def find(x):
            while parent.setdefault(x, x) != x:
                x = parent[x]
            return x
        nsp = {}
        for _, r_ in sub.iterrows():
            parent[find(r_.unit_small)] = find(r_.unit_big)
            nsp[r_.unit_small], nsp[r_.unit_big] = r_.n_spikes_small, r_.n_spikes_big
        comps = {}
        for u in nsp:
            comps.setdefault(find(u), []).append(u)
        for k, members in enumerate(comps.values()):
            keep = max(members, key=lambda u: nsp[u])
            for u in members:
                if u != keep:
                    drops.append(dict(mouse=int(mo), area=int(ar), cluster_id=int(u), kept_partner=int(keep), group_size=len(members)))
    D = pd.DataFrame(drops, columns=["mouse", "area", "cluster_id", "kept_partner", "group_size"])
    run.table(D, "drop_list.csv")
    # figure: every candidate pair
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for a, c in zip(IO.AREAS, ("C0", "C1", "C2")):
        s = P[P.area == a] if len(P) else P
        if len(s):
            ax.plot(s.r_100ms, s.coincidence_frac, "o", color=c, ms=5, alpha=0.7, label=f"Area {a} ({len(s)} pairs, {int(s.flagged.sum())} flagged)")
    ax.axhline(cfg.dup_frac_threshold, color="C3", ls="--", lw=1)
    ax.text(ax.get_xlim()[0], cfg.dup_frac_threshold, f"  flag threshold {cfg.dup_frac_threshold}", color="C3", va="bottom", fontsize=10)
    ax.set_xlabel("spike-count correlation r (100 ms bins)")
    ax.set_ylabel(f"fraction of smaller unit's spikes\nwith a partner within {cfg.coincidence_window_s * 1000:.1f} ms")
    ax.set_title(f"Duplicate-unit check: {len(P)} within-area pairs with r >= {cfg.r_candidate} (of {n_pairs_total})", loc="left")
    if len(P):
        vx = np.r_[P.r_100ms, cfg.r_candidate]
        vy = np.r_[P.coincidence_frac.dropna(), 0, cfg.dup_frac_threshold]
        ax.set_xlim(vx.min() - 0.02, vx.max() + 0.02)
        ax.set_ylim(vy.min() - 0.03, max(vy.max(), 1.0) + 0.03)
    ax.legend(loc="center right", fontsize=10)
    fig.tight_layout()
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(run.dir / f"fig_duplicate_pairs.{ext}", **kw)
    plt.close(fig)
    R.write_provenance(run.dir / "fig_duplicate_pairs.png", run.footer())
    summ = {"n_within_area_pairs": int(n_pairs_total), "n_candidates": int(len(P)), "n_flagged_pairs": int(len(F)),
            "n_units_to_drop": int(len(D)),
            "flagged_by_area": {int(k): int(v) for k, v in F.area.value_counts().items()} if len(F) else {},
            "drop_by_mouse_area": {f"{int(k[0])}|{int(k[1])}": int(v) for k, v in D.groupby(["mouse", "area"]).size().items()} if len(D) else {}}
    print(summ, flush=True)
    run.finish(summary=summ)


if __name__ == "__main__":
    main()
