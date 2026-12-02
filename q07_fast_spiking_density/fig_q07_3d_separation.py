"""Q7, narrow-spiking density: three measures per unit, per region, to see where a threshold line or plane could go.

Each unit is one dot. Measures (saved Q7 unit table; waveform measures from the cubic-spline x8 upsampled best-channel waveform):
  trough-to-peak time (ms), half-width of the trough (ms), log10 firing rate (Hz).
Figures (dashed lines and planes are reference cut-offs for orientation only):
  fig_q07_3d_by_region      3-D scatter per region, view zoomed to the central 99% of each measure (units outside are counted in the CSV),
                            plane at the trough-to-peak cut-off
  fig_q07_2d_projections    the three pairwise views, all regions, with the cut-off lines
  fig_q07_histograms        each measure per region (density), cut-off lines; a valley between two bumps is where a threshold could go
Separation table: 1- vs 2-component Gaussian mixture on the z-scored measures per region (BIC, silhouette of the 2-component labels, fraction in the narrow component).
Units with a NaN measure or zero rate are left out and counted.
Run: python fig_q07_3d_separation.py (reads the Q7 run named in SRC; writes a new run folder).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import con2phys_figstyle as FS  # noqa: E402
import con2phys_results as R  # noqa: E402

SRC = Path("D:/analysis/con2phys/working/q07_fast_spiking_density/20261018_131747")
CUT_T2P = 0.4        # ms, reference cut-off for trough-to-peak time
CUT_HW = 0.25        # ms, reference cut-off read from the half-width histogram
CUT_RATE = 2.0       # Hz, rate cut-off of van der Meer and Redish 2009, shown only for reference
LAB = {"t2p_ms": "trough-to-peak (ms)", "halfwidth_ms": "half-width (ms)", "log_rate": "log10 rate (Hz)"}


def main():
    run = R.Run("working", "fig_q07_3d_separation", "fig_q07_3d_separation.py", {"source": str(SRC), "cut_t2p_ms": CUT_T2P, "cut_hw_ms": CUT_HW, "cut_rate_hz": CUT_RATE},
                notes="Threshold-finding views of trough-to-peak, half-width and log firing rate per Region.")
    U = pd.read_csv(SRC / "unit_table.csv")
    n_all = len(U)
    ok = U[["t2p_ms", "halfwidth_ms", "rate_hz"]].notna().all(axis=1) & (U.rate_hz > 0)
    n_left_out = int((~ok).sum())
    if n_left_out:
        run.warn(f"{n_left_out} of {n_all} units left out (NaN waveform measure or zero rate)")
    U = U[ok].copy()
    U["log_rate"] = np.log10(U.rate_hz)
    feats = ["t2p_ms", "halfwidth_ms", "log_rate"]
    FS.apply_style()
    cut = {"t2p_ms": CUT_T2P, "halfwidth_ms": CUT_HW, "log_rate": np.log10(CUT_RATE)}
    # display range: central 99% of each measure; the number of units outside is saved
    lo = {f: float(U[f].quantile(0.005)) for f in feats}
    hi = {f: float(U[f].quantile(0.995)) for f in feats}
    pad = {f: 0.05 * (hi[f] - lo[f]) for f in feats}
    rng_ = {f: (lo[f] - pad[f], hi[f] + pad[f]) for f in feats}
    # --- separation table
    rows = []
    for reg in (1, 2, 3):
        d = U[U.area == reg]
        X = d[feats].to_numpy()
        Z = (X - X.mean(0)) / X.std(0)
        g1 = GaussianMixture(1, random_state=0, n_init=5).fit(Z)
        g2 = GaussianMixture(2, random_state=0, n_init=5).fit(Z)
        lab = g2.predict(Z)
        narrow = int(np.argmin(g2.means_[:, 0]))
        isn = lab == narrow
        sil = float(silhouette_score(Z, lab)) if 0 < isn.sum() < len(Z) else np.nan
        outside = int(((d[feats] < pd.Series({f: rng_[f][0] for f in feats})) | (d[feats] > pd.Series({f: rng_[f][1] for f in feats}))).any(axis=1).sum())
        rows.append({"region": reg, "n_units": len(d), "n_mice": int(d.mouse.nunique()), "bic_1_component": float(g1.bic(Z)), "bic_2_components": float(g2.bic(Z)),
                     "bic_prefers": 2 if g2.bic(Z) < g1.bic(Z) else 1, "silhouette_2_components": sil, "frac_narrow_component": float(isn.mean()),
                     "narrow_mean_t2p_ms": float(X[isn, 0].mean()), "broad_mean_t2p_ms": float(X[~isn, 0].mean()),
                     "frac_t2p_below_cut": float((d.t2p_ms < CUT_T2P).mean()), "frac_halfwidth_below_cut": float((d.halfwidth_ms < CUT_HW).mean()),
                     "frac_both_below_cuts": float(((d.t2p_ms < CUT_T2P) & (d.halfwidth_ms < CUT_HW)).mean()),
                     "frac_both_below_and_rate_above_2hz": float(((d.t2p_ms < CUT_T2P) & (d.halfwidth_ms < CUT_HW) & (d.rate_hz > CUT_RATE)).mean()),
                     "n_units_outside_zoomed_view": outside})
    S = pd.DataFrame(rows)
    run.table(S, "separation_by_region.csv")
    run.table(U, "units_used.csv")
    prov = [f"script: fig_q07_3d_separation.py", f"source: {SRC}\\unit_table.csv", f"run: {run.dir}",
            "measures: trough-to-peak and half-width from the x8 upsampled best-channel waveform; log10 firing rate",
            f"dashed lines/planes: Q7 reference cut-offs t2p {CUT_T2P} ms, half-width {CUT_HW} ms, rate {CUT_RATE} Hz (reference only)"]
    # --- figure 1: 3-D per Region with the trough-to-peak plane
    fig = plt.figure(figsize=(FS.PANEL_WIDTH_IN * 3 + 2, FS.PANEL_HEIGHT_IN))
    for k, reg in enumerate((1, 2, 3), start=1):
        d = U[U.area == reg]
        ax = fig.add_subplot(1, 3, k, projection="3d")
        ax.scatter(d.t2p_ms, d.halfwidth_ms, d.log_rate, s=20, color=FS.REGION_COLORS[reg], alpha=0.6)
        ax.set_xlim(*rng_["t2p_ms"]); ax.set_ylim(*rng_["halfwidth_ms"]); ax.set_zlim(*rng_["log_rate"])
        yy, zz = np.meshgrid(np.linspace(*rng_["halfwidth_ms"], 2), np.linspace(*rng_["log_rate"], 2))
        ax.plot_surface(np.full_like(yy, CUT_T2P), yy, zz, color="black", alpha=0.15, linewidth=0)
        ax.set_xlabel(LAB["t2p_ms"], labelpad=12); ax.set_ylabel(LAB["halfwidth_ms"], labelpad=12); ax.set_zlabel(LAB["log_rate"], labelpad=12)
        ax.set_title(f"{FS.REGION_WORD} {reg}", color=FS.REGION_COLORS[reg], fontweight="bold")
        ax.view_init(elev=18, azim=-50)
        ax.tick_params(labelsize=12)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.05, top=0.92, wspace=0.05)
    FS.save_figure(fig, str(run.dir / "fig_q07_3d_by_region"), prov + ["view zoomed to the central 99% of each measure; units outside are counted in separation_by_region.csv (n_units_outside_zoomed_view); grey plane = trough-to-peak cut-off"])
    # --- figure 2: the three 2-D projections, all Regions
    fig, axs = plt.subplots(1, 3, figsize=(FS.PANEL_WIDTH_IN * 3 + 2, FS.PANEL_HEIGHT_IN))
    for ax, (a, b) in zip(axs, (("t2p_ms", "halfwidth_ms"), ("t2p_ms", "log_rate"), ("halfwidth_ms", "log_rate"))):
        for reg in (3, 2, 1):
            d = U[U.area == reg]
            ax.scatter(d[a], d[b], s=14, color=FS.REGION_COLORS[reg], alpha=0.5)
        ax.axvline(cut[a], color="black", ls="--", lw=2)
        ax.axhline(cut[b], color="black", ls="--", lw=2)
        ax.set_xlim(*rng_[a]); ax.set_ylim(*rng_[b]); ax.set_xlabel(LAB[a]); ax.set_ylabel(LAB[b])
    FS.region_legend(fig)
    fig.subplots_adjust(left=0.07, right=0.99, wspace=0.28)
    FS.save_figure(fig, str(run.dir / "fig_q07_2d_projections"), prov + ["every unit, all Regions; view zoomed to the central 99% of each measure"])
    # --- figure 3: histograms per measure and Region
    fig, axs = plt.subplots(1, 3, figsize=(FS.PANEL_WIDTH_IN * 3 + 2, FS.PANEL_HEIGHT_IN))
    for ax, f in zip(axs, feats):
        bins = np.linspace(rng_[f][0], rng_[f][1], 46)
        for reg in (1, 2, 3):
            ax.hist(U.loc[U.area == reg, f], bins=bins, density=True, histtype="step", linewidth=3, color=FS.REGION_COLORS[reg])
        ax.axvline(cut[f], color="black", ls="--", lw=2)
        ax.set_xlabel(LAB[f]); ax.set_ylabel("density")
        ax.set_xlim(*rng_[f])
    FS.region_legend(fig)
    fig.subplots_adjust(left=0.06, right=0.99, wspace=0.28)
    FS.save_figure(fig, str(run.dir / "fig_q07_histograms"), prov + ["density histograms per Region, 45 bins over the central-99% range"])
    for reg in (1, 2, 3):
        d = U[U.area == reg]
        col = FS.REGION_COLORS[reg]
        fig = plt.figure(figsize=(10, 9))
        ax = fig.add_subplot(1, 1, 1, projection="3d")
        ax.scatter(d.t2p_ms, d.halfwidth_ms, d.log_rate, s=34, color=col, alpha=0.65)
        ax.set_xlim(*rng_["t2p_ms"]); ax.set_ylim(*rng_["halfwidth_ms"]); ax.set_zlim(*rng_["log_rate"])
        yy, zz = np.meshgrid(np.linspace(*rng_["halfwidth_ms"], 2), np.linspace(*rng_["log_rate"], 2))
        ax.plot_surface(np.full_like(yy, CUT_T2P), yy, zz, color="black", alpha=0.15, linewidth=0)
        ax.set_xlabel(LAB["t2p_ms"], labelpad=16); ax.set_ylabel(LAB["halfwidth_ms"], labelpad=16); ax.set_zlabel(LAB["log_rate"], labelpad=16)
        ax.set_title(f"{FS.REGION_WORD} {reg}", color=col, fontweight="bold")
        ax.view_init(elev=18, azim=-50)
        fig.subplots_adjust(left=0.0, right=0.95, bottom=0.02, top=0.93)
        FS.save_figure(fig, str(run.dir / f"fig_q07_region{reg}_3d"), prov + [f"Region {reg} only ({len(d)} units, {d.mouse.nunique()} mice); grey plane = trough-to-peak cut-off"])
        fig, axs = plt.subplots(1, 3, figsize=(FS.PANEL_WIDTH_IN * 3 + 2, FS.PANEL_HEIGHT_IN))
        for ax, (a, b) in zip(axs, (("t2p_ms", "halfwidth_ms"), ("t2p_ms", "log_rate"), ("halfwidth_ms", "log_rate"))):
            ax.scatter(d[a], d[b], s=22, color=col, alpha=0.55)
            ax.axvline(cut[a], color="black", ls="--", lw=2); ax.axhline(cut[b], color="black", ls="--", lw=2)
            ax.set_xlim(*rng_[a]); ax.set_ylim(*rng_[b]); ax.set_xlabel(LAB[a]); ax.set_ylabel(LAB[b])
        fig.suptitle(f"{FS.REGION_WORD} {reg}", color=col, fontweight="bold", fontsize=FS.FONT + 4)
        fig.subplots_adjust(left=0.07, right=0.99, wspace=0.28, bottom=0.14)
        FS.save_figure(fig, str(run.dir / f"fig_q07_region{reg}_2d"), prov + [f"Region {reg} only ({len(d)} units); the three pairwise views"])
        fig, axs = plt.subplots(1, 3, figsize=(FS.PANEL_WIDTH_IN * 3 + 2, FS.PANEL_HEIGHT_IN))
        for ax, f in zip(axs, feats):
            ax.hist(d[f], bins=np.linspace(rng_[f][0], rng_[f][1], 46), color=col, alpha=0.8)
            ax.axvline(cut[f], color="black", ls="--", lw=2)
            ax.set_xlabel(LAB[f]); ax.set_ylabel("units"); ax.set_xlim(*rng_[f])
        fig.suptitle(f"{FS.REGION_WORD} {reg}", color=col, fontweight="bold", fontsize=FS.FONT + 4)
        fig.subplots_adjust(left=0.07, right=0.99, wspace=0.28, bottom=0.14)
        FS.save_figure(fig, str(run.dir / f"fig_q07_region{reg}_histograms"), prov + [f"Region {reg} only ({len(d)} units); counts per bin, 45 bins over the central-99% range"])
    for reg in (1, 2, 3):
        d = U[U.area == reg]
        col = FS.REGION_COLORS[reg]
        fig = plt.figure(figsize=(16, 9))
        gs = fig.add_gridspec(3, 3, left=0.02, right=0.99, top=0.93, bottom=0.07, wspace=0.35, hspace=0.55)
        ax = fig.add_subplot(gs[:, :2], projection="3d")
        ax.scatter(d.t2p_ms, d.halfwidth_ms, d.log_rate, s=30, color=col, alpha=0.65)
        ax.set_xlim(*rng_["t2p_ms"]); ax.set_ylim(*rng_["halfwidth_ms"]); ax.set_zlim(*rng_["log_rate"])
        yy, zz = np.meshgrid(np.linspace(*rng_["halfwidth_ms"], 2), np.linspace(*rng_["log_rate"], 2))
        ax.plot_surface(np.full_like(yy, CUT_T2P), yy, zz, color="black", alpha=0.15, linewidth=0)
        ax.set_xlabel(LAB["t2p_ms"], labelpad=12); ax.set_ylabel(LAB["halfwidth_ms"], labelpad=12); ax.set_zlabel(LAB["log_rate"], labelpad=12)
        ax.view_init(elev=18, azim=-50); ax.tick_params(labelsize=12)
        for r_, (a, b) in enumerate((("t2p_ms", "halfwidth_ms"), ("t2p_ms", "log_rate"), ("halfwidth_ms", "log_rate"))):
            ax2 = fig.add_subplot(gs[r_, 2])
            ax2.scatter(d[a], d[b], s=10, color=col, alpha=0.55)
            ax2.axvline(cut[a], color="black", ls="--", lw=1.5); ax2.axhline(cut[b], color="black", ls="--", lw=1.5)
            ax2.set_xlim(*rng_[a]); ax2.set_ylim(*rng_[b]); ax2.set_xlabel(LAB[a], fontsize=14); ax2.set_ylabel(LAB[b], fontsize=14); ax2.tick_params(labelsize=12)
        fig.suptitle(f"{FS.REGION_WORD} {reg}", color=col, fontweight="bold", fontsize=FS.FONT + 6)
        png = FS.save_figure(fig, str(run.dir / f"fig_q07_region{reg}_globe"), prov + [f"Region {reg} only ({len(d)} units); composite shown in its own self-refreshing window"])
        FS.write_live_page(png, Path(f"D:/analysis/con2phys/working/figure_iteration/q07_region{reg}_live"), title=f"CON2PHYS Region {reg} cell types")
    import json as _json
    import time as _time
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    for reg in (1, 2, 3):
        d = U[U.area == reg]
        col = FS.REGION_COLORS[reg]
        txt = [f"mouse {int(a)} cluster {int(b)} rate {c:.2f} Hz" for a, b, c in zip(d.mouse, d.cluster_id, d.rate_hz)]
        fg = make_subplots(rows=3, cols=3, specs=[[{"type": "scene", "rowspan": 3, "colspan": 2}, None, {}], [None, None, {}], [None, None, {}]], horizontal_spacing=0.08, vertical_spacing=0.12)
        fg.add_trace(go.Scatter3d(x=d.t2p_ms, y=d.halfwidth_ms, z=d.log_rate, mode="markers", marker=dict(size=3.5, opacity=0.75, color=col), text=txt, hoverinfo="text+x+y+z", showlegend=False), row=1, col=1)
        yy, zz = np.meshgrid(np.linspace(*rng_["halfwidth_ms"], 2), np.linspace(*rng_["log_rate"], 2))
        fg.add_trace(go.Surface(x=np.full_like(yy, CUT_T2P), y=yy, z=zz, showscale=False, opacity=0.2, colorscale=[[0, "black"], [1, "black"]], showlegend=False, hoverinfo="skip"), row=1, col=1)
        for r_, (a, b) in enumerate((("t2p_ms", "halfwidth_ms"), ("t2p_ms", "log_rate"), ("halfwidth_ms", "log_rate")), start=1):
            fg.add_trace(go.Scatter(x=d[a], y=d[b], mode="markers", marker=dict(size=4, opacity=0.6, color=col), text=txt, hoverinfo="text", showlegend=False), row=r_, col=3)
            fg.add_vline(x=cut[a], line_dash="dash", line_color="black", row=r_, col=3)
            fg.add_hline(y=cut[b], line_dash="dash", line_color="black", row=r_, col=3)
            fg.update_xaxes(title_text=LAB[a], range=list(rng_[a]), row=r_, col=3)
            fg.update_yaxes(title_text=LAB[b], range=list(rng_[b]), row=r_, col=3)
        fg.update_layout(scene=dict(xaxis_title=LAB["t2p_ms"], yaxis_title=LAB["halfwidth_ms"], zaxis_title=LAB["log_rate"],
                                    xaxis=dict(range=list(rng_["t2p_ms"])), yaxis=dict(range=list(rng_["halfwidth_ms"])), zaxis=dict(range=list(rng_["log_rate"]))),
                         font=dict(size=14), title=dict(text=f"{FS.REGION_WORD} {reg}", font=dict(size=26, color=col)), margin=dict(l=10, r=10, t=50, b=10), template="plotly_white")
        live = Path(f"D:/analysis/con2phys/working/figure_iteration/q07_region{reg}_live")
        live.mkdir(parents=True, exist_ok=True)
        version = _time.strftime("%Y%m%d%H%M%S")
        body = fg.to_html(full_html=False, include_plotlyjs=True, default_width="100vw", default_height="100vh")
        poll = ("<script>var cur=null;function poll(){var s=document.createElement('script');s.src='version.js?t='+Date.now();"
                "s.onload=function(){var L=window.LIVE;if(cur===null){cur=L.version;}else if(L.version!==cur){location.reload();}s.remove();};"
                "s.onerror=function(){s.remove();};document.head.appendChild(s);}poll();setInterval(poll,1000);</script>")
        (live / "version.js").write_text(f"window.LIVE={_json.dumps({'version': version})};", encoding="utf-8")
        (live / "page.html").write_text(f"<!doctype html><meta charset='utf-8'><title>CON2PHYS Region {reg} cell types</title><body style='margin:0'>{body}{poll}</body>", encoding="utf-8")
    import plotly.graph_objects as go
    figp = go.Figure()
    for reg in (1, 2, 3):
        d = U[U.area == reg]
        figp.add_trace(go.Scatter3d(x=d.t2p_ms, y=d.halfwidth_ms, z=d.log_rate, mode="markers", name=f"Region {reg}",
                                    marker=dict(size=3, opacity=0.7, color=FS.REGION_COLORS[reg]),
                                    text=[f"mouse {int(a)} cluster {int(b)} rate {c:.2f} Hz" for a, b, c in zip(d.mouse, d.cluster_id, d.rate_hz)], hoverinfo="text+x+y+z"))
    yy, zz = np.meshgrid(np.linspace(*rng_["halfwidth_ms"], 2), np.linspace(*rng_["log_rate"], 2))
    figp.add_trace(go.Surface(x=np.full_like(yy, CUT_T2P), y=yy, z=zz, showscale=False, opacity=0.2, colorscale=[[0, "black"], [1, "black"]], name="trough-to-peak cut-off", showlegend=True))
    figp.update_layout(scene=dict(xaxis_title=LAB["t2p_ms"], yaxis_title=LAB["halfwidth_ms"], zaxis_title=LAB["log_rate"],
                                  xaxis=dict(range=list(rng_["t2p_ms"])), yaxis=dict(range=list(rng_["halfwidth_ms"])), zaxis=dict(range=list(rng_["log_rate"]))),
                       font=dict(size=16), legend=dict(font=dict(size=20)), margin=dict(l=0, r=0, t=10, b=0))
    figp.write_html(str(run.dir / "fig_q07_3d_rotatable.html"), include_plotlyjs=True)
    for reg in (1, 2, 3):
        fr = go.Figure(data=[t for t in figp.data if t.name in (f"Region {reg}", "trough-to-peak cut-off")], layout=figp.layout)
        fr.write_html(str(run.dir / f"fig_q07_region{reg}_3d_rotatable.html"), include_plotlyjs=True)
    Path(str(run.dir / "fig_q07_3d_rotatable.html.provenance.txt")).write_text("\n".join(prov + ["rotatable plotly page; axes zoomed to the central 99% of each measure; dark plane = trough-to-peak cut-off"]), encoding="utf-8")
    run.finish(n_units_total=n_all, n_units_left_out=n_left_out, separation=S.round(4).to_dict(orient="records"))
    print(run.dir)
    print(S.round(3).T.to_string())


if __name__ == "__main__":
    main()
