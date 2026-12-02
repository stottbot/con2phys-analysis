"""Q6: directed functional connectivity = phase-slope index (PSI; Nolte et al. 2008) between the regions' LFPs, on the Q5 pipeline.

Why PSI: it is the van der Meer lab's practice (Catanese, Carmichael and van der Meer 2016; Carmichael, Yuen and van der Meer 2019 use PSI and argue against
Granger because independent noise on a common signal makes Granger name a driver falsely; Nolte et al. 2008 show the same). This analysis uses the LFP only.
The script reports estimates and confidence intervals and does not pick an answer.
Definition (Nolte 2008, eq. 3-4): coherency C_ij(f) = <S_ij(f)> / sqrt(<S_ii(f)><S_jj(f)>) with S_ij = X_i conj(X_j); PSI_ij = Im( sum_{f in F} conj(C_ij(f)) C_ij(f+df) ).
Positive PSI_ij = region i leads region j (information flow i -> j); PSI_ji = -PSI_ij. Spectra as in the paper: 2 s Hann windows, 50% overlap (df = 0.5 Hz).
Per mouse, the LFP is cleaned exactly as in q05_lfp_wpli.py (outlier-power channels dropped and the rest averaged, artifact windows left out, mains notched).
  - psi_<band>   : the raw (unnormalised) PSI summed over the band's frequency bins (bigger bands sum more terms: compare regions within a band, not bands).
  - psin_<band>  : PSI divided by its jackknife standard deviation (paper eq. 6; here a delete-one-block jackknife over n_jack contiguous blocks of the kept
                   windows, std = sqrt(K) * sd of the K leave-one-out values as in the paper); the paper calls |psin| > 2 significant.
  - mains bins   : frequency bins within notch_guard_hz of the mouse's notched mains frequency or a harmonic are left out of the sum (a term is used only when
                   both of its bins are kept); the count left out is saved. Without this a notched bin would enter two terms of the low-gamma sum.
Second path: eq. 5 of the paper, sum |C(f)||C(f+df)| sin(phase(f+df) - phase(f)), must equal eq. 3 to 1e-12.
Self-tests: (a) a delayed copy plus independent noise gives a positive normalised PSI above 2; (b) two mixtures of the same two independent sources give |psin| below 3.
Checkpointed per mouse. Run: python q06_lfp_psi.py
"""
import dataclasses
import sys

import numpy as np
import pandas as pd
from scipy import signal

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_checkpoint as CK  # noqa: E402
import con2phys_io as IO  # noqa: E402
import con2phys_lfp as LF  # noqa: E402
import con2phys_results as R  # noqa: E402
import con2phys_throttle as TH  # noqa: E402
import q05_lfp_wpli as Q5  # noqa: E402  (clean_signal and robust_z: one definition of the cleaning)
from con2phys_config import StrictConfig  # noqa: E402

PAIRS = [(1, 2), (1, 3), (2, 3)]
OFFERED = ["1>2", "3>2", "3>1"]      # the directions the questionnaire offers for Q6


@dataclasses.dataclass(frozen=True)
class PsiConfig(StrictConfig):
    fmt: str = "py"
    mice: str = ""
    bands: str = "broad_1_100=1-100,theta_4_10=4-10,theta_7_10=7-10,beta_15_25=15-25,lowgamma_45_65=45-65,highgamma_70_90=70-90"
    win_s: float = 2.0                 # Nolte 2008 used 2 s segments (0.5 Hz resolution)
    chan_mad_z: float = 3.0            # same as q05_lfp_wpli
    win_mad_z: float = 5.0             # same as q05_lfp_wpli
    mains_notch: bool = True
    notch_guard_hz: float = 1.0        # bins this close to a notched frequency are left out of the PSI sum
    n_jack: int = 20                   # jackknife blocks for the normalised PSI
    run_suffix: str = ""
    n_boot: int = 10000
    seed: int = 0


def coherency(Zi, Zj):
    Sxy = (Zi * np.conj(Zj)).mean(1)
    return Sxy / np.sqrt((np.abs(Zi) ** 2).mean(1) * (np.abs(Zj) ** 2).mean(1))


def psi_sum(C, idx):
    """Nolte 2008 eq. 3 over the term index idx (term k uses bins k and k+1)."""
    return float(np.imag(np.sum(np.conj(C[idx]) * C[idx + 1])))


def psi_sum_eq5(C, idx):
    a, ph = np.abs(C), np.angle(C)
    return float(np.sum(a[idx] * a[idx + 1] * np.sin(ph[idx + 1] - ph[idx])))


def psi_with_jackknife(Zi, Zj, idx, n_jack):
    """(raw PSI, normalised PSI, jackknife sd). Blocks are contiguous sets of the kept windows."""
    raw = psi_sum(coherency(Zi, Zj), idx)
    nW = Zi.shape[1]
    K = min(n_jack, nW)
    if K < 3 or len(idx) == 0:
        return raw, np.nan, np.nan
    edges = np.linspace(0, nW, K + 1).round().astype(int)
    loo = np.empty(K)
    keep = np.ones(nW, dtype=bool)
    for k in range(K):
        keep[:] = True
        keep[edges[k]:edges[k + 1]] = False
        loo[k] = psi_sum(coherency(Zi[:, keep], Zj[:, keep]), idx)
    sd = float(np.sqrt(K) * loo.std(ddof=0))
    return raw, (raw / sd if sd > 0 else np.nan), sd


def stft_(x, fs, nper, nover):
    return signal.stft(x, fs=fs, window="hann", nperseg=nper, noverlap=nover, detrend="constant", boundary=None, padded=False)


def self_test(seed=5):
    fs, n = 500.0, int(500 * 240)
    rng = np.random.default_rng(seed)
    nper, nover = 1000, 500
    lowpass = signal.butter(4, 100, btype="low", fs=fs, output="sos")
    s = signal.sosfiltfilt(lowpass, rng.standard_normal(n + 10))
    x, y = s[10:], s[5:-5] + 0.0                         # y(t) = x(t - 5 samples): x leads by 10 ms
    x = x + 0.5 * rng.standard_normal(n) * x.std(); y = y + 0.5 * rng.standard_normal(n) * y.std()
    f, _, Zx = stft_(x, fs, nper, nover); _, _, Zy = stft_(y, fs, nper, nover)
    idx = np.flatnonzero((f >= 4) & (f <= 40))[:-1]
    a = psi_with_jackknife(Zx, Zy, idx, 20)
    s1, s2 = signal.sosfiltfilt(lowpass, rng.standard_normal(n)), signal.sosfiltfilt(signal.butter(2, 12, btype="low", fs=fs, output="sos"), rng.standard_normal(n))
    u, v = s1 + 0.3 * s2 / s2.std() * s1.std(), 0.4 * s1 + s2 / s2.std() * s1.std()      # instantaneous mixtures of two independent sources: no flow
    _, _, Zu = stft_(u, fs, nper, nover); _, _, Zv = stft_(v, fs, nper, nover)
    b = psi_with_jackknife(Zu, Zv, idx, 20)
    assert a[0] > 0 and a[1] > 2, f"PSI self-test (delay) failed: {a}"
    assert abs(b[1]) < 3, f"PSI self-test (mixture) failed: {b}"
    return a[1], b[1]


def main(cfg_dict=None):
    cfg = PsiConfig.from_dict(cfg_dict)
    TH.lower_priority()
    BANDS = {kv.split("=")[0]: tuple(float(v) for v in kv.split("=")[1].split("-")) for kv in cfg.bands.split(",")}
    fs = IO.LFP_FS
    nper, nover = int(cfg.win_s * fs), int(cfg.win_s * fs) // 2
    st = self_test()
    run = R.Run("working", "q06_lfp_psi" + cfg.run_suffix, "q06_lfp_psi.py", cfg.to_dict(),
                notes=f"Q6 phase-slope index (Nolte 2008) between region LFPs on the Q5 cleaning (outlier channels dropped, artifact windows out, mains notched). Self-test normalised PSI: delay {st[0]:.1f}, mixture {st[1]:.2f}.")
    mains = LF.mains_table() if cfg.mains_notch else None
    mice = [int(x) for x in cfg.mice.split(",")] if cfg.mice else None
    ck = CK.Checkpoint(run, cfg.to_dict(), "q06_lfp_psi.py", mice)
    rows, spec_rows = ck.list(), ck.list()
    cks = ck.state(max_diff=0.0)
    for m in ck.mice(IO.all_mice, cfg.fmt):
        LF.use_notched(m, cfg.mains_notch)
        for w_ in m.warnings:
            run.warn(f"mouse {m.mouse}: {w_}")
        sig, nch, nkeep, Z, logp = {}, {}, {}, {}, {}
        for a in IO.AREAS:
            sig[a], nch[a], nkeep[a] = Q5.clean_signal(m.lfp[a], fs, cfg.chan_mad_z)
            if nkeep[a] < 0.75 * nch[a]:
                run.warn(f"mouse {m.mouse} region {a}: {nch[a] - nkeep[a]} of {nch[a]} channels dropped as power outliers")
        n = min(len(s) for s in sig.values())
        for a in IO.AREAS:
            f, _, Z[a] = stft_(sig[a][:n], fs, nper, nover)
            b = (f >= 1) & (f <= 100)
            logp[a] = np.log10((np.abs(Z[a][b]) ** 2).sum(axis=0))
        bad = np.zeros(Z[1].shape[1], dtype=bool)
        for a in IO.AREAS:
            bad |= Q5.robust_z(logp[a]) > cfg.win_mad_z
        good = ~bad
        if bad.mean() > 0.20:
            run.warn(f"mouse {m.mouse}: {bad.mean():.0%} of windows left out as artifacts")
        # frequency bins near a notched mains line are left out of the PSI sum
        binok = np.ones(len(f), dtype=bool)
        f0 = int(mains.loc[m.mouse, "mains_hz"]) if mains is not None else 0
        if f0 > 0:
            for h in LF.harmonics(f0):
                binok &= np.abs(f - h) > cfg.notch_guard_hz
        termok = binok[:-1] & binok[1:]
        for (i, j) in PAIRS:
            Zi, Zj = Z[i][:, good], Z[j][:, good]
            C = coherency(Zi, Zj)
            row = {"mouse": m.mouse, "n_windows": int(good.sum()), "frac_windows_left_out": float(bad.mean()), "mains_hz": f0}
            vals = {}
            for bname, (lo, hi) in BANDS.items():
                inb = np.flatnonzero((f >= lo) & (f <= hi))[:-1]
                idx = inb[termok[inb]]
                raw, norm, sd = psi_with_jackknife(Zi, Zj, idx, cfg.n_jack)
                cks["max_diff"] = max(cks["max_diff"], abs(raw - psi_sum_eq5(C, idx)))
                vals[bname] = (raw, norm, len(inb) - len(idx), len(idx))
            for d, sgn in ((f"{i}>{j}", 1.0), (f"{j}>{i}", -1.0)):          # PSI_ji = -PSI_ij
                r_ = dict(row, group=d)
                for bname, (raw, norm, nout, nterm) in vals.items():
                    r_[f"psi_{bname}"] = sgn * raw
                    r_[f"psin_{bname}"] = sgn * norm
                    r_[f"nterms_{bname}"] = nterm
                    r_[f"nterms_left_out_{bname}"] = nout
                rows.append(r_)
            keepf = f <= 100
            spec_rows.extend((m.mouse, f"{i}-{j}", float(ff), float(np.abs(c)), float(np.angle(c)), bool(ok)) for ff, c, ok in zip(f[keepf], C[keepf], binok[keepf]))
        print(f"mouse {m.mouse} done", flush=True)
    D = pd.DataFrame(rows)
    run.table(D, "per_mouse.csv")
    run.table(pd.DataFrame(spec_rows, columns=["mouse", "pair", "freq_hz", "abs_coherency", "phase_rad_i_minus_j", "bin_used"]), "coherency_spectra.csv")
    Doff = D[D.group.isin(OFFERED)]
    summary, sigc = {}, []
    for bname in BANDS:
        for pre in ("psi", "psin"):
            col = f"{pre}_{bname}"
            gt = R.group_table(Doff, col, n_boot=cfg.n_boot, seed=cfg.seed)
            run.table(gt, f"groups_{col}.csv")
            run.table(R.paired_table(Doff, col, n_boot=cfg.n_boot, seed=cfg.seed), f"paired_{col}.csv")
            run.table(R.group_table(D, col, n_boot=cfg.n_boot, seed=cfg.seed), f"groups_all6_{col}.csv")
            R.dots_figure(Doff, col, col, f"Q6 {col} (the three offered directions)", str(run.dir / f"fig_{col}"), footer=run.footer(), n_boot=cfg.n_boot, seed=cfg.seed)
            summary[col] = gt[["group", "n_mice", "estimate", "lo", "hi", "n_mice_highest", "n_mice_lowest"]].round(5).to_dict(orient="records")
        for g, sub in D.groupby("group"):
            v = sub[f"psin_{bname}"]
            sigc.append({"band": bname, "group": g, "n_mice": int(v.notna().sum()), "n_mice_psin_above_2": int((v > 2).sum()), "n_mice_psin_below_minus_2": int((v < -2).sum()),
                         "n_mice_positive": int((sub[f"psi_{bname}"] > 0).sum())})
    S = pd.DataFrame(sigc)
    run.table(S, "significant_mice_by_band_and_direction.csv")
    if cks["max_diff"] > 1e-12:
        run.warn(f"SECOND PATH MISMATCH: max abs PSI difference eq.3 vs eq.5 {cks['max_diff']}")
    ck.finish()
    run.finish(second_path_max_abs_diff_psi_eq3_vs_eq5=cks["max_diff"], self_test_normalised_psi={"delay": st[0], "mixture": st[1]}, summary=summary)


if __name__ == "__main__":
    main()
