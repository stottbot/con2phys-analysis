"""Builds the Q6 answer block (choice, table, note) from saved q06 runs and writes it into questionnaire_answers.json (with --write).

Choice 4 = "Not enough data / no differences" (the four buttons left to right: 1 to 2, 3 to 2, 3 to 1, not enough data). The note says that Granger causality
failed its time-reversal control and that the phase-slope index (PSI) gives no fixed delay between the regions.
Table = broadband (1-100 Hz) phase-slope index per option, mean over the 18 mice with the run's 95% bootstrap CI (positive = the first region leads).
Sources: a q06_lfp_psi.py run (PSI and the phase-lag spectra), a q06_amplitude_xcorr.py run (envelope lags), a q06_axc_lag_stats.py run (Wilcoxon signed-rank
tests of those lags), and a q05_q06_connectivity.py run (Granger and its time-reversal control; made before the mains notch and the Q5 cleaning).
Every claim the note's wording depends on is asserted from those tables.
Citations: Nolte et al. 2008 (PSI); Catanese, Carmichael and van der Meer 2016 (phase lag against frequency, envelope cross-correlation).
Run: python q06_answer_table.py [--write]
"""
import argparse
import datetime
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_paths as P  # noqa: E402
import note_layout as NL  # noqa: E402

PSI = Path("D:/analysis/con2phys/working/q06_lfp_psi/20261201_200320")
AXC = Path("D:/analysis/con2phys/working/q06_amplitude_xcorr/20261201_195729")
AXS = Path("D:/analysis/con2phys/working/q06_axc_lag_stats/20261201_203557")
GC = Path("D:/analysis/con2phys/working/q05_q06_connectivity/20261018_143448")
ANS = Path("D:/projects/con2phys/knowledge_base/questionnaire_answers.json")
CHOICE = 4
OPTIONS = ["1>2", "3>2", "3>1"]      # the form's three options, in its order
ALL3 = ["1>2", "1>3", "2>3"]


def fmt(v):
    return f"{v:.3f}"


def build():
    g = pd.read_csv(PSI / "groups_psi_broad_1_100.csv").set_index("group")
    pm = pd.read_csv(PSI / "per_mouse.csv")
    chk = {o: abs(float(pm.loc[pm.group == o, "psi_broad_1_100"].mean()) - float(g.loc[o, "estimate"])) for o in OPTIONS}
    assert max(chk.values()) < 1e-9, chk
    assert int(g.loc[OPTIONS, "n_nan"].sum()) == 0 and int(g.loc[OPTIONS, "n_mice"].min()) == 18
    rows = [[fmt(g.loc[o, "estimate"]), f"{fmt(g.loc[o, 'lo'])} to {fmt(g.loc[o, 'hi'])}", "PSI"] for o in OPTIONS]
    # --- claims in the note ---
    # Granger control: the net direction flipped under time reversal in fewer than half of the mice for two of the three pairs, in every order and window tried
    tr = pd.read_csv(GC / "time_reversal_ok_fraction_by_variant_and_pair.csv")
    for v in tr.variant.unique():
        tv = tr[tr.variant == v].set_index("pair")["flag_time_reversal_ok"]
        assert tv["1-2"] < 0.5 and tv["2-3"] < 0.5 and tv["1-3"] > 0.5, (v, tv.to_dict())
    # the phase lag is flat above 12 Hz, with a bump peaking near theta, where coherence also peaks (all three pairs)
    sp = pd.read_csv(PSI / "coherency_spectra.csv")
    sp = sp[(sp.freq_hz >= 1) & (sp.freq_hz <= 30) & sp.bin_used]
    for pair, s in sp.groupby("pair"):
        ref = np.angle(np.exp(1j * s[np.isclose(s.freq_hz, 20.0)].phase_rad_i_minus_j).mean())
        s = s.assign(d=np.degrees(np.angle(np.exp(1j * (s.phase_rad_i_minus_j - ref)))))          # phase relative to the 20 Hz value, wrapped
        m = s.groupby("freq_hz").d.mean()
        peak_f = float(m.idxmax())
        flat = m[m.index >= 12]
        coh_peak = float(s.groupby("freq_hz").abs_coherency.mean().idxmax())
        assert 5 <= peak_f <= 9, (pair, peak_f)
        assert float(flat.max() - flat.min()) < 8.0 and float(m.max()) > 2 * float(flat.max() - flat.min()) / 2, (pair, float(flat.max() - flat.min()), float(m.max()))
        assert 5 <= coh_peak <= 9, (pair, coh_peak)
    # the PSI is positive over 4-10 Hz and negative over 7-10 Hz for all three pairs (CIs exclude zero), and in most mice
    b4 = pd.read_csv(PSI / "groups_all6_psi_theta_4_10.csv").set_index("group").loc[ALL3]
    b7 = pd.read_csv(PSI / "groups_all6_psi_theta_7_10.csv").set_index("group").loc[ALL3]
    assert (b4["lo"] > 0).all() and (b7["hi"] < 0).all()
    sg = pd.read_csv(PSI / "significant_mice_by_band_and_direction.csv").set_index(["band", "group"])
    assert all(int(sg.loc[("theta_4_10", p), "n_mice_positive"]) >= 14 for p in ALL3) and all(int(sg.loc[("theta_7_10", p), "n_mice_positive"]) <= 4 for p in ALL3)
    # the broadband values have the sign of the low-frequency (4-10 Hz) side for all three pairs
    ga = pd.read_csv(PSI / "groups_all6_psi_broad_1_100.csv").set_index("group").loc[ALL3]
    assert (np.sign(ga["estimate"]) == np.sign(b4["estimate"])).all()
    # envelope lags: same reversal (median positive at 4-10 Hz, negative at 7-10 Hz, all pairs); most of the six theta tests pass Holm p < 0.05
    st = pd.read_csv(AXS / "wilcoxon_lag_vs_zero.csv")
    st = st[st.lag_column == "lag_ms_rank"].set_index(["band", "pair"])
    th = [("theta_4_10", p) for p in ("1-2", "1-3", "2-3")] + [("theta_7_10", p) for p in ("1-2", "1-3", "2-3")]
    assert all(st.loc[k, "median_lag_ms"] > 0 for k in th[:3]) and all(st.loc[k, "median_lag_ms"] < 0 for k in th[3:])
    n_sig = int(sum(st.loc[k, "wilcoxon_p_holm"] < 0.05 for k in th))
    assert n_sig >= 5, n_sig
    note = (
        "The question does not define \"directed\". I took it to mean that one region's LFP leads the other's in time. I first tried Granger causality, "
        "but it failed a control. Reversing the data in time should reverse the direction that Granger causality reports. For two of the three region "
        "pairs, the direction did not reverse in most mice. So the asymmetry it found reflects the signals' spectra and noise, not a direction. Granger "
        "is also distorted when independent sources mix into each LFP (Nolte et al. 2008), so I did not use it.\n"
        "I used the phase-slope index (PSI; Nolte et al. 2008) instead. At each frequency I measured the phase lag between the LFPs of two regions. A "
        "fixed time delay makes that lag grow steadily with frequency, and the slope gives the direction. Signals that reach both sites with no delay, "
        "and mixtures of independent sources, give no slope. I cleaned the LFPs as in Q5 (outlier channels dropped, artifact windows left out, mains "
        "notched) and cut them into 2 s windows. The table shows the PSI summed over 1-100 Hz, as the mean over the 18 mice with a bootstrap 95% CI "
        "over mice. A positive value means the first region leads.\n"
        "In no pair did the phase lag grow steadily with frequency (plotted as in Catanese et al. 2016). It was flat above about 12 Hz, as a shared "
        "signal with no delay would be, with a bump centred near 7 Hz, where the regions were also most coherent. So the sign of the PSI depended on "
        "where the frequency band sat on the bump. It was positive over 4-10 Hz and negative over 7-10 Hz, for all three pairs and in most mice. The "
        "lag between the band-limited amplitude envelopes (Catanese et al. 2016), tested against zero across mice with a Wilcoxon signed-rank test, "
        "reversed in the same way. The broadband values in the table have the sign of the low-frequency side of the bump. These effects were "
        "consistent across mice, but they do not show a fixed delay between the regions. From these data I cannot say which region leads."
    )
    n_lines = len(NL.layout_note(note).split("\n"))
    assert n_lines <= 18, n_lines
    return rows, note, chk, n_lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows, note, chk, n_lines = build()
    out = Path(P.make_run_dir("working", "q06_answer_table"))
    (out / "q06_table_and_note.txt").write_text(f"source: {PSI} (PSI, phase lag), {AXC} (lags), {AXS} (Wilcoxon), {GC} (Granger)\nchoice {CHOICE}\nsecond path abs diffs: {chk}\nlaid-out lines: {n_lines}\nrows: {rows}\n\n{note}\n", encoding="utf-8")
    print("OUT", out, "lines", n_lines)
    print(rows)
    print(note)
    if a.write:
        bk = Path("D:/analysis/con2phys/working/answers_live/backups")
        shutil.copyfile(ANS, bk / f"questionnaire_answers_before_q6_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        d = json.loads(ANS.read_text(encoding="utf-8"))
        q = d["questions"].setdefault("6", {})
        q["choice"], q["rows"], q["note"] = CHOICE, rows, note
        tmp = ANS.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ANS)
        import page_questionnaire_draft as PG
        PG.refresh()
        print("written and refreshed; choice", q.get("choice"))


if __name__ == "__main__":
    main()
