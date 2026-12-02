"""Run a list of labelled alternative and re-run jobs of the question scripts, a few at a time, and write a manifest.

Each job = (stage, module, overrides). SETS holds named job lists: runs with duplicate units removed, a full re-run of the default analyses, a resume list,
and two alternatives for the Q3 ripple detection (a different frequency band; the van der Meer lab's ripple detection rules, 140-220 Hz, 3 SD threshold,
25 ms minimum, 5 SD peak). Stages run in order (a later stage may depend on an earlier one, e.g. the Q9 duplicates-removed run reads the
duplicates-removed Q7 unit table); jobs inside a stage run in parallel (2 workers by default, 2 math threads each, below-normal priority).
Every alternative writes its own folder through run_suffix, so it cannot be mistaken for a default run. Manifest:
D:/analysis/con2phys/working/alternative_runs/<stamp>/manifest.tsv (written after every job; a failure is recorded with its log, never skipped silently).

Run: python run_alternatives.py [--workers N] [--set NAME] [--skip-after YYYYMMDD_HHMMSS]
"""
import concurrent.futures as cf
import glob
import json
import os
import subprocess
import sys
import time

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_throttle as TH  # noqa: E402

THREADS = 2
CODE = "D:/code/Github_repositories/con2phys-code"
PY = sys.executable
OUT_ROOT = "D:/analysis/con2phys/working/alternative_runs"
DUP = {"drop_units": "latest", "run_suffix": "_alt_dupsremoved"}

SETS = {
    "s4_dups_and_fixes": [
        (1, "q07_fast_spiking_density", {}),
        (1, "q07_fast_spiking_density", dict(DUP)),
        (1, "q01_firing_rate", {}),
        (2, "q09_ei_ratio", {}),
        (2, "q09_ei_ratio", dict(DUP, q07_folder="q07_fast_spiking_density_alt_dupsremoved")),
        (2, "q04_pairwise_interactions", dict(DUP)),
        (2, "q08_phase_locking", dict(DUP)),
        (2, "q10_intrinsic_timescale", dict(DUP)),
        (2, "q11_info_variable_a", {}),
        (2, "q11_info_variable_a", dict(DUP)),
        (2, "q12_segment_variable_c", {}),
        (2, "q12_segment_variable_c", dict(DUP)),
        (2, "q14_modularity", dict(DUP)),
    ],
    "s5_primaries": [
        (1, "q01_firing_rate", {}), (1, "q07_fast_spiking_density", {}), (1, "q10_intrinsic_timescale", {}), (1, "q04_pairwise_interactions", {}),
        (1, "q14_modularity", {}), (1, "q08_phase_locking", {}),
        (2, "q09_ei_ratio", {}), (2, "q11_info_variable_a", {}), (2, "q12_segment_variable_c", {}), (2, "q02_lfp_power", {}), (2, "q13_dimensionality", {}),
        (3, "q03_ripples", {}), (3, "q05_q06_connectivity", {}), (3, "q15_complexity", {}),
    ],
    "s4_resume": [
        (1, "q14_modularity", dict(DUP)),
        (1, "q12_segment_variable_c", {}),
        (1, "q12_segment_variable_c", dict(DUP)),
        (1, "q11_info_variable_a", {}),
        (1, "q11_info_variable_a", dict(DUP)),
        (1, "q05_q06_connectivity", {}),
        (1, "q05_q06_connectivity", dict(DUP)),
        (1, "q13_dimensionality", dict(DUP)),
        (1, "q15_complexity", {}),
        (1, "q15_complexity", dict(DUP)),
        (1, "q03_ripples", {"notch_hz": "120,180", "run_suffix": "_alt_notch120_180"}),
    ],
    "q3_band140_220": [
        (1, "q03_ripples", {"bands": "140-220,100-200,80-160", "run_suffix": "_alt_band140_220"}),
    ],
    "q3_lab_swr_rules": [
        (1, "q03_ripples", {"bands": "140-220,100-200", "min_dur_s": 0.026, "min_peak_z": 5.0, "run_suffix": "_alt_lab_swr_rules"}),
    ],
}


def run_job(job, logdir):
    stage, module, ov = job
    t0 = time.time()
    tag = ov.get("run_suffix", "") or "_primary"
    log = os.path.join(logdir, f"{module}{tag}.log")
    code = "import sys, json, importlib; m = importlib.import_module(sys.argv[1]); m.main(json.loads(sys.argv[2]))"
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.run([PY, "-X", "faulthandler", "-c", code, module, json.dumps(ov)], cwd=CODE, stdout=fh, stderr=subprocess.STDOUT,
                            env=TH.child_env(THREADS)).returncode
    folder = ""
    for ln in open(log, encoding="utf-8", errors="replace"):
        if "run folder:" in ln:
            folder = ln.split("run folder:")[-1].strip()
    return dict(stage=stage, module=module, overrides=json.dumps(ov), exit_code=rc, status="OK" if rc == 0 else "FAILED",
                seconds=round(time.time() - t0, 1), run_folder=folder, log=log)


def main():
    args = sys.argv[1:]
    workers = int(args[args.index("--workers") + 1]) if "--workers" in args else 2
    name = args[args.index("--set") + 1] if "--set" in args else "s4_dups_and_fixes"
    jobs = SETS[name]
    TH.lower_priority()
    if "--skip-after" in args:   # resume: skip jobs whose run folder got a receipt after the given stamp (YYYYMMDD_HHMMSS); listed, never silent
        after = args[args.index("--skip-after") + 1]
        keep = []
        for j in jobs:
            folder = j[1] + j[2].get("run_suffix", "")
            done = [d for d in glob.glob(f"D:/analysis/con2phys/working/{folder}/2*/") if os.path.basename(d.rstrip("/\\")) > after
                    and os.path.exists(os.path.join(d, "receipt.json"))]
            if done:
                print(f"SKIP (done after {after}) {folder}: {os.path.basename(done[-1].rstrip('/' + chr(92)))}", flush=True)
            else:
                keep.append(j)
        jobs = keep
    out = os.path.join(OUT_ROOT, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out)
    man = os.path.join(out, "manifest.tsv")
    cols = ["stage", "module", "overrides", "exit_code", "status", "seconds", "run_folder", "log"]
    with open(man, "w", encoding="utf-8") as fh:
        fh.write("\t".join(cols) + "\n")
    print(f"{len(jobs)} jobs in set {name}, {workers} workers, manifest {man}", flush=True)
    for st in sorted({j[0] for j in jobs}):
        with cf.ThreadPoolExecutor(workers) as ex:
            for r in ex.map(lambda j: run_job(j, out), [j for j in jobs if j[0] == st]):
                with open(man, "a", encoding="utf-8") as fh:
                    fh.write("\t".join(str(r[c]) for c in cols) + "\n")
                print(f"{r['status']:6} stage {r['stage']} {r['module']} {r['overrides']} ({r['seconds']} s)", flush=True)
    print("done:", man, flush=True)


if __name__ == "__main__":
    main()
