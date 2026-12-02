"""Run one-at-a-time parameter sweeps for the analysis choices that have no single obvious value.

Each entry of SWEEPS changes one parameter from its default (all other settings stay at the default), runs the question script with
run_suffix '_sweep_<tag>' so it writes its own folder and cannot be mistaken for the default run, and records the outcome in a manifest. The default value of each
swept parameter is the default run itself (not repeated). Grids are a spread around the default (roughly half and double, or the next natural
alternative) and can be widened by editing SWEEPS. Runs are throttled (2 workers by default, 2 math threads each, below-normal priority).

Manifest: D:/analysis/con2phys/working/parameter_sweeps/<stamp>/manifest.tsv (written after every run: script, overrides, suffix, exit code, seconds, run folder, log).
A sweep that fails is recorded as FAILED with its log path; nothing is skipped silently. Cheap sweeps run first; heavy ones (Q2, Q13, Q15, Q5/Q6) last.
review_answer_dependence.py picks up every '<script>_sweep_*' folder as extra rows tagged [SWEEP ...].

Run: python run_parameter_sweeps.py [--workers N] [--only q10,q14] [--skip-done]
"""
import concurrent.futures as cf
import glob
import json
import os
import re
import subprocess
import sys
import time

sys.path[:0] = [str(d) for d in __import__("pathlib").Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # make the other folders of this repository importable
import con2phys_results as R  # noqa: E402
import con2phys_throttle as TH  # noqa: E402

THREADS = 2
CODE = "D:/code/Github_repositories/con2phys-code"
PY = sys.executable
OUT_ROOT = "D:/analysis/con2phys/working/parameter_sweeps"

# (module, cost class 0=cheap .. 3=heavy, {param: [values to try]}) - one parameter at a time
SWEEPS = [
    ("q07_fast_spiking_density", 0, {"cutoff_ms": [0.3, 0.5], "rate_conjunction_hz": [2.0, 10.0]}),
    ("q04_pairwise_interactions", 0, {"jitter_s": [0.01, 0.05], "drift_window_s": [5.0, 20.0], "n_shift": [50], "min_shift_s": [2.0, 10.0]}),
    ("q10_intrinsic_timescale", 0, {"r2_min": [0.3, 0.7], "acg_fit_start_s": [0.005, 0.02], "acg_max_lag_s": [0.15, 0.4], "min_window_s": [0.25, 1.0],
                                    "win_bin_s": [0.025, 0.1], "tau_max_s": [0.5, 2.0]}),
    ("q14_modularity", 1, {"bin_s": [0.05, 0.2], "top_edge_frac": [0.1, 0.4], "n_null": [50]}),
    ("q08_phase_locking", 1, {"min_epoch_s": [0.15, 0.5], "min_spikes": [20, 100], "power_pcts": ["60,50,90", "95,50,90"], "max_channels": [6, 24]}),
    ("q09_ei_ratio", 1, {"nperseg_s": [1.0, 4.0], "notch_bands_hz": ["48-52,58-62,118-122", "49-51"], "fit_lo_hz": [20.0], "fit_hi_hz": [90.0]}),
    ("q12_segment_variable_c", 2, {"C": [0.01, 0.1, 10.0], "n_folds": [3, 10], "window_s": [0.15, 0.5]}),
    ("q11_info_variable_a", 2, {"C": [0.01, 0.1, 10.0], "n_folds": [3, 10], "min_units_matched": [5]}),
    ("q03_ripples", 3, {"min_dur_s": [0.01, 0.03], "merge_s": [0.01, 0.05], "shared_win_s": [0.02, 0.1]}),
    ("q05_q06_connectivity", 3, {"gc_orders": ["5,10,20", "20,40,80"], "max_channels": [6, 24], "win_s": [1.0, 4.0]}),
    ("q13_dimensionality", 3, {"bin_s": [0.025, 0.1], "max_seg_s": [1.5, 6.0], "var_fraction": [0.7, 0.9]}),
    ("q02_lfp_power", 3, {"nperseg_s": [1.0, 4.0], "artefact_mad_k": [3.0, 8.0]}),
    ("q15_complexity", 3, {"win_s": [0.25, 1.0], "pe_order": [3, 5], "max_trials": [100]}),
]


COUPLED = {("q10_intrinsic_timescale", "win_bin_s"): lambda v: {"win_bins": int(round(0.5 / v))}}


def tag_for(param, value):
    v = re.sub(r"[^0-9A-Za-z]+", "_", str(value).replace(".", "p")).strip("_")
    return f"{param}_{v}"


def build_jobs(only):
    jobs = []
    for module, cost, grid in SWEEPS:
        if only and not any(module.startswith(o) for o in only):
            continue
        for param, values in grid.items():
            for v in values:
                tag = tag_for(param, v)
                extra = COUPLED[(module, param)](v) if (module, param) in COUPLED else {}
                jobs.append({"module": module, "cost": cost, "param": param, "value": v, "suffix": "_sweep_" + tag,
                             "overrides": {param: v, **extra, "run_suffix": "_sweep_" + tag}})
    jobs.sort(key=lambda j: (j["cost"], j["module"], j["param"]))
    return jobs


def has_full_run(folder, overrides=None):
    """True if the folder holds a full run whose receipt config matches every override of the job (so a changed grid value or a coupled override
    re-runs instead of being skipped by --skip-done)."""
    for d in glob.glob(f"D:/analysis/con2phys/working/{folder}/2*/"):
        p = os.path.join(d, "receipt.json")
        if os.path.exists(p):
            rc = json.load(open(p))
            if R.is_full_run(rc) and all(rc.get("config", {}).get(k) == v for k, v in (overrides or {}).items()):
                return True
    return False


def run_job(job, logdir):
    t0 = time.time()
    log = os.path.join(logdir, f"{job['module']}{job['suffix']}.log")
    code = "import sys, json, importlib; m = importlib.import_module(sys.argv[1]); m.main(json.loads(sys.argv[2]))"
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.run([PY, "-X", "faulthandler", "-c", code, job["module"], json.dumps(job["overrides"])], cwd=CODE, stdout=fh, stderr=subprocess.STDOUT,
                            env=TH.child_env(THREADS)).returncode
    txt = open(log, encoding="utf-8", errors="replace").read()
    m = re.search(r"run folder: (.+)", txt)
    return {"module": job["module"], "param": job["param"], "value": job["value"], "suffix": job["suffix"], "exit_code": rc,
            "status": "OK" if rc == 0 and "Traceback" not in txt else "FAILED", "seconds": round(time.time() - t0, 1),
            "run_folder": m.group(1).strip() if m else "", "log": log}


def main():
    args = sys.argv[1:]
    workers = int(args[args.index("--workers") + 1]) if "--workers" in args else 2
    only = args[args.index("--only") + 1].split(",") if "--only" in args else []
    TH.lower_priority()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    outdir = f"{OUT_ROOT}/{stamp}"
    os.makedirs(outdir, exist_ok=True)
    jobs = build_jobs(only)
    if "--skip-done" in args:
        done = [j for j in jobs if has_full_run(j["module"] + j["suffix"], j["overrides"])]
        for j in done:
            print(f"SKIP (already done) {j['module']}{j['suffix']}", flush=True)
        jobs = [j for j in jobs if j not in done]
    print(f"{len(jobs)} sweep runs, {workers} workers, manifest {outdir}/manifest.tsv", flush=True)
    man = f"{outdir}/manifest.tsv"
    with open(man, "w", encoding="utf-8") as fh:
        fh.write("module\tparam\tvalue\tsuffix\texit_code\tstatus\tseconds\trun_folder\tlog\n")
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_job, j, outdir): j for j in jobs}
        for f in cf.as_completed(futs):
            r = f.result()
            with open(man, "a", encoding="utf-8") as fh:
                fh.write("\t".join(str(r[k]) for k in ("module", "param", "value", "suffix", "exit_code", "status", "seconds", "run_folder", "log")) + "\n")
            print(f"{r['status']:6s} {r['module']}{r['suffix']} ({r['seconds']} s)", flush=True)
    n_fail = sum(1 for line in open(man, encoding="utf-8").read().splitlines()[1:] if "\tFAILED\t" in line)
    print(f"sweeps finished; {n_fail} FAILED (see manifest and logs)", flush=True)


if __name__ == "__main__":
    main()
