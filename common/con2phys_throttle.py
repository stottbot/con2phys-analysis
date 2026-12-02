"""Keep batch runs from saturating the workstation (2 workers x 2 math threads, below-normal priority).

child_env(threads): environment for a child run with the math libraries capped at `threads` threads (numpy/scipy/sklearn use MKL/OpenMP and would
    otherwise take every core in every process).
lower_priority(): puts THIS process at below-normal priority; Windows children inherit it, so other programs get the CPU first.
"""
import os

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def child_env(threads=2):
    env = dict(os.environ)
    for v in THREAD_VARS:
        env[v] = str(int(threads))
    return env


def lower_priority():
    try:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
        return True
    except Exception as e:   # never silent: say it could not be lowered
        print(f"WARNING: could not lower process priority: {e}", flush=True)
        return False
