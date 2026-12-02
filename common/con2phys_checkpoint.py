"""Per-mouse checkpoints for the long question scripts.

Without checkpoints a run writes nothing until after the last mouse, so a killed run loses everything.
Here each finished mouse is saved to disk the moment its loop body ends (atomic: .tmp then rename). A restart with the same settings and the same code
skips the saved mice, restores what they added to the accumulators, and computes only the rest. Outputs are unchanged (same tables, same order).

Use (the loop body stays as it was):
    ck = CK.Checkpoint(run, cfg.to_dict(), script="q02_lfp_power.py", mice=mice)
    rows = ck.list(); psd_store = ck.dict(); st = ck.state(check={})      # accumulators that cross mice: register them, do not rebind them
    for m in ck.mice(IO.all_mice, cfg.fmt):                                  # yields only the mice still to compute, saves each when its body ends
        ...body...
    ck.finish()                                                              # just before run.finish(...): closes the checkpoint set

What is saved per mouse: the new items of each registered list, the new keys of each registered dict, the full registered state dict, the new
run.warnings, and run.extra as it stands. Pickle, so restored objects are the same objects (final tables are byte-identical to an uninterrupted run).

Rules for partial work:
  - Fingerprint = full config + the mouse list + a content hash of the script and every shared module. A different fingerprint never resumes:
    an unfinished checkpoint set from other settings or other code is reported as a WARNING (and lands in the receipt), not used.
  - Only a contiguous prefix of the mouse list is restored; a later file after a gap is renamed *.unused and recomputed.
  - Nothing is overwritten or deleted: a finished set is renamed '<fingerprint>__done_<run folder>' so a later deliberate re-run starts fresh.
  - Test hook: environment variable C2P_CKPT_KILL_AFTER=N hard-exits the process (no cleanup) once N mice are saved; off unless set.
A script that does not call Checkpoint behaves exactly as before.
"""
import copy
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

import con2phys_paths as P

CODE_DIR = Path(__file__).resolve().parent
SHARED = ["con2phys_io.py", "con2phys_results.py", "con2phys_stats.py", "con2phys_config.py", "con2phys_paths.py", "con2phys_units.py",
          "trial_common.py", "con2phys_checkpoint.py"]
ROOT = P.ANALYSIS_ROOT / "working" / "_checkpoints"


def _file_hash(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _versions():
    import numpy, pandas, scipy
    v = {"python": sys.version.split()[0], "numpy": numpy.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__}
    try:
        import sklearn
        v["sklearn"] = sklearn.__version__
    except ImportError:
        pass
    return v


def fingerprint(config, script, ids, drop_list_path=None):
    """sha256 over the config, the mouse ids, the bytes of the script and shared modules, the CONTENT of the drop-list file the config points to (a 'latest' list
    can change between a kill and a resume) and the Python/numpy/pandas/scipy/sklearn versions; first 12 hex characters."""
    parts = {"config": config, "ids": list(ids), "files": {f: _file_hash(CODE_DIR / f) for f in [script] + SHARED if (CODE_DIR / f).exists()},
             "drop_list": _file_hash(drop_list_path) if drop_list_path else None, "versions": _versions()}
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12], parts["files"]


class Checkpoint:
    def __init__(self, run, config, script, mice=None):
        self.run = run
        self.ids = [int(x) for x in (mice or range(1, 19))]
        self.config, self.script = config, script
        self.base = ROOT / run.name        # fp and dir are fixed in mice(), after the drop list (if any) has been loaded into run.extra
        self.fp = self.dir = self.file_hashes = None
        self._lists, self._dicts, self._state = [], [], {}
        self.restored, self.computed = [], []
        self._started = False

    # ---- registration (call before the loop; order is part of the file format)
    def list(self):
        x = []
        self._lists.append(x)
        return x

    def dict(self):
        x = {}
        self._dicts.append(x)
        return x

    def state(self, **initial):
        self._state.update(initial)
        return self._state

    # ---- helpers
    def _path(self, mid):
        return self.dir / f"mouse_{mid:02d}.pkl"

    def _warn_other_sets(self):
        if not self.base.exists():
            return
        for d in sorted(self.base.iterdir()):
            if d.is_dir() and d.name != self.fp and "__done_" not in d.name and any(d.glob("mouse_*.pkl")):
                self.run.warn(f"checkpoint: an UNFINISHED checkpoint set from other settings or other code exists ({d}); NOT resumed "
                              f"(this run's fingerprint is {self.fp}). Delete it by hand when no longer wanted.")

    def _restore(self):
        saved = []
        for mid in self.ids:
            if self._path(mid).exists():
                saved.append(mid)
            else:
                break
        orphans = [mid for mid in self.ids if mid not in saved and self._path(mid).exists()]
        for mid in orphans:
            self._path(mid).rename(self._path(mid).with_suffix(".pkl.unused"))
            self.run.warn(f"checkpoint: mouse {mid} was saved after a gap; renamed to .unused and recomputed")
        for mid in saved:
            d = pickle.loads(self._path(mid).read_bytes())
            if d["fingerprint"] != self.fp or d["mouse"] != mid:
                raise RuntimeError(f"checkpoint file {self._path(mid)} does not match this run's fingerprint; refusing to resume")
            for lst, new in zip(self._lists, d["lists"]):
                lst.extend(new)
            for dct, new in zip(self._dicts, d["dicts"]):
                dct.update(new)
            self._state.clear()
            self._state.update(d["state"])
            self.run.warnings.extend(d["warnings"])
            self.run.extra.update(d["extra"])
            self.restored.append(mid)
        if saved:
            print(f"[checkpoint] restored mice {saved} from {self.dir}", flush=True)
        return saved

    def _snapshot(self):
        return {"lists": [len(x) for x in self._lists], "dicts": [set(x) for x in self._dicts], "warn": len(self.run.warnings)}

    def _save(self, mid, snap):
        d = {"fingerprint": self.fp, "mouse": mid, "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
             "lists": [x[n:] for x, n in zip(self._lists, snap["lists"])],
             "dicts": [{k: v for k, v in x.items() if k not in keys} for x, keys in zip(self._dicts, snap["dicts"])],
             "state": copy.deepcopy(self._state), "warnings": list(self.run.warnings[snap["warn"]:]), "extra": copy.deepcopy(self.run.extra)}
        tmp = self._path(mid).with_suffix(".pkl.tmp")
        with open(tmp, "wb") as fh:
            fh.write(pickle.dumps(d, protocol=pickle.HIGHEST_PROTOCOL))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self._path(mid))
        self.computed.append(mid)
        print(f"[checkpoint] saved mouse {mid} ({len(self.restored) + len(self.computed)}/{len(self.ids)})", flush=True)
        kill = os.environ.get("C2P_CKPT_KILL_AFTER")
        if kill and len(self.restored) + len(self.computed) >= int(kill):
            print(f"[checkpoint] TEST HOOK C2P_CKPT_KILL_AFTER={kill}: hard exit now", flush=True)
            sys.stdout.flush()
            os._exit(99)

    # ---- the loop
    def mice(self, all_mice, fmt):
        """Generator replacing `IO.all_mice(fmt, mice)`: yields each mouse still to compute and saves it when the loop body ends."""
        if self._started:
            raise RuntimeError("Checkpoint.mice() can be used once")
        self._started = True
        self.fp, self.file_hashes = fingerprint(self.config, self.script, self.ids, self.run.extra.get("drop_units_list"))
        self.dir = self.base / self.fp
        P.assert_not_in_raw(self.dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = self.dir / "meta.json"
        if not meta.exists():
            meta.write_text(json.dumps({"fingerprint": self.fp, "first_run": self.run.dir.name, "first_started": time.strftime("%Y-%m-%d %H:%M:%S"),
                                        "ids": self.ids, "file_hashes": self.file_hashes, "versions": _versions()}, indent=1))
        with open(self.dir / "starts.log", "a", encoding="utf-8") as fh:          # append-only: every start of this set (the first run's meta.json is never overwritten)
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {self.run.dir.name} git {self.run.git_hash[:8]}\n")
        self._warn_other_sets()
        done = self._restore()
        for mid in [i for i in self.ids if i not in done]:
            snap = self._snapshot()
            m = next(iter(all_mice(fmt, [mid])))
            yield m
            self._save(mid, snap)

    def finish(self):
        """Close the set (rename so a later re-run starts fresh) and record it in the receipt. Call just before run.finish(...)."""
        final = self.base / f"{self.fp}__done_{self.run.dir.name}"
        self.run.extra["checkpoint"] = {"fingerprint": self.fp, "restored_mice": self.restored, "computed_mice": self.computed, "set": str(final)}
        os.replace(self.dir, final)
