"""Single source of truth for where the data and the outputs live.

Every script gets its paths from here. Layout:
  raw zips (read-only)   D:/data/con2phys/raw/<py-files|mat-files>/<N>.zip
  extracted mice         D:/data/con2phys/extracted/<py|mat>/mouse_<NN>/
  outputs                D:/analysis/con2phys/<working|curated|final>/<stage>/<run_id>/
Outputs are append-only: make_run_dir() always creates a new timestamped folder
and refuses to reuse one, so nothing is ever overwritten.
"""
import time
from pathlib import Path

DATA_ROOT = Path("D:/data/con2phys")
RAW_ROOT = DATA_ROOT / "raw"
EXTRACTED_ROOT = DATA_ROOT / "extracted"
ANALYSIS_ROOT = Path("D:/analysis/con2phys")
STAGES = ("working", "curated", "final")

N_MICE = 18  # number of mice in the dataset


def raw_zip(mouse, fmt="py"):
    """Path of a mouse's downloaded zip. fmt: 'py' (.npy) or 'mat'."""
    return RAW_ROOT / f"{fmt}-files" / f"{int(mouse)}.zip"


def extracted_dir(mouse, fmt="py"):
    """Folder a mouse's zip is extracted into (never inside raw/)."""
    return EXTRACTED_ROOT / fmt / f"mouse_{int(mouse):02d}"


def mouse_data_dir(mouse, fmt="py"):
    """Folder holding a mouse's data files. Layouts differ by format:
    py zips unpack into a nested folder named after the mouse (extracted/py/mouse_01/1/...),
    mat zips unpack flat (extracted/mat/mouse_01/*.mat)."""
    if fmt == "mat":
        return extracted_dir(mouse, fmt)
    return extracted_dir(mouse, fmt) / str(int(mouse))


def make_run_dir(stage, name, root=None):
    """Create and return a fresh timestamped output folder for one script run."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")
    base = (Path(root) if root else ANALYSIS_ROOT) / stage / name
    run_id = time.strftime("%Y%m%d_%H%M%S")
    run_dir = base / run_id
    run_dir.mkdir(parents=True, exist_ok=False)  # exist_ok=False: never overwrite a run
    return run_dir


def assert_not_in_raw(path):
    """Guard for any writer: raw data are read-only."""
    p = Path(path).resolve()
    if RAW_ROOT.resolve() in p.parents or p == RAW_ROOT.resolve():
        raise PermissionError(f"refusing to write inside read-only raw data: {p}")
    return p
