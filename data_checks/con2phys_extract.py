"""Unpack the downloaded zips into D:/data/con2phys/extracted/<fmt>/mouse_<NN>/.

Raw zips are only read. For each mouse:
  1. skip (with a warning) any zip whose size does not match the download receipt,
  2. zip integrity test (zipfile.testzip),
  3. SHA-256 of the zip (written to the receipt so the raw data can be verified later),
  4. extract into extracted/<fmt>/mouse_<NN>/ (skipped if that folder already has files).
Writes extract_receipt_<fmt>.json next to the raw folder. Nothing is deleted or overwritten.

Usage:  python con2phys_extract.py py        (or mat)
"""
import hashlib
import json
import sys
import time
import zipfile

import con2phys_paths as P


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main(fmt):
    receipt_in = P.DATA_ROOT / "raw" / f"download_receipt_{fmt}-files.json"
    if not receipt_in.exists():
        sys.exit(f"WARNING: {receipt_in} not found: download not finished, nothing extracted")
    dl = json.loads(receipt_in.read_text())
    out = {"fmt": fmt, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "mice": {}, "warnings": []}
    for mouse in range(1, P.N_MICE + 1):
        name = f"{mouse}.zip"
        info = dl["files"].get(name)
        entry = {"zip": str(P.raw_zip(mouse, fmt))}
        out["mice"][mouse] = entry

        def warn(msg):
            print("WARNING:", msg, flush=True)
            out["warnings"].append(f"mouse {mouse}: {msg}")
            entry["status"] = "skipped: " + msg

        if info is None or not info["ok"]:
            warn("download receipt missing or size mismatch")
            continue
        zpath = P.raw_zip(mouse, fmt)
        with zipfile.ZipFile(zpath) as z:
            bad = z.testzip()
            if bad:
                warn(f"zip integrity test failed at {bad}")
                continue
            entry["sha256"] = sha256(zpath)
            dest = P.extracted_dir(mouse, fmt)
            if dest.exists() and any(dest.iterdir()):
                entry["status"] = "already extracted, left untouched"
            else:
                dest.mkdir(parents=True, exist_ok=True)
                z.extractall(dest)
                entry["status"] = "extracted"
            entry["files"] = sorted(n for n in z.namelist() if not n.endswith("/"))
        print(f"mouse {mouse}: {entry['status']}", flush=True)
    out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (P.DATA_ROOT / f"extract_receipt_{fmt}.json").write_text(json.dumps(out, indent=2))
    print(f"done: {len(out['warnings'])} warnings", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "py")
