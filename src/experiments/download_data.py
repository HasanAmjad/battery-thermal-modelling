"""Download the two real datasets used for the zero-shot tests and convert them to .npz.

Both are CC BY 4.0. They are not stored in this repository; run this once after cloning:

    python src/experiments/download_data.py             # both datasets (~400 MB download)
    python src/experiments/download_data.py onori       # or one of them: onori | upv

1. onori  Piombo, Fasolato, Heymer, Hidalgo, Faraji Niri, Raimondo, Marco, Onori (2024),
          "Full factorial design of experiments dataset for parallel-connected lithium-ion cells
          imbalanced performance investigation", Mendeley Data v2, doi:10.17632/zh58byr53c.2.
          Paper: Data in Brief 53 (2024) 110227. Licence CC BY 4.0.
          We fetch the 54 processed module tests (M1_*.mat, M2_*.mat, ~160 MB) and write
          data/raw/onori_parallel/<test>.npz (numeric columns of the MATLAB table + cell names).
2. upv    Elkourchi and Mico (2025), "Temperature evolution of Semi-solid state batteries under
          normal operation in a battery module", Zenodo, doi:10.5281/zenodo.17802637.
          Licence CC BY 4.0. We fetch SSSB_Dataset.zip (~93 MB) and write
          data/raw/upv_sssb/<test>.npz with src/experiments/convert_upv_sssb.py.

Changes made (as CC BY asks us to indicate): only format conversion and selection of columns and
tests; no values are altered. The original files are kept under data/raw/<name>/source/ unless
--no-keep-source is given. Every download is checked against the checksum the host publishes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
sys.path.insert(0, str(Path(__file__).resolve().parent))

MENDELEY_API = "https://data.mendeley.com/public-api/datasets/zh58byr53c"
ZENODO_API = "https://zenodo.org/api/records/17802637"
UA = {"User-Agent": "dl4stg-download/1.0"}


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def _hash(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dst: Path, algo: str, digest: str) -> None:
    """Download url to dst unless a file with the right checksum is already there."""
    if dst.exists() and _hash(dst, algo) == digest:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, 5):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            if _hash(tmp, algo) == digest:
                tmp.rename(dst)
                return
            print(f"  checksum mismatch for {dst.name} (attempt {attempt})", flush=True)
        except OSError as e:  # includes timeouts and dropped connections
            print(f"  {dst.name}: {e} (attempt {attempt})", flush=True)
        time.sleep(5 * attempt)
    tmp.unlink(missing_ok=True)
    raise RuntimeError(f"could not download {dst.name} from {url}")


def _unwrap(v):
    """MATLAB struct fields come back as 1x1 object arrays; return the object inside."""
    while isinstance(v, np.ndarray) and v.dtype == object and v.size == 1:
        v = v.reshape(-1)[0]
    return v


def onori(keep_source: bool = True) -> None:
    from matio import load_from_mat  # pip install mat-io

    out = RAW / "onori_parallel"
    src = out / "source"
    meta = _get_json(MENDELEY_API)
    if meta.get("version") != 2:
        print(f"  note: Mendeley now serves version {meta.get('version')}; results used version 2")
    files = [f for f in meta["files"] if re.match(r"M\d_.+\.mat$", f["filename"])]
    print(f"onori: {len(files)} processed module tests from Mendeley Data (CC BY 4.0)", flush=True)
    for i, f in enumerate(sorted(files, key=lambda f: f["filename"]), 1):
        cd = f["content_details"]
        mat = src / f["filename"]
        _download(cd["download_url"], mat, "sha256", cd["sha256_hash"])
        rec = load_from_mat(str(mat))["Data_processed"][0, 0]
        df, names = _unwrap(rec["Data"]), _unwrap(rec["Cells_name"])
        arrays = {c: df[c].to_numpy(dtype=float) for c in df.columns if df[c].dtype.kind in "fiu"}
        arrays["cell_names"] = np.array(names.iloc[0].tolist(), dtype=str)
        np.savez(out / (mat.stem + ".npz"), **arrays)
        print(f"  [{i}/{len(files)}] {mat.stem}", flush=True)
    if not keep_source:
        shutil.rmtree(src)


def upv(keep_source: bool = True) -> None:
    from convert_upv_sssb import convert  # needs openpyxl, mat-io

    out = RAW / "upv_sssb"
    src = out / "source"
    rec = _get_json(ZENODO_API)
    f = next(f for f in rec["files"] if f["key"] == "SSSB_Dataset.zip")
    algo, digest = f["checksum"].split(":")
    zpath = src / f["key"]
    print(f"upv: {f['key']} ({f['size'] / 1e6:.0f} MB) from Zenodo (CC BY 4.0)", flush=True)
    _download(f["links"]["self"], zpath, algo, digest)
    unzipped = src / "unzipped"
    if not unzipped.exists():
        with zipfile.ZipFile(zpath) as z:
            z.extractall(unzipped)
    # the test folders sit somewhere below the zip root
    base = next(p.parent for p in unzipped.rglob("Experimental Data_WithoutCooling Plate"))
    convert(str(base) + "/", str(out))
    if not keep_source:
        shutil.rmtree(src)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", help="onori and/or upv (default: both)")
    ap.add_argument("--no-keep-source", action="store_true",
                    help="delete the original files after conversion")
    ap.add_argument("--raw-dir", type=Path, default=RAW, help="where to write (default data/raw)")
    args = ap.parse_args()
    globals()["RAW"] = args.raw_dir
    bad = set(args.datasets) - {"onori", "upv"}
    if bad:
        ap.error(f"unknown dataset(s): {', '.join(sorted(bad))}")
    for name in args.datasets or ["onori", "upv"]:
        {"onori": onori, "upv": upv}[name](keep_source=not args.no_keep_source)
    print("done: data/raw/onori_parallel/, data/raw/upv_sssb/")


if __name__ == "__main__":
    main()
