"""Get the MedIMeta fundus dataset into a local folder.

1. If `--zip-cache` (e.g. on Google Drive) has no fundus.zip, download it from
   Zenodo once and verify its md5.
2. Copy the zip to fast local disk (`--work-dir`, e.g. /content) and unzip it
   there. Training never reads images directly from Drive (too slow).

  python scripts/prepare_data.py --zip-cache /content/drive/MyDrive/retinacare/data \
                                 --work-dir /content/data
Result: <work-dir>/fundus/{images,splits,task_labels,info.yaml,...}
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/api/records/7884735/files/fundus.zip/content"
MD5 = "e3ef6be180ec9583889d7ad8823e6eee"  # from the Zenodo record API, record 7884735


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip-cache", required=True)
    ap.add_argument("--work-dir", required=True)
    args = ap.parse_args()

    cache = Path(args.zip_cache)
    cache.mkdir(parents=True, exist_ok=True)
    cached_zip = cache / "fundus.zip"
    if not cached_zip.exists():
        tmp = cache / "fundus.zip.part"
        print(f"Downloading {URL} -> {tmp}")
        urllib.request.urlretrieve(URL, tmp)
        got = md5sum(tmp)
        if got != MD5:
            raise SystemExit(f"md5 mismatch: {got} != {MD5}. Delete {tmp} and retry.")
        tmp.rename(cached_zip)
    else:
        print(f"Found cached zip {cached_zip}")

    work = Path(args.work_dir)
    target = work / "fundus"
    if (target / "info.yaml").exists() and len(list((target / "images").glob("*.tiff"))) == 3200:
        print(f"Already extracted at {target}")
        return
    work.mkdir(parents=True, exist_ok=True)
    local_zip = work / "fundus.zip"
    print(f"Copying zip to {local_zip}")
    shutil.copyfile(cached_zip, local_zip)
    if md5sum(local_zip) != MD5:
        raise SystemExit("md5 mismatch after copy")
    print("Extracting (images.hdf5 is skipped: we read the tiff files)")
    with zipfile.ZipFile(local_zip) as zf:
        members = [m for m in zf.namelist() if not m.endswith("images.hdf5")]
        zf.extractall(work, members=members)
    local_zip.unlink()
    n = len(list((target / "images").glob("*.tiff")))
    print(f"Done: {n} images in {target}")


if __name__ == "__main__":
    main()
