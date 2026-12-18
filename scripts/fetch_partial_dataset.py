"""Fetch only selected files from the Zenodo fundus.zip using HTTP range requests.

Why: on a slow connection the full 609 MB zip takes hours. A zip file keeps a
table of contents at its end, so Python's zipfile can read single members if
the underlying "file" fetches byte ranges on demand. This gets the label
files (a few hundred KB) and a handful of images for CPU smoke tests and the
app's demo samples. Training uses the full zip (Colab downloads it fast).

Usage:
  python scripts/fetch_partial_dataset.py --out data/partial/fundus --images-per-split 16
"""
from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/api/records/7884735/files/fundus.zip/content"


class HTTPRangeFile(io.RawIOBase):
    """Minimal seekable read-only file over HTTP Range requests."""

    def __init__(self, url: str) -> None:
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.url = r.geturl()  # follow redirect once
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 4:
                    raise
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/partial/fundus")
    ap.add_argument("--images-per-split", type=int, default=16)
    ap.add_argument("--list-only", action="store_true")
    args = ap.parse_args()

    f = io.BufferedReader(HTTPRangeFile(URL), buffer_size=1 << 20)
    zf = zipfile.ZipFile(f)
    names = zf.namelist()
    print(f"zip members: {len(names)}")
    non_images = [n for n in names if "/images/" not in n and not n.endswith("/")]
    for n in non_images:
        print(f"  {n}  {zf.getinfo(n).file_size / 1e6:.2f} MB")
    if args.list_only:
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root_prefix = names[0].split("/")[0] + "/" if "/" in names[0] else ""

    def extract(member: str) -> None:
        rel = member[len(root_prefix):] if member.startswith(root_prefix) else member
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.write_bytes(zf.read(member))

    for n in non_images:
        if n.endswith(".hdf5"):
            continue  # large copy of all images; not needed
        extract(n)
        print("extracted", n)

    # first K images listed in each split file
    for split in ("train", "val", "test"):
        split_file = out / "splits" / f"{split}.txt"
        if not split_file.exists():
            continue
        entries = [l.strip() for l in split_file.read_text().splitlines() if l.strip()]
        for e in entries[: args.images_per_split]:
            member = next((n for n in names if n.endswith("/" + e) or n.endswith(e)), None)
            if member:
                extract(member)
        print(f"extracted {min(len(entries), args.images_per_split)} {split} images")


if __name__ == "__main__":
    main()
