#!/usr/bin/env python3
"""Download ONLY the two AMI sdm parquet files named in the brief.

Source: huggingface.co/datasets/diarizers-community/ami, branch
``refs/convert/parquet``. The full dataset is ~21 GB; these two files
are ~715 MB together. Files land in ``data/ami/sdm/<split>/0000.parquet``
(gitignored — datasets are never committed).

Usage:
    python scripts/download_data.py                  # validation only
    python scripts/download_data.py --split both     # validation + test
    python scripts/download_data.py --out /some/dir  # custom location

The test file is for the final result only: download it, but do not
inspect or tune on it.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

BASE_URL = (
    "https://huggingface.co/datasets/diarizers-community/ami/resolve/"
    "refs%2Fconvert%2Fparquet/sdm/{split}/0000.parquet"
)
CHUNK = 1024 * 1024


def download(split: str, out_root: Path) -> Path:
    dest = out_root / "ami" / "sdm" / split / "0000.parquet"
    if dest.exists() and dest.stat().st_size > 0:
        print(f"{split}: already present ({dest.stat().st_size / 1e6:.0f} MB) at {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".parquet.part")
    url = BASE_URL.format(split=split)
    print(f"{split}: downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "au3-download/0.1"})
    downloaded = 0
    with urllib.request.urlopen(request) as response, open(part, "wb") as fh:
        total = int(response.headers.get("Content-Length") or 0)
        while True:
            chunk = response.read(CHUNK)
            if not chunk:
                break
            fh.write(chunk)
            downloaded += len(chunk)
            if total:
                print(f"\r  {downloaded / 1e6:.0f} / {total / 1e6:.0f} MB", end="")
    print()
    if total and downloaded != total:
        raise SystemExit(f"{split}: incomplete download ({downloaded} of {total} bytes)")
    part.rename(dest)
    print(f"{split}: saved {dest} ({downloaded / 1e6:.0f} MB)")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", choices=["validation", "test", "both"], default="validation"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
        help="data root (default: <repo>/data, gitignored)",
    )
    args = parser.parse_args()
    splits = ["validation", "test"] if args.split == "both" else [args.split]
    for split in splits:
        download(split, args.out)


if __name__ == "__main__":
    sys.exit(main())
