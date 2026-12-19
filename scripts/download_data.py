"""Download the DiffCSP dataset CSVs into data/<dataset>/.

Downloads every dataset that has a config in configs/data/ (perov_5 and mp_20).
Source: github.com/jiaor17/DiffCSP (MIT), folder data/. Files that already exist are skipped.

Usage:
    uv run python scripts/download_data.py [--datasets perov_5 mp_20] [--root data]
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

from diffcsp_lite.data import DEFAULT_CONFIG_DIR, available_datasets

BASE_URL = "https://raw.githubusercontent.com/jiaor17/DiffCSP/main/data"
SPLITS = ("train", "val", "test")


def download(url: str, dest: Path) -> None:
    """Download ``url`` to ``dest`` via a temporary ``.part`` file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "diffcsp-lite-downloader"})
    with urllib.request.urlopen(request) as response, open(part, "wb") as f:
        shutil.copyfileobj(response, f)
    part.replace(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    parser.add_argument("--datasets", nargs="+", default=None, help="default: every config")
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args()

    for dataset in args.datasets or available_datasets(args.config_dir):
        for split in SPLITS:
            dest = args.root / dataset / f"{split}.csv"
            if dest.exists():
                status = "exists, skipped"
            else:
                download(f"{BASE_URL}/{dataset}/{split}.csv", dest)
                status = "downloaded"
            rows = len(pd.read_csv(dest))
            print(f"{dataset:8s} {split:5s} {rows:6d} rows  ({status})")


if __name__ == "__main__":
    main()
