"""Preprocess every split of perov_5 and mp_20 into data/<dataset>/<split>.pt.

Usage:
    uv run python scripts/preprocess_data.py [--datasets perov_5 mp_20] [--workers N] [--rebuild]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from diffcsp_lite.data import (
    DEFAULT_CONFIG_DIR,
    available_datasets,
    load_dataset_config,
    preprocess_split,
)

SPLITS = ("train", "val", "test")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    parser.add_argument("--datasets", nargs="+", default=None, help="default: every config")
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    total_start = time.perf_counter()
    for name in args.datasets or available_datasets(args.config_dir):
        cfg = load_dataset_config(name, args.config_dir)
        for split in SPLITS:
            start = time.perf_counter()
            records = preprocess_split(
                args.root / name / f"{split}.csv",
                niggli=cfg.niggli,
                primitive=cfg.primitive,
                formula_column=cfg.formula_column,
                workers=args.workers,
                rebuild=args.rebuild,
            )
            elapsed = time.perf_counter() - start
            print(f"{name:8s} {split:5s} {len(records):6d} crystals  {elapsed:7.1f} s")
    print(f"total {time.perf_counter() - total_start:.1f} s")


if __name__ == "__main__":
    main()
