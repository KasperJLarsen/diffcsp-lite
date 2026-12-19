"""Histograms and a summary table for the preprocessed datasets.

Saves docs/figures/<dataset>_<split>_stats.png (atoms per cell, lattice lengths, lattice angles,
element frequencies) and prints counts and min / median / max atoms per cell.
Run scripts/preprocess_data.py first (otherwise the splits are preprocessed here).

Usage:
    uv run python scripts/data_stats.py [--datasets perov_5 mp_20]
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from pymatgen.core import Element  # noqa: E402

from diffcsp_lite.data import (  # noqa: E402
    DEFAULT_CONFIG_DIR,
    available_datasets,
    load_dataset_config,
    preprocess_split,
)

SPLITS = ("train", "val", "test")


def plot_split(records: list[dict], title: str, path: Path) -> None:
    """Save a 2x2 figure of per-split distributions."""
    num_atoms = [r["num_atoms"] for r in records]
    lengths = torch.stack([r["lengths"] for r in records]).numpy()
    angles = torch.stack([r["angles"] for r in records]).numpy()
    elements = Counter(z for r in records for z in r["atom_types"].tolist())

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0, 0]
    ax.hist(num_atoms, bins=range(1, max(num_atoms) + 2), align="left", rwidth=0.85)
    ax.set(xlabel="atoms per cell", ylabel="crystals", title="Atoms per cell")

    ax = axes[0, 1]
    for i, label in enumerate("abc"):
        ax.hist(lengths[:, i], bins=60, histtype="step", label=label)
    ax.set(xlabel="length (Å)", ylabel="crystals", title="Lattice lengths")
    ax.legend()

    ax = axes[1, 0]
    for i, label in enumerate(("α", "β", "γ")):
        ax.hist(angles[:, i], bins=60, histtype="step", label=label)
    ax.set(xlabel="angle (degrees)", ylabel="crystals", title="Lattice angles")
    ax.legend()

    ax = axes[1, 1]
    top = elements.most_common(40)
    ax.bar([Element.from_Z(z).symbol for z, _ in top], [c for _, c in top])
    ax.set(ylabel="atoms", title=f"Element frequency (top {len(top)} of {len(elements)})")
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)

    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    parser.add_argument("--datasets", nargs="+", default=None, help="default: every config")
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()

    rows = []
    for name in args.datasets or available_datasets(args.config_dir):
        cfg = load_dataset_config(name, args.config_dir)
        for split in SPLITS:
            records = preprocess_split(
                args.root / name / f"{split}.csv",
                niggli=cfg.niggli,
                primitive=cfg.primitive,
                formula_column=cfg.formula_column,
            )
            plot_split(records, f"{name} {split}", args.out / f"{name}_{split}_stats.png")
            n = torch.tensor([r["num_atoms"] for r in records], dtype=torch.float32)
            n_elements = len({z for r in records for z in r["atom_types"].tolist()})
            rows.append(
                (
                    name,
                    split,
                    len(records),
                    int(n.min()),
                    float(n.median()),
                    int(n.max()),
                    n_elements,
                )
            )

    header = f"{'dataset':8s} {'split':5s} {'crystals':>8s} {'min':>4s} {'median':>6s} "
    header += f"{'max':>4s} {'elements':>8s}"
    print(header)
    for name, split, count, lo, med, hi, n_el in rows:
        print(f"{name:8s} {split:5s} {count:8d} {lo:4d} {med:6.0f} {hi:4d} {n_el:8d}")


if __name__ == "__main__":
    main()
