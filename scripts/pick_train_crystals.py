"""Pick random mp_20_mp training crystals in generate.py's samples.pt format (C3 base rates).

Usage: uv run --extra cpu python scripts/pick_train_crystals.py [--n 1000] [--seed 0]
           [--csv data/mp_20_mp/train.csv] [--out outputs/c3/train_base]

The crystals then go through the same pipeline as generated ones (relax_chgnet.py and the C2
scorers), so the base rates compare like with like. Each crystal also keeps its material_id,
magnetic density label, source and structure_run_type.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pymatgen.core import Structure

from diffcsp_lite.magnetism import structure_arrays

KEEP = ["material_id", "total_magnetization_normalized_vol", "source", "structure_run_type"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv", type=Path, default=Path("data/mp_20_mp/train.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/c3/train_base"))
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    df = pd.read_csv(args.csv)
    rows = df.iloc[np.random.default_rng(args.seed).choice(len(df), args.n, replace=False)]
    crystals = []
    for _, row in rows.iterrows():
        arrays = structure_arrays(Structure.from_str(row["cif"], fmt="cif", primitive=False))
        crystal = {k: torch.from_numpy(v) for k, v in arrays.items()}
        crystal["num_atoms"] = len(arrays["atom_types"])
        crystal.update({k: row[k] for k in KEEP})
        crystals.append(crystal)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"crystals": crystals, "seed": args.seed, "csv": str(args.csv)}, args.out / "samples.pt"
    )
    print(f"wrote {args.out / 'samples.pt'}: {len(crystals)} crystals")


if __name__ == "__main__":
    main()
