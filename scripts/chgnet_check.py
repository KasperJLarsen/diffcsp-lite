"""Block A4: how CHGNet's magnetic moments compare with the Materials Project labels.

CHGNet predicts only the magnitude of each atom's magnetic moment (chgnet/model/model.py:
`magmom = torch.abs(self.site_wise(atom_feas))`), never its sign. Adding them up gives
sum_i |m_i|, which equals the total magnetization |sum_i m_i| only when all moments point the
same way (ferromagnets, and trivially non-magnetic crystals). For antiferromagnets and
ferrimagnets, whose moments partly cancel, sum_i |m_i| overestimates it.

This script takes a few crystals of each MP magnetic ordering (NM non-magnetic, FM
ferromagnetic, FiM ferrimagnetic, AFM antiferromagnetic) from one mp_20_mp split, relaxes each
with CHGNet, and prints, per crystal:
  - MP's magnetic density (total_magnetization_normalized_vol, muB/A^3),
  - CHGNet's sum_i |m_i| / V on the MP structure and after the CHGNet relaxation,
  - the volume change in the relaxation (MP's DFT structure -> CHGNet's minimum).
Expected: agreement for NM and FM, too-large CHGNet values for FiM and AFM.

Run:  uv run --extra cpu python scripts/chgnet_check.py [--split val] [--per-ordering 3]
Needs data/mp_20_mp/<split>.csv and the ordering labels in data/raw/mp20_magnetism.csv and
data/raw/augmentation_summary.json.gz (scripts/fetch_magnetism.py, fetch_augmentation.py).
Writes the table to data/raw/chgnet_check.csv as well.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Structure

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ORDERINGS = ["NM", "FM", "FiM", "AFM"]


def load_orderings() -> dict[str, str]:
    """material_id -> MP magnetic ordering, for MP-20 crystals and the augmentation set."""
    mp20 = pd.read_csv(DATA / "raw" / "mp20_magnetism.csv", usecols=["material_id", "ordering"])
    orderings = dict(zip(mp20["material_id"], mp20["ordering"], strict=True))
    with gzip.open(DATA / "raw" / "augmentation_summary.json.gz", "rt", encoding="utf-8") as f:
        for record in json.load(f)["records"]:
            orderings[record["material_id"]] = record["ordering"]
    return orderings


def choose_crystals(
    split: pd.DataFrame, per_ordering: int, max_atoms: int, seed: int
) -> list[tuple[pd.Series, Structure]]:
    """Up to per_ordering random crystals with <= max_atoms atoms for each ordering."""
    rng = np.random.default_rng(seed)
    chosen = []
    for ordering in ORDERINGS:
        candidates = split[split["ordering"] == ordering]
        found = 0
        for i in rng.permutation(len(candidates)):
            row = candidates.iloc[i]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # pymatgen's CIF rounding notices
                structure = Structure.from_str(row["cif"], fmt="cif")
            if len(structure) <= max_atoms:
                chosen.append((row, structure))
                found += 1
                if found == per_ordering:
                    break
        print(f"{ordering}: {found} with <= {max_atoms} atoms ({len(candidates)} in split)")
    return chosen


def magnetic_density(magmoms: np.ndarray, volume: float) -> float:
    """sum_i |m_i| / V in muB/A^3 (CHGNet's magmoms are already non-negative)."""
    return float(np.abs(magmoms).sum() / volume)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--per-ordering", type=int, default=3)
    parser.add_argument("--max-atoms", type=int, default=8, help="keeps CPU relaxations short")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fmax", type=float, default=0.1, help="force threshold, eV/A")
    parser.add_argument("--steps", type=int, default=500, help="maximum relaxation steps")
    args = parser.parse_args()

    from chgnet.model import CHGNet, StructOptimizer  # slow import; after argument parsing

    split = pd.read_csv(DATA / "mp_20_mp" / f"{args.split}.csv")
    split["ordering"] = split["material_id"].map(load_orderings())
    chosen = choose_crystals(split, args.per_ordering, args.max_atoms, args.seed)

    model = CHGNet.load(verbose=False)
    relaxer = StructOptimizer(model=model)
    rows = []
    for row, structure in chosen:
        start = time.perf_counter()
        before = model.predict_structure(structure, task="em")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = relaxer.relax(structure, fmax=args.fmax, steps=args.steps, verbose=False)
        relaxed = result["final_structure"]
        after = model.predict_structure(relaxed, task="em")
        rows.append(
            {
                "material_id": row["material_id"],
                "formula": row["pretty_formula"],
                "ordering": row["ordering"],
                "run_type": row["structure_run_type"],
                "atoms": len(structure),
                "mp_density": row["total_magnetization_normalized_vol"],
                "chgnet_density_mp_structure": magnetic_density(before["m"], structure.volume),
                "chgnet_density_relaxed": magnetic_density(after["m"], relaxed.volume),
                "max_site_moment": float(np.max(after["m"])),
                "volume_change_pct": 100 * (relaxed.volume / structure.volume - 1),
                "relax_steps": len(result["trajectory"].energies),
                "seconds": time.perf_counter() - start,
            }
        )
        r = rows[-1]
        print(
            f"  {r['material_id']:>12} {r['formula']:<14} {r['ordering']:<4} "
            f"MP {r['mp_density']:.4f}  CHGNet {r['chgnet_density_relaxed']:.4f}  "
            f"dV {r['volume_change_pct']:+.1f}%  ({r['seconds']:.1f} s)"
        )

    table = pd.DataFrame(rows)
    out = DATA / "raw" / "chgnet_check.csv"
    table.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print()
        print(table.drop(columns=["seconds"]).round(4).to_string(index=False))
        print()
        print("Mean |CHGNet - MP| magnetic density (relaxed), muB/A^3, per ordering:")
        error = (table["chgnet_density_relaxed"] - table["mp_density"]).abs()
        print(error.groupby(table["ordering"]).mean().reindex(ORDERINGS).round(4).to_string())
    print(f"\nWrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
