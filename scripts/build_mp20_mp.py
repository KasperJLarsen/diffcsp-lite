"""Build mp_20_mp: MP-20's material_ids and splits, with current Materials Project data.

MP-20 (data/mp_20/{split}.csv) acts only as a filter on MP: it decides which material_ids are
used and in which split, and the row order. Every value comes from MP's current database
(data/raw/, written by scripts/fetch_magnetism.py and scripts/fetch_mp20_structures.py).

Columns: the columns of data/mp_20/train.csv, in the same order and computed the same way,
followed by four new ones:
    (index), Unnamed: 0         row position; MP-20's original index (kept for provenance)
    material_id                 MP ID
    formation_energy_per_atom   MP, eV/atom
    band_gap                    MP, eV
    pretty_formula              reduced formula of MP's structure
    e_above_hull                MP energy_above_hull, eV/atom
    elements                    sorted element symbols
    cif                         MP's structure (pymatgen CifWriter, P1)
    spacegroup.number           SpacegroupAnalyzer(symprec=0.1) of that structure
    spacegroup.number.conv      the same, of the conventional standard cell
    cif.conv                    conventional standard cell (CifWriter, P1)
    total_magnetization         MP, muB per cell
    total_magnetization_normalized_vol   MP magnetic density, muB/A^3
    spacegroup.symbol           Hermann-Mauguin symbol (symprec=0.1)
    structure_run_type          method of MP's structure: r2SCAN, GGA, GGA+U, SCAN
(symprec=0.1 reproduces MP-20's spacegroup.number and cif.conv on a 200-row sample.)

Dropped, in this order:
1. IDs MP no longer serves (removed, deprecated or not found).
2. MP structures with more than 20 atoms.
3. Duplicates: within each reduced formula, crystals matched by
   StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3) across all three splits form a group;
   each group keeps one crystal, from test if any member is in test, else val, else train
   (lowest e_above_hull within that split). No crystal in train therefore matches one in
   val or test, and no split contains the same crystal twice.
Dropped IDs are listed in data/raw/mp20_mp_dropped.csv.

Usage:
    uv run --extra cpu python scripts/build_mp20_mp.py [--workers N]
"""

from __future__ import annotations

import argparse
import gzip
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from tqdm import tqdm

SPLITS = ("train", "val", "test")
SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2}  # which split keeps a duplicated crystal
MAX_ATOMS = 20
SYMPREC = 0.1
MATCHER = {"stol": 0.5, "angle_tol": 10, "ltol": 0.3}
OLD_COLUMNS = [
    "Unnamed: 0",
    "material_id",
    "formation_energy_per_atom",
    "band_gap",
    "pretty_formula",
    "e_above_hull",
    "elements",
    "cif",
    "spacegroup.number",
    "spacegroup.number.conv",
    "cif.conv",
]
NEW_COLUMNS = [
    "total_magnetization",
    "total_magnetization_normalized_vol",
    "spacegroup.symbol",
    "structure_run_type",
]


def describe(record: dict) -> dict:
    """Structure-derived columns of one MP structure (runs in a worker process)."""
    warnings.filterwarnings("ignore")
    s = Structure.from_dict(record["structure"])
    sga = SpacegroupAnalyzer(s, symprec=SYMPREC)
    conv = sga.get_conventional_standard_structure()
    return {
        "material_id": record["material_id"],
        "nsites": len(s),
        "pretty_formula": s.composition.reduced_formula,
        "elements": str(sorted(el.symbol for el in s.composition.elements)),
        "cif": str(CifWriter(s)),
        "spacegroup.number": sga.get_space_group_number(),
        "spacegroup.number.conv": SpacegroupAnalyzer(
            conv, symprec=SYMPREC
        ).get_space_group_number(),
        "cif.conv": str(CifWriter(conv)),
        "spacegroup.symbol": sga.get_space_group_symbol(),
        "structure_run_type": record["structure_run_type"],
    }


def match_groups(args: tuple[list[str], list[str]]) -> list[list[str]]:
    """Groups of matching structures (connected components) among one formula's crystals."""
    warnings.filterwarnings("ignore")
    ids, cifs = args
    structures = [Structure.from_str(c, fmt="cif") for c in cifs]
    matcher = StructureMatcher(**MATCHER)
    parent = list(range(len(ids)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if root(i) != root(j) and matcher.fit(structures[i], structures[j]):
                parent[root(j)] = root(i)
    groups: dict[int, list[str]] = {}
    for i, mid in enumerate(ids):
        groups.setdefault(root(i), []).append(mid)
    return [g for g in groups.values() if len(g) > 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    # MP-20 as the filter: IDs, split, row order and the original index.
    old = pd.concat(
        [
            pd.read_csv(args.root / "mp_20" / f"{s}.csv", usecols=["Unnamed: 0", "material_id"])
            .rename(columns={"Unnamed: 0": "old_index"})
            .assign(split=s)
            for s in SPLITS
        ],
        ignore_index=True,
    )
    # MP-20's header is ",Unnamed: 0,...": pandas names the blank row-position column
    # "Unnamed: 0.1", so "Unnamed: 0" is MP-20's original index.
    assert not old["material_id"].duplicated().any(), "MP-20 has an ID in two places"

    summary = pd.read_csv(args.root / "raw" / "mp20_magnetism.csv")
    records = []
    for path in sorted((args.root / "raw" / "mp20_structures").glob("chunk_*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            records += json.load(f)["records"]
    print(f"MP-20 IDs: {len(old)}; MP structures: {len(records)}")

    with ProcessPoolExecutor(args.workers) as pool:
        described = list(
            tqdm(pool.map(describe, records, chunksize=64), total=len(records), desc="cells")
        )
    table = (
        old.merge(pd.DataFrame(described), on="material_id", how="left")
        .merge(
            summary[
                [
                    "material_id",
                    "formation_energy_per_atom",
                    "band_gap",
                    "energy_above_hull",
                    "total_magnetization",
                    "total_magnetization_normalized_vol",
                ]
            ],
            on="material_id",
            how="left",
        )
        .rename(columns={"energy_above_hull": "e_above_hull", "old_index": "Unnamed: 0"})
    )

    dropped = []
    no_mp = table["cif"].isna()
    dropped += [
        (m, s, "not served by MP", "") for m, s in table.loc[no_mp, ["material_id", "split"]].values
    ]
    too_big = ~no_mp & (table["nsites"] > MAX_ATOMS)
    dropped += [
        (m, s, f"more than {MAX_ATOMS} atoms", "")
        for m, s in table.loc[too_big, ["material_id", "split"]].values
    ]
    table = table[~no_mp & ~too_big].reset_index(drop=True)
    # Every kept crystal has a magnetic label; MP gives no energy for 4 of them (left empty).
    assert table["total_magnetization_normalized_vol"].notna().all()

    by_formula = [
        (g["material_id"].tolist(), g["cif"].tolist())
        for _, g in table.groupby("pretty_formula")
        if len(g) > 1
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        groups = [
            grp
            for result in tqdm(
                pool.map(match_groups, by_formula, chunksize=8),
                total=len(by_formula),
                desc="duplicates",
            )
            for grp in result
        ]
    info = table.set_index("material_id")
    hull = info["e_above_hull"].fillna(float("inf"))  # no MP energy: least preferred
    remove = set()
    for grp in groups:
        keep = min(grp, key=lambda m: (SPLIT_PRIORITY[info.at[m, "split"]], hull[m], m))
        for m in grp:
            if m != keep:
                remove.add(m)
                dropped.append(
                    (m, info.at[m, "split"], f"duplicate of {info.at[keep, 'split']}", keep)
                )
    table = table[~table["material_id"].isin(remove)]

    out_dir = args.root / "mp_20_mp"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        part = table[table["split"] == split][OLD_COLUMNS + NEW_COLUMNS].reset_index(drop=True)
        part.to_csv(out_dir / f"{split}.csv")
    dropped = pd.DataFrame(dropped, columns=["material_id", "split", "reason", "kept_material_id"])
    dropped.to_csv(args.root / "raw" / "mp20_mp_dropped.csv", index=False)

    print(f"\nDuplicate groups found: {len(groups)}")
    print("Dropped, by split and reason:")
    print(dropped.groupby(["split", "reason"]).size().to_string())
    print("\nRows written:")
    for split in SPLITS:
        print(f"  {out_dir / (split + '.csv')}: {(table['split'] == split).sum()}")


if __name__ == "__main__":
    main()
