"""Fetch magnetic-density labels from the Materials Project for every MP-20 crystal.

For each material_id in data/mp_20/{train,val,test}.csv, queries the MP summary endpoint for
total_magnetization_normalized_vol (magnetic density, muB/A^3), total_magnetization,
is_magnetic, ordering, volume, nsites and deprecated, plus the current values of MP-20's
property columns (formation_energy_per_atom, band_gap, energy_above_hull).

- The raw API response and the database version are cached in data/raw/mp20_magnetism.json;
  MP is queried only when that file does not exist (or with --refetch).
- The joined table is written to data/raw/mp20_magnetism.csv: one row per MP-20 crystal with
  its split, the MP fields (empty when MP returned nothing: a null label) and our own volume
  and atom count from the preprocessed cache.
- Prints label coverage per split, the IDs MP did not return, and how many MP volumes differ
  from ours by more than 5%. Volumes are compared per atom, because MP's cell and our cell
  may contain different numbers of atoms.

The API key is read from the MP_API_KEY environment variable only.

Usage:
    uv run --extra cpu python scripts/fetch_magnetism.py [--refetch]
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from diffcsp_lite.data import DEFAULT_CONFIG_DIR, load_dataset_config, preprocess_split

SPLITS = ("train", "val", "test")
FIELDS = [
    "material_id",
    "total_magnetization_normalized_vol",
    "total_magnetization",
    "is_magnetic",
    "ordering",
    "volume",
    "nsites",
    "deprecated",
    # Current MP values of MP-20's own property columns
    "formation_energy_per_atom",
    "band_gap",
    "energy_above_hull",
]
CHUNK = 1000  # material_ids per request
VOLUME_TOLERANCE = 0.05  # relative difference in volume per atom


def plain(value: object) -> object:
    """Convert MP's enum and ID types to plain JSON values."""
    if value is None or isinstance(value, bool | int | float):
        return value
    return getattr(value, "value", str(value))


def fetch(material_ids: list[str]) -> dict:
    """Query the MP summary endpoint; returns {"db_version", "fetched", "docs"}."""
    from mp_api.client import MPRester
    from mp_api.client.core.exceptions import MPRestError

    docs = []
    with MPRester(api_key=os.environ["MP_API_KEY"], mute_progress_bars=True) as mpr:
        db_version = mpr.db_version
        for start in range(0, len(material_ids), CHUNK):
            chunk = material_ids[start : start + CHUNK]
            try:
                results = mpr.materials.summary.search(material_ids=chunk, fields=FIELDS)
            except MPRestError as error:
                # Raised when every ID in the chunk is a removed legacy ID (e.g. mvc-*).
                if "No valid IDs" not in str(error):
                    raise
                results = []
            for doc in results:
                docs.append({f: plain(getattr(doc, f, None)) for f in FIELDS})
            print(f"  {min(start + CHUNK, len(material_ids))}/{len(material_ids)} queried")
    return {
        "db_version": db_version,
        "fetched": datetime.now(UTC).isoformat(timespec="seconds"),
        "docs": docs,
    }


def our_structures(root: Path, config_dir: Path) -> pd.DataFrame:
    """material_id, split, our volume (A^3) and atom count from the preprocessed MP-20 cache."""
    cfg = load_dataset_config("mp_20", config_dir)
    rows = []
    for split in SPLITS:
        records = preprocess_split(
            root / "mp_20" / f"{split}.csv",
            niggli=cfg.niggli,
            primitive=cfg.primitive,
            formula_column=cfg.formula_column,
        )
        for r in records:
            volume = float(r["lattice"].double().det().abs())
            rows.append((r["material_id"], split, volume, r["num_atoms"]))
    return pd.DataFrame(rows, columns=["material_id", "split", "our_volume", "our_nsites"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    parser.add_argument("--refetch", action="store_true", help="query MP even if cached")
    args = parser.parse_args()

    ours = our_structures(args.root, args.config_dir)
    raw_path = args.root / "raw" / "mp20_magnetism.json"
    if raw_path.exists() and not args.refetch:
        raw = json.loads(raw_path.read_text())
        print(f"Using cached {raw_path} (fetched {raw['fetched']})")
    else:
        ids = sorted(ours["material_id"].unique())
        print(f"Querying MP for {len(ids)} material_ids")
        raw = fetch(ids)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(json.dumps(raw))
        print(f"Saved {raw_path}")
    print(f"MP database version: {raw['db_version']}")

    mp = pd.DataFrame(raw["docs"], columns=FIELDS)
    table = ours.merge(mp, on="material_id", how="left")
    table.to_csv(args.root / "raw" / "mp20_magnetism.csv", index=False)

    print("\nLabel coverage (magnetic density present)")
    for split in SPLITS:
        part = table[table["split"] == split]
        n = part["total_magnetization_normalized_vol"].notna().sum()
        print(f"  {split:5s} {n:6d} / {len(part):6d}  ({n / len(part):.2%})")

    missing = table.loc[table["total_magnetization_normalized_vol"].isna(), "material_id"]
    print(f"\nIDs not returned by MP (null label): {len(missing)}")
    for mid in missing.tolist()[:50]:
        print(f"  {mid}")
    if len(missing) > 50:
        print(f"  ... and {len(missing) - 50} more (see mp20_magnetism.csv)")

    deprecated = table["deprecated"].eq(True).sum()
    print(f"Returned but tagged deprecated: {deprecated}")

    found = table.dropna(subset=["volume"])
    per_atom_ours = found["our_volume"] / found["our_nsites"]
    per_atom_mp = found["volume"] / found["nsites"]
    rel = (per_atom_mp - per_atom_ours).abs() / per_atom_ours
    different_nsites = (found["nsites"] != found["our_nsites"]).sum()
    n_differ = (rel > VOLUME_TOLERANCE).sum()
    print(f"\nVolume per atom differs by > {VOLUME_TOLERANCE:.0%}: {n_differ}")
    print(f"  (of {len(found)}; median relative difference {rel.median():.2e})")
    print(f"MP cell has a different number of atoms than ours: {different_nsites}")


if __name__ == "__main__":
    main()
