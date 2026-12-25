"""Fetch the current Materials Project structure for every MP-20 material_id.

MP-20 is used only as a list of material_ids (and their train/val/test split); the structures
themselves come from MP, which we trust over the MP-20 CIFs when they differ.

For each ID, queries the MP materials endpoint for: the structure, the task it came from
(origins), the calculation method of that task (run_types: r2SCAN, GGA, GGA+U, ...), the
space group, nsites and volume.

- Raw responses are cached per chunk in data/raw/mp20_structures/chunk_NNNN.json.gz;
  chunks already on disk are not queried again, so an interrupted run resumes.
- The summary table (no structures) is written to data/raw/mp20_structures.csv.
- Prints the number of structures per calculation method, and the volume-per-atom
  differences against our MP-20 structures split by method.

The API key is read from the MP_API_KEY environment variable only.

Usage:
    uv run --extra cpu python scripts/fetch_mp20_structures.py
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path

import pandas as pd

CHUNK = 500  # material_ids per request
FIELDS = ["material_id", "structure", "origins", "run_types", "symmetry", "nsites", "volume"]


def structure_record(doc) -> dict:
    """Plain-JSON record of one MP materials document."""
    origin = next((o for o in doc.origins if o.name == "structure"), None)
    task_id = str(origin.task_id) if origin is not None else None
    run_types = {str(k): getattr(v, "value", str(v)) for k, v in (doc.run_types or {}).items()}
    return {
        "material_id": str(doc.material_id),
        "structure_task_id": task_id,
        "structure_run_type": run_types.get(task_id),
        "spacegroup_symbol": doc.symmetry.symbol,
        "spacegroup_number": doc.symmetry.number,
        "nsites": doc.nsites,
        "volume": doc.volume,
        "structure": doc.structure.as_dict(),
    }


def fetch_chunk(mpr, ids: list[str]) -> list[dict]:
    """Query one chunk; a chunk of only removed legacy IDs (e.g. mvc-*) returns []."""
    from mp_api.client.core.exceptions import MPRestError

    try:
        docs = mpr.materials.search(material_ids=ids, fields=FIELDS)
    except MPRestError as error:
        if "No valid IDs" not in str(error):
            raise
        return []
    return [structure_record(d) for d in docs]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args()

    labels = pd.read_csv(args.root / "raw" / "mp20_magnetism.csv")
    ids = sorted(labels["material_id"])
    chunk_dir = args.root / "raw" / "mp20_structures"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    starts = range(0, len(ids), CHUNK)
    todo = [s for s in starts if not (chunk_dir / f"chunk_{s // CHUNK:04d}.json.gz").exists()]
    print(f"{len(ids)} material_ids in {len(starts)} chunks; {len(todo)} chunks to query")
    if todo:
        from mp_api.client import MPRester

        with MPRester(api_key=os.environ["MP_API_KEY"], mute_progress_bars=True) as mpr:
            db_version = mpr.db_version
            for n, start in enumerate(todo, 1):
                records = fetch_chunk(mpr, ids[start : start + CHUNK])
                payload = {"db_version": db_version, "records": records}
                path = chunk_dir / f"chunk_{start // CHUNK:04d}.json.gz"
                with gzip.open(path, "wt", encoding="utf-8") as f:
                    json.dump(payload, f)
                print(f"  chunk {n}/{len(todo)}: {len(records)} structures", flush=True)

    rows, versions = [], set()
    for path in sorted(chunk_dir.glob("chunk_*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            payload = json.load(f)
        versions.add(payload["db_version"])
        rows += [{k: v for k, v in r.items() if k != "structure"} for r in payload["records"]]
    table = pd.DataFrame(rows)
    table.to_csv(args.root / "raw" / "mp20_structures.csv", index=False)
    print(f"MP database version(s): {sorted(versions)}; {len(table)} structures")

    print("\nStructures per calculation method")
    print(table["structure_run_type"].value_counts(dropna=False).to_string())

    both = table.merge(labels[["material_id", "our_volume", "our_nsites"]], on="material_id")
    ours = both["our_volume"] / both["our_nsites"]
    both["relative_volume_difference"] = (both["volume"] / both["nsites"] - ours) / ours
    print("\nVolume per atom, MP vs our MP-20 structure, by method")
    for run_type, part in both.groupby("structure_run_type"):
        rel = part["relative_volume_difference"]
        print(
            f"  {run_type:8s} n={len(part):6d}  median {rel.median():+.2%}  "
            f"|diff| > 5%: {(rel.abs() > 0.05).sum():5d}"
        )
    print(f"\nMP structures with more than 20 atoms: {(table['nsites'] > 20).sum()}")


if __name__ == "__main__":
    main()
