"""CIF -> tensors, caching, Dataset and collate.

Preprocessing reproduces DiffCSP (github.com/jiaor17/DiffCSP, ``diffcsp/common/data_utils.py``,
``build_crystal``): parse the CIF, optionally take the primitive cell, optionally Niggli-reduce,
then rebuild the lattice with ``Lattice.from_parameters(a, b, c, alpha, beta, gamma)``
(pymatgen's default convention: c along z, a in the xz-plane). Both perov_5 and mp_20 use
``niggli=True, primitive=False``. The original's CrystalNN bond graph is not computed: the
denoiser uses a fully connected graph (see ``batching.py``).

Differences from the original that do not change the crystals: fractional coordinates are
wrapped into [0, 1) and stored as float32, and every CSV column is kept.
"""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from pymatgen.core import Lattice, Structure
from torch import Tensor
from torch.utils.data import Dataset
from tqdm import tqdm

from diffcsp_lite.batching import batch_index

CACHE_VERSION = 1
TENSOR_KEYS = ("frac_coords", "atom_types", "lattice", "lengths", "angles", "num_atoms")


@dataclass(frozen=True)
class DatasetConfig:
    """Preprocessing flags of one dataset, as in the original ``conf/data/<name>.yaml``."""

    niggli: bool
    primitive: bool
    formula_column: str
    prop: str  # the property the original trains on


DATASETS: dict[str, DatasetConfig] = {
    "perov_5": DatasetConfig(
        niggli=True, primitive=False, formula_column="formula", prop="heat_ref"
    ),
    "mp_20": DatasetConfig(
        niggli=True,
        primitive=False,
        formula_column="pretty_formula",
        prop="formation_energy_per_atom",
    ),
}


def build_structure(cif: str, niggli: bool = True, primitive: bool = False) -> Structure:
    """Parse a CIF string into a canonical pymatgen Structure, exactly as the original.

    Args:
        cif: CIF text (the ``cif`` column of the dataset CSVs, not ``cif.conv``).
        niggli: Niggli-reduce the cell.
        primitive: reduce to the primitive cell first.

    Returns:
        Structure whose lattice is rebuilt from its lengths and angles.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        crystal = Structure.from_str(cif, fmt="cif")
    if primitive:
        crystal = crystal.get_primitive_structure()
    if niggli:
        crystal = crystal.get_reduced_structure()
    return Structure(
        lattice=Lattice.from_parameters(*crystal.lattice.parameters),
        species=crystal.species,
        coords=crystal.frac_coords,
        coords_are_cartesian=False,
    )


def structure_to_tensors(s: Structure) -> dict[str, Any]:
    """Convert a Structure to tensors.

    Returns:
        dict with ``frac_coords`` (N, 3) float32 in [0, 1), ``atom_types`` (N,) long,
        ``lattice`` (3, 3) float32 with lattice vectors as rows, ``lengths`` (3,) float32 in
        Angstrom, ``angles`` (3,) float32 in degrees, and ``num_atoms`` (int).
    """
    frac = torch.from_numpy(np.mod(s.frac_coords, 1.0)).float()
    # Casting to float32 can round a value just below 1 (e.g. 0.99999999) up to exactly 1.0.
    # Wrapping again maps it to 0.0, the same position, so coordinates stay in [0, 1) as per the CDVAE convention.
    frac = frac % 1.0
    params = s.lattice.parameters
    return {
        "frac_coords": frac,
        "atom_types": torch.tensor(s.atomic_numbers, dtype=torch.long),
        "lattice": torch.tensor(np.array(s.lattice.matrix), dtype=torch.float32),
        "lengths": torch.tensor(params[:3], dtype=torch.float32),
        "angles": torch.tensor(params[3:], dtype=torch.float32),
        "num_atoms": len(s),
    }


def tensors_to_structure(
    frac_coords: Tensor, atom_types: Tensor, lengths: Tensor, angles: Tensor
) -> Structure:
    """Build a Structure from tensors, with the lattice rebuilt from lengths and angles.

    Args:
        frac_coords: (N, 3) fractional coordinates.
        atom_types: (N,) atomic numbers.
        lengths: (3,) lattice lengths in Angstrom.
        angles: (3,) lattice angles in degrees.
    """
    lattice = Lattice.from_parameters(*lengths.double().tolist(), *angles.double().tolist())
    return Structure(
        lattice=lattice,
        species=atom_types.tolist(),
        coords=frac_coords.double().numpy(),
        coords_are_cartesian=False,
    )


def _plain(value: Any) -> Any:
    """Convert numpy scalars to Python types so the cache loads with ``weights_only=True``."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _process_row(args: tuple[dict[str, Any], bool, bool, str]) -> dict[str, Any] | str:
    """Worker: one CSV row -> record, or an error message. Top level so Windows can pickle it."""
    row, niggli, primitive, formula_column = args
    try:
        record = structure_to_tensors(build_structure(row["cif"], niggli, primitive))
    except Exception as exc:  # report, never drop silently
        return f"{row.get('material_id')}: {type(exc).__name__}: {exc}"
    record.update(row)
    record["formula"] = row.get(formula_column, row.get("formula"))
    return record


def default_cache_path(csv_path: str | Path) -> Path:
    """``data/<dataset>/<split>.csv`` -> ``data/<dataset>/<split>.pt``."""
    return Path(csv_path).with_suffix(".pt")


def save_cache(records: list[dict[str, Any]], path: str | Path, **meta: Any) -> None:
    """Save preprocessed records together with the flags that produced them."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": CACHE_VERSION, **meta, "records": records}, path)


def load_cache(path: str | Path) -> dict[str, Any]:
    """Load a cache written by :func:`save_cache`."""
    return torch.load(path, weights_only=True)


def preprocess_split(
    csv_path: str | Path,
    niggli: bool = True,
    primitive: bool = False,
    formula_column: str = "formula",
    workers: int | None = None,
    cache_path: str | Path | None = None,
    rebuild: bool = False,
    progress: bool = True,
) -> list[dict[str, Any]]:
    """Preprocess one CSV split into records, cached as a ``.pt`` file.

    Each record holds the keys of :func:`structure_to_tensors`, a ``formula`` key, and every
    CSV column (``material_id``, ``cif``, properties, ...) except the unnamed index columns.
    Records keep the CSV row order.

    Call this under ``if __name__ == "__main__":`` when ``workers > 1`` (Windows spawns
    worker processes by re-importing the main module).

    Args:
        csv_path: path to a dataset CSV with a ``cif`` column.
        niggli, primitive: preprocessing flags (see :data:`DATASETS`).
        formula_column: CSV column copied into ``formula``.
        workers: worker processes; ``None`` uses all CPUs, ``1`` runs in-process.
        cache_path: where to cache; defaults to the CSV path with suffix ``.pt``.
        rebuild: ignore an existing cache.
        progress: show a progress bar.

    Raises:
        RuntimeError: if any CIF fails to parse (all failures are listed).
        ValueError: if a cache exists but was built with different flags.
    """
    cache_path = Path(cache_path) if cache_path is not None else default_cache_path(csv_path)
    if cache_path.exists() and not rebuild:
        cache = load_cache(cache_path)
        if (cache.get("niggli"), cache.get("primitive")) != (niggli, primitive):
            raise ValueError(f"{cache_path} was built with other flags; pass rebuild=True")
        return cache["records"]

    df = pd.read_csv(csv_path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed:")]
    rows = [{k: _plain(v) for k, v in row.items()} for row in df.to_dict(orient="records")]
    jobs = [(row, niggli, primitive, formula_column) for row in rows]

    workers = workers or os.cpu_count() or 1
    bar = dict(total=len(jobs), disable=not progress, desc=Path(csv_path).stem)
    if workers == 1:
        results = [_process_row(job) for job in tqdm(jobs, **bar)]
    else:
        chunksize = max(1, math.ceil(len(jobs) / (workers * 16)))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(tqdm(pool.map(_process_row, jobs, chunksize=chunksize), **bar))

    failures = [r for r in results if isinstance(r, str)]
    if failures:
        raise RuntimeError(f"{len(failures)} CIFs failed to parse:\n" + "\n".join(failures))

    save_cache(results, cache_path, csv=str(csv_path), niggli=niggli, primitive=primitive)
    return results


class CrystalDataset(Dataset):
    """A list of preprocessed records (see :func:`preprocess_split`)."""

    def __init__(self, records: Sequence[dict[str, Any]]) -> None:
        self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]


def collate_crystals(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Concatenate crystals into one ragged batch (format of CLAUDE.md).

    Returns:
        dict with ``F`` (N_total, 3) float32, ``Z`` (N_total,) long, ``batch`` (N_total,) long,
        ``num_atoms`` (B,) long, ``L`` (B, 3, 3) float32, ``lengths`` and ``angles`` (B, 3)
        float32, ``props`` mapping each numeric column shared by all records to a (B,) float64
        tensor, and ``material_id`` / ``formula`` lists of length B.
    """
    num_atoms = torch.tensor([r["num_atoms"] for r in records], dtype=torch.long)
    numeric = [
        k
        for k, v in records[0].items()
        if k not in TENSOR_KEYS
        and k != "material_id"  # an integer id in perov_5, not a property
        and isinstance(v, int | float)
        and not isinstance(v, bool)
        and all(isinstance(r.get(k), int | float) for r in records)
    ]
    return {
        "F": torch.cat([r["frac_coords"] for r in records]),
        "Z": torch.cat([r["atom_types"] for r in records]),
        "batch": batch_index(num_atoms),
        "num_atoms": num_atoms,
        "L": torch.stack([r["lattice"] for r in records]),
        "lengths": torch.stack([r["lengths"] for r in records]),
        "angles": torch.stack([r["angles"] for r in records]),
        "props": {
            k: torch.tensor([float(r[k]) for r in records], dtype=torch.float64) for k in numeric
        },
        "material_id": [r.get("material_id") for r in records],
        "formula": [r.get("formula") for r in records],
    }
