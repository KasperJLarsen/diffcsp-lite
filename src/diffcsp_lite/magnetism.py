"""Magnetic scorers for generated crystals (Block C2).

C2.1, aligned-moment magnetic density (upper bound):
  m_align = sum_i |m_i| / V  (muB/A^3) from CHGNet on the CHGNet-relaxed structure.
CHGNet predicts only the magnitude of each site moment, so m_align equals the net magnetic
density only when all moments are parallel (ferromagnets, and trivially non-magnetic crystals);
for antiferro- and ferrimagnets it is too large. It is an upper bound, never "magnetization".
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
from pymatgen.core import Structure

ACTIVE_MOMENT = 0.2  # muB; a site with |m_i| >= this counts as magnetically active
RELAX_FMAX = 0.1  # eV/A
RELAX_STEPS = 500


def aligned_moment_density(magmoms: np.ndarray, volume: float) -> float:
    """sum_i |m_i| / V in muB/A^3 for site moments (N,) and cell volume V in A^3."""
    return float(np.abs(magmoms).sum() / volume)


def moment_summary(magmoms: np.ndarray, volume: float) -> dict[str, float | int]:
    """m_align, number of active sites (|m_i| >= ACTIVE_MOMENT) and max |m_i| for (N,) moments."""
    m = np.abs(np.asarray(magmoms, dtype=float))
    return {
        "m_align": aligned_moment_density(m, volume),
        "n_active": int((m >= ACTIVE_MOMENT).sum()),
        "max_moment": float(m.max()) if len(m) else 0.0,
    }


def structure_arrays(structure: Structure) -> dict[str, np.ndarray]:
    """atom_types (N,), frac_coords (N, 3) and lattice (3, 3, rows = vectors) of a structure."""
    return {
        "atom_types": np.array(structure.atomic_numbers, dtype=np.int64),
        "frac_coords": structure.frac_coords.astype(np.float32),
        "lattice": structure.lattice.matrix.astype(np.float32),
    }


def relax_and_score(
    structure: Structure,
    model: Any,
    relaxer: Any,
    fmax: float = RELAX_FMAX,
    steps: int = RELAX_STEPS,
) -> dict[str, Any]:
    """Relax one crystal with CHGNet and score it (C2.1).

    Args:
        structure: the crystal before relaxation.
        model: a loaded chgnet.model.CHGNet.
        relaxer: a chgnet.model.StructOptimizer using that model.

    Returns: initial and relaxed m_align / n_active / max_moment, the relaxed structure as
    arrays, site moments (N,), the 64-dimensional CHGNet crystal feature vector of the relaxed
    structure, energies per atom, volumes, the trajectory length, the final max force, and converged
    (the optimizer stopped before the step limit).
    """
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        before = model.predict_structure(structure, task="em")
        result = relaxer.relax(structure, fmax=fmax, steps=steps, verbose=False)
        relaxed = result["final_structure"]
        after = model.predict_structure(relaxed, task="efsm", return_crystal_feas=True)
    # Trajectory entries: the start, every step and a final call, so steps + 2 at the limit
    # (checked with chgnet 0.4.2); fewer than steps + 1 means the optimizer converged.
    n_steps = len(result["trajectory"].energies)
    initial = moment_summary(before["m"], structure.volume)
    out: dict[str, Any] = {f"initial_{k}": v for k, v in initial.items()}
    out.update(moment_summary(after["m"], relaxed.volume))
    out.update(
        {
            "relaxed": structure_arrays(relaxed),
            "magmoms": np.asarray(after["m"], dtype=np.float32),
            "crystal_fea": np.asarray(after["crystal_fea"], dtype=np.float32),
            "energy_per_atom_initial": float(before["e"]),
            "energy_per_atom": float(after["e"]),
            "volume_initial": float(structure.volume),
            "volume": float(relaxed.volume),
            "volume_change_pct": 100.0 * (relaxed.volume / structure.volume - 1.0),
            "trajectory_length": n_steps,
            "max_force": float(np.linalg.norm(after["f"], axis=1).max()),
            "converged": n_steps <= steps,
            "seconds": time.perf_counter() - start,
        }
    )
    return out
