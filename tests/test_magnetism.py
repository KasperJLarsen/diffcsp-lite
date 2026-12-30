"""Tests for magnetism.py (C2.1 helpers; the CHGNet relaxation itself runs in scripts)."""

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from diffcsp_lite.magnetism import aligned_moment_density, moment_summary, structure_arrays


def test_aligned_moment_density_ignores_sign():
    # An antiferromagnet's moments cancel, but the aligned-moment density adds magnitudes.
    assert aligned_moment_density(np.array([2.0, -2.0]), 20.0) == pytest.approx(0.2)


def test_moment_summary_counts_active_sites():
    summary = moment_summary(np.array([0.0, 0.19, 0.2, 3.0]), 100.0)
    assert summary["n_active"] == 2
    assert summary["max_moment"] == pytest.approx(3.0)
    assert summary["m_align"] == pytest.approx(3.39 / 100.0)
    assert moment_summary(np.array([]), 10.0)["max_moment"] == 0.0


def test_structure_arrays_round_trip():
    s = Structure(Lattice.cubic(4.0), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    a = structure_arrays(s)
    assert a["atom_types"].tolist() == [11, 17]
    assert a["frac_coords"].shape == (2, 3) and a["lattice"].shape == (3, 3)
    back = Structure(Lattice(a["lattice"]), a["atom_types"].tolist(), a["frac_coords"])
    assert back.volume == pytest.approx(64.0)
