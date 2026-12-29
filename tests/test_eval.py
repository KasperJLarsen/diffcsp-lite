"""Tests for the evaluation metrics (docs/evaluation_metrics.txt, items 1-9)."""

import numpy as np
import pytest
import torch
from pymatgen.core import Lattice, Structure
from scipy.spatial.transform import Rotation

from diffcsp_lite import comp_scaler
from diffcsp_lite import eval as ev


def rocksalt(a: float = 5.64) -> Structure:
    """Conventional NaCl cell: 8 atoms, Na-Cl distance a/2."""
    return Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(a), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )


def cesium_chloride_type() -> Structure:
    """NaCl in the CsCl structure: same composition as rocksalt, different structure."""
    return Structure(Lattice.cubic(3.3), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def rotated_translated_permuted(s: Structure, seed: int = 0) -> Structure:
    """The same crystal described differently: L -> L R^T, F -> F + t mod 1, atoms reordered."""
    rng = np.random.default_rng(seed)
    rotation = Rotation.random(random_state=seed).as_matrix()
    order = rng.permutation(len(s))
    frac = (s.frac_coords[order] + rng.random(3)) % 1.0
    lattice = s.lattice.matrix @ rotation.T
    return Structure(Lattice(lattice), [s.species[i] for i in order], frac)


@pytest.fixture(scope="module", autouse=True)
def warm_up_matminer():
    """Import matminer once (several seconds) so the per-test times measure the metrics."""
    ev.structure_fingerprint(cesium_chloride_type())
    ev.composition_fingerprint([11, 17])


# ----- building structures --------------------------------------------------------------


def test_build_structure_uses_lattice_rows():
    lattice = np.array([[4.0, 0, 0], [1.0, 5.0, 0], [0, 0, 6.0]])
    s = ev.build_structure(np.array([[0.1, 0.2, 0.3]]), np.array([26]), lattice)
    assert np.allclose(s.lattice.matrix, lattice)
    assert np.allclose(s.cart_coords, np.array([[0.1, 0.2, 0.3]]) @ lattice)


def test_build_structure_rejects_nan_and_tiny_cells():
    frac, types = np.zeros((1, 3)), np.array([26])
    assert ev.build_structure(frac, types, np.full((3, 3), np.nan)) is None
    assert ev.build_structure(frac, types, 0.1 * np.eye(3)) is None  # volume 0.001 A^3
    assert ev.build_structure(frac, types, np.zeros((3, 3))) is None


def test_structures_from_batch_splits_crystals():
    nacl, fe = rocksalt(), Structure(Lattice.cubic(2.87), ["Fe"], [[0, 0, 0]])
    out = ev.structures_from_batch(
        torch.tensor(np.vstack([nacl.frac_coords, fe.frac_coords]), dtype=torch.float32),
        torch.tensor(nacl.atomic_numbers + fe.atomic_numbers),
        torch.tensor(np.stack([nacl.lattice.matrix, fe.lattice.matrix]), dtype=torch.float32),
        torch.tensor([len(nacl), len(fe)]),
    )
    assert [s.composition.reduced_formula for s in out] == ["NaCl", "Fe"]
    assert np.allclose(out[0].lattice.matrix, nacl.lattice.matrix, atol=1e-5)


# ----- items 1-3: validity --------------------------------------------------------------


@pytest.mark.parametrize(
    ("atom_types", "expected"),
    [
        ([11, 17], True),  # NaCl: Na+ Cl-
        ([11, 11, 17, 17], True),  # the same formula, doubled
        ([11, 17, 17], False),  # NaCl2: no neutral choice of one state per element
        ([26, 26, 8, 8, 8], True),  # Fe2O3: Fe3+ O2-
        ([26], True),  # single element
        ([26, 26, 26, 13], True),  # Fe3Al: all metals, an alloy
        ([18, 9, 9], False),  # ArF2: smact knows no oxidation state of Ar
    ],
)
def test_composition_validity(atom_types, expected):
    assert ev.composition_validity(atom_types) is expected


def test_structure_validity():
    assert ev.structure_validity(rocksalt())  # Na-Cl 2.82 A
    assert not ev.structure_validity(None)
    close = Structure(Lattice.cubic(5.0), ["Na", "Cl"], [[0, 0, 0], [0.06, 0, 0]])  # 0.3 A
    assert not ev.structure_validity(close)
    # Periodic distance: 0.02 and 0.98 are 0.2 A apart through the cell boundary.
    wrapped = Structure(Lattice.cubic(5.0), ["Na", "Cl"], [[0.02, 0, 0], [0.98, 0, 0]])
    assert not ev.structure_validity(wrapped)
    assert ev.structure_validity(Structure(Lattice.cubic(2.87), ["Fe"], [[0, 0, 0]]))


def test_assess_crystal():
    good = ev.assess_crystal([11, 17] * 4, rocksalt())
    assert good.valid and good.structure_fp.shape == (61,) and good.composition_fp.shape == (132,)
    missing = ev.assess_crystal([11, 17], None)
    assert missing.composition_valid and not missing.valid and missing.structure_fp is None
    nacl2 = ev.assess_crystal(
        [11, 17, 17],
        ev.build_structure(
            np.array([[0, 0, 0], [0.33, 0.33, 0.33], [0.66, 0.66, 0.66]]),
            np.array([11, 17, 17]),
            6.0 * np.eye(3),
        ),
    )
    assert nacl2.structure_valid and not nacl2.composition_valid and not nacl2.valid


# ----- items 4-6: match rate and RMSE ---------------------------------------------------


def test_same_crystal_described_differently_matches_with_zero_rmse():
    target = rocksalt()
    result = ev.match_rate_and_rmse([[rotated_translated_permuted(target)]], [target])
    assert result["match_rate"] == 1.0
    assert result["rmse"] < 1e-6


def test_different_structure_does_not_match():
    result = ev.match_rate_and_rmse([[cesium_chloride_type()]], [rocksalt()])
    assert result["match_rate"] == 0.0
    assert np.isnan(result["rmse"])


def test_invalid_prediction_counts_as_miss():
    target = rocksalt()
    result = ev.match_rate_and_rmse([[target.copy()], [None]], [target, target])
    assert result["match_rate"] == 0.5
    forced = ev.match_rate_and_rmse([[target.copy()]], [target], valid=[[False]])
    assert forced["match_rate"] == 0.0


def test_k_samples_take_best_matching_prediction():
    target = rocksalt()
    perturbed = target.copy()
    perturbed.perturb(0.1, min_distance=0.1, seed=0)  # every atom moved by 0.1 A
    one = ev.match_rate_and_rmse([[perturbed]], [target])
    assert one["match_rate"] == 1.0 and one["rmse"] > 1e-3
    # k = 3: a non-match, the perturbed copy and an exact copy -> the exact copy's RMSE.
    three = ev.match_rate_and_rmse([[cesium_chloride_type(), perturbed, target.copy()]], [target])
    assert three["match_rate"] == 1.0 and three["rmse"] < 1e-6
    # Two targets, one matched by its second sample only: match rate counts targets.
    mixed = ev.match_rate_and_rmse(
        [[cesium_chloride_type(), perturbed], [cesium_chloride_type(), None]], [target, target]
    )
    assert mixed["match_rate"] == 0.5 and mixed["rmse"] == pytest.approx(one["rmse"])


# ----- items 7-8: validity rates and Wasserstein distances ------------------------------


def test_validity_rates():
    fp = np.zeros(61)
    assessments = [
        ev.CrystalAssessment(True, True, fp, np.zeros(132)),
        ev.CrystalAssessment(True, False, fp, np.zeros(132)),
        ev.CrystalAssessment(False, True, fp, np.zeros(132)),
        ev.CrystalAssessment(True, True, None, None),  # fingerprint failed -> not valid
    ]
    assert ev.validity_rates(assessments) == {
        "comp_valid": 0.75,
        "struct_valid": 0.75,
        "valid": 0.25,
    }


def crystal_with_elements(n: int) -> Structure:
    """A small cubic crystal with n distinct elements."""
    species = ["Na", "Cl", "K", "Br"][:n]
    coords = [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0], [0, 0.5, 0]][:n]
    return Structure(Lattice.cubic(5.0), species, coords)


def test_wasserstein_number_of_elements_worked_example():
    # Fractions with 1/2/3/4 elements: generated .05/.30/.50/.15, test .05/.40/.45/.10.
    # Cumulative differences 0 + 0.10 + 0.05 + 0 = 0.15 (docs/evaluation_metrics.txt, item 8).
    shapes = {n: crystal_with_elements(n) for n in range(1, 5)}
    generated = [shapes[n] for n, c in {1: 1, 2: 6, 3: 10, 4: 3}.items() for _ in range(c)]
    reference = [shapes[n] for n, c in {1: 2, 2: 16, 3: 18, 4: 4}.items() for _ in range(c)]
    result = ev.wasserstein_metrics(generated, reference, np.random.default_rng(0), n_samples=20)
    assert result["wdist_num_elems"] == pytest.approx(0.15)
    same = ev.wasserstein_metrics(reference, reference, np.random.default_rng(0), n_samples=40)
    assert same == {"wdist_density": 0.0, "wdist_num_elems": 0.0}


def test_wasserstein_density_shift_and_sample_size():
    small, large = rocksalt(5.64), rocksalt(5.0)  # same atoms, smaller cell -> denser
    shift = large.density - small.density
    result = ev.wasserstein_metrics([large] * 5, [small] * 7, np.random.default_rng(0), n_samples=5)
    assert result["wdist_density"] == pytest.approx(shift)
    with pytest.raises(ValueError, match="only 5 valid"):
        ev.wasserstein_metrics([large] * 5, [small], np.random.default_rng(0), n_samples=6)


# ----- item 9: fingerprints and coverage -------------------------------------------------


def test_structure_fingerprint_of_rocksalt_is_octahedral():
    fp = ev.structure_fingerprint(rocksalt())
    labels = ev._crystal_nn_fingerprint().feature_labels()
    values = dict(zip(labels, fp, strict=True))
    assert fp.shape == (61,)
    assert values["wt CN_6"] == pytest.approx(1.0)
    assert values["octahedral CN_6"] == pytest.approx(1.0)
    # Fingerprints depend on the crystal, not on its description.
    assert np.allclose(ev.structure_fingerprint(rotated_translated_permuted(rocksalt())), fp)


def test_composition_fingerprint_depends_on_composition_only():
    fp = ev.composition_fingerprint([11, 17])
    assert fp.shape == (132,) and not np.isnan(fp).any()
    assert np.allclose(ev.composition_fingerprint([17, 11, 17, 11]), fp)
    assert not np.allclose(ev.composition_fingerprint([11, 17, 17]), fp)


def test_comp_scaler_has_one_mean_and_std_per_feature():
    assert len(comp_scaler.MEANS) == len(comp_scaler.STDS) == 132
    assert min(comp_scaler.STDS) > 0
    scaled = ev.scale_composition_fingerprints(np.array([comp_scaler.MEANS, [np.nan] * 132]))
    assert np.allclose(scaled, 0.0)  # the means map to 0, and NaN is replaced by 0


def comp_fp(offset: float) -> np.ndarray:
    """A composition fingerprint whose scaled version is `offset` in every component."""
    return np.asarray(comp_scaler.MEANS) + offset * np.asarray(comp_scaler.STDS)


def test_coverage_by_hand():
    # Two test crystals; three generated, one without fingerprints.
    ref_struct = [np.zeros(61), np.full(61, 1.0)]
    ref_comp = [comp_fp(0.0), comp_fp(0.0)]
    gen_struct = [np.zeros(61), np.full(61, 0.01), None]
    gen_comp = [comp_fp(0.0), comp_fp(2.0), None]
    out = ev.coverage(gen_struct, gen_comp, ref_struct, ref_comp, struc_cutoff=0.4, comp_cutoff=10)
    # Structure distances: gen0-ref0 0, gen1-ref0 0.01*sqrt(61), ref1 is sqrt(61) from gen0.
    # Composition distances: gen0 0, gen1 2*sqrt(132) = 22.98 > 10.
    assert out["cov_recall"] == 0.5  # ref0 covered by gen0; ref1 too far in structure
    assert out["cov_precision"] == pytest.approx(1 / 3)  # gen0 only; denominator counts None
    assert out["amsd_recall"] == pytest.approx((0 + (1 - 0.01) * np.sqrt(61)) / 2)
    assert out["amsd_precision"] == pytest.approx((0 + 0.01 * np.sqrt(61)) / 2)
    assert out["amcd_recall"] == pytest.approx(0.0)
    assert out["amcd_precision"] == pytest.approx(2 * np.sqrt(132) / 2)


def test_coverage_takes_structure_and_composition_minima_separately():
    # gen0 is close in structure only, gen1 in composition only: DiffCSP still counts the
    # test crystal as covered (and both generated crystals as precise).
    ref_struct, ref_comp = [np.zeros(61)], [comp_fp(0.0)]
    gen_struct = [np.zeros(61), np.full(61, 1.0)]
    gen_comp = [comp_fp(5.0), comp_fp(0.0)]
    out = ev.coverage(gen_struct, gen_comp, ref_struct, ref_comp, struc_cutoff=0.4, comp_cutoff=10)
    assert out["cov_recall"] == 1.0
    assert out["cov_precision"] == 0.0  # each generated crystal fails one of the two cutoffs


def test_evaluate_generation_end_to_end():
    target = rocksalt()
    generated = [rotated_translated_permuted(target, seed) for seed in range(3)] + [None]
    types = [s.atomic_numbers for s in generated[:3]] + [[11, 17]]
    out = ev.evaluate_generation(
        types, generated, [target], "mp_20", np.random.default_rng(0), n_samples=3
    )
    assert out["valid"] == 0.75 and out["comp_valid"] == 1.0 and out["struct_valid"] == 0.75
    assert out["wdist_density"] == pytest.approx(0.0, abs=1e-9)
    assert out["cov_recall"] == 1.0 and out["cov_precision"] == 0.75


def test_generation_diagnostics():
    nacl = rocksalt()  # 8 atoms, 22.4 A^3 per atom, 2 elements
    sparse = Structure(Lattice.tetragonal(3.0, 40.0), ["Te"], [[0, 0, 0]])  # 360 A^3, 1 element
    out = ev.generation_diagnostics([nacl, sparse, None, nacl], [nacl])
    assert out["not_constructed"] == 0.25
    gen = out["generated"]
    assert gen["n"] == 3
    assert gen["num_elements"] == {1: pytest.approx(1 / 3), 2: pytest.approx(2 / 3)}
    assert gen["sparse"] == pytest.approx(1 / 3) and gen["long_edge"] == pytest.approx(1 / 3)
    assert gen["median_volume_per_atom"] == pytest.approx(nacl.volume / 8)
    ref = out["reference"]
    assert ref["sparse"] == 0 and ref["long_edge"] == 0 and ref["num_elements"] == {2: 1.0}
