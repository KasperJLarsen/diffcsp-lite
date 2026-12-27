from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition, Element, Lattice

from diffcsp_lite.data import (
    CrystalDataset,
    build_structure,
    collate_crystals,
    load_cache,
    load_dataset_config,
    preprocess_split,
    save_cache,
    structure_to_tensors,
    tensors_to_structure,
)

FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE_FILES = {
    "mp_20": FIXTURES / "mp_20_val32.csv",
    "perov_5": FIXTURES / "perov_5_val16.csv",
    "mp_20_mp": FIXTURES / "mp_20_mp_val32.csv",  # 24 MP-20 rows + 8 augmentation rows
}
DATA = Path(__file__).parents[1] / "data"
SPLITS = ("train", "val", "test")
CONFIG_DIR = Path(__file__).parents[1] / "configs" / "data"
DATASETS = {name: load_dataset_config(name, CONFIG_DIR) for name in FIXTURE_FILES}


@pytest.mark.parametrize(
    "text",
    [
        "niggli: true\nprimitive: false\nprop: x\n",  # formula_column missing
        "niggli: true\nprimitive: false\nprop: x\nformula_column: f\nextra: 1\n",  # unknown key
        "niggli: 1\nprimitive: false\nprop: x\nformula_column: f\n",  # 1 is not a bool
        "niggli: 'true'\nprimitive: false\nprop: x\nformula_column: f\n",  # a string, not a bool
    ],
)
def test_bad_config_is_rejected(tmp_path, text):
    (tmp_path / "bad.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset_config("bad", tmp_path)


def test_missing_config_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset_config("nope", tmp_path)


@pytest.fixture(scope="module", params=list(FIXTURE_FILES))
def split(request, tmp_path_factory):
    """(dataset name, CIF strings, preprocessed records) for one fixture file."""
    name = request.param
    cfg = DATASETS[name]
    cache = tmp_path_factory.mktemp(name) / "fixture.pt"
    records = preprocess_split(
        FIXTURE_FILES[name],
        niggli=cfg.niggli,
        primitive=cfg.primitive,
        formula_column=cfg.formula_column,
        workers=1,
        cache_path=cache,
        progress=False,
    )
    cifs = pd.read_csv(FIXTURE_FILES[name])["cif"].tolist()
    return name, cifs, records, cache


def original_lattice_params_to_matrix(a, b, c, alpha, beta, gamma):
    """Copy of the original's ``lattice_params_to_matrix`` (DiffCSP data_utils.py)."""
    angles_r = np.radians([alpha, beta, gamma])
    cos_alpha, cos_beta, cos_gamma = np.cos(angles_r)
    sin_alpha, sin_beta, sin_gamma = np.sin(angles_r)
    val = np.clip((cos_alpha * cos_beta - cos_gamma) / (sin_alpha * sin_beta), -1, 1)
    gamma_star = np.arccos(val)
    vector_a = [a * sin_beta, 0.0, a * cos_beta]
    vector_b = [
        -b * sin_alpha * np.cos(gamma_star),
        b * sin_alpha * np.sin(gamma_star),
        b * cos_alpha,
    ]
    vector_c = [0.0, 0.0, float(c)]
    return np.array([vector_a, vector_b, vector_c])


def test_fixture_sizes(split):
    name, cifs, records, _ = split
    assert len(records) == len(cifs) == {"mp_20": 32, "perov_5": 16, "mp_20_mp": 32}[name]


def test_round_trip_every_fixture(split):
    _, cifs, records, _ = split
    # DiffCSP's match-rate tolerances. They are lax, and so the strict checks below also
    # require agreement up to float32 rounding.
    matcher = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
    for cif, r in zip(cifs, records, strict=True):
        original = build_structure(cif)
        rebuilt = tensors_to_structure(r["frac_coords"], r["atom_types"], r["lengths"], r["angles"])
        assert matcher.fit(rebuilt, original), r["material_id"]

        # Strict: same atoms in the same order, same positions and lattice.
        assert r["atom_types"].tolist() == list(original.atomic_numbers), r["material_id"]
        diff = torch.from_numpy(rebuilt.frac_coords - original.frac_coords)
        diff = (diff + 0.5) % 1.0 - 0.5  # 0.0 and 1.0 are the same position
        assert diff.abs().max() < 1e-6, r["material_id"]
        torch.testing.assert_close(
            torch.from_numpy(np.array(rebuilt.lattice.matrix)),
            torch.from_numpy(np.array(original.lattice.matrix)),
            rtol=1e-5,
            atol=1e-5,
        )


def test_lattice_rebuilt_from_lengths_and_angles(split):
    _, _, records, _ = split
    for r in records:
        params = [*r["lengths"].double().tolist(), *r["angles"].double().tolist()]
        matrix = np.array(Lattice.from_parameters(*params).matrix)
        rebuilt = torch.tensor(matrix, dtype=torch.float32)
        torch.testing.assert_close(rebuilt, r["lattice"], rtol=1e-5, atol=1e-5)


def test_lattice_convention_matches_original_formula(split):
    _, _, records, _ = split
    for r in records:
        params = [*r["lengths"].double().tolist(), *r["angles"].double().tolist()]
        expected = torch.from_numpy(original_lattice_params_to_matrix(*params)).float()
        torch.testing.assert_close(r["lattice"], expected, rtol=1e-5, atol=1e-5)


def test_dtypes_shapes_and_wrapping(split):
    _, _, records, _ = split
    for r in records:
        n = r["num_atoms"]
        assert isinstance(n, int) and n > 0
        assert r["frac_coords"].shape == (n, 3) and r["frac_coords"].dtype == torch.float32
        assert r["atom_types"].shape == (n,) and r["atom_types"].dtype == torch.long
        assert r["lattice"].shape == (3, 3) and r["lattice"].dtype == torch.float32
        assert r["lengths"].shape == (3,) and r["lengths"].dtype == torch.float32
        assert r["angles"].shape == (3,) and r["angles"].dtype == torch.float32
        assert (r["frac_coords"] >= 0).all() and (r["frac_coords"] < 1).all()
        assert (r["atom_types"] >= 1).all()


def test_all_columns_kept(split):
    name, _, records, _ = split
    columns = [c for c in pd.read_csv(FIXTURE_FILES[name]).columns if not c.startswith("Unnamed:")]
    for r in records:
        assert set(columns) <= set(r)
        assert r["formula"] == r[DATASETS[name].formula_column]


def test_wrapping_handles_unwrapped_and_float32_edge_coords():
    s = build_structure(pd.read_csv(FIXTURE_FILES["perov_5"])["cif"][0])
    s.replace(0, s.species[0], coords=[-0.25, 1.0 - 1e-9, 1.5])
    frac = structure_to_tensors(s)["frac_coords"]
    assert (frac >= 0).all() and (frac < 1).all()


def test_collate(split):
    _, _, records, _ = split
    dataset = CrystalDataset(records)
    loader = torch.utils.data.DataLoader(dataset, batch_size=5, collate_fn=collate_crystals)
    batch = next(iter(loader))
    b = 5
    n_total = sum(r["num_atoms"] for r in records[:b])
    assert batch["num_atoms"].shape == (b,)
    assert int(batch["num_atoms"].sum()) == n_total
    assert batch["F"].shape == (n_total, 3) and batch["F"].dtype == torch.float32
    assert batch["Z"].shape == (n_total,) and batch["Z"].dtype == torch.long
    assert batch["L"].shape == (b, 3, 3)
    assert batch["lengths"].shape == batch["angles"].shape == (b, 3)
    expected_batch = torch.cat(
        [torch.full((r["num_atoms"],), i) for i, r in enumerate(records[:b])]
    )
    assert torch.equal(batch["batch"], expected_batch)
    assert torch.equal(batch["F"][batch["batch"] == 1], records[1]["frac_coords"])
    assert "material_id" not in batch["props"]
    for v in batch["props"].values():
        assert v.shape == (b,)
    assert len(batch["material_id"]) == len(batch["formula"]) == b


# Disabled until Milestone 3. collate_crystals currently also returns lengths, angles, props
# (every numeric CSV column, including space group numbers), material_id and formula, so this
# test would fail. Enable it only if collate_crystals is restricted to the training fields;
# it then guards against extra fields, which could leak information about the target
# structure, reaching training.
#
# TRAINING_FIELDS = {"F", "Z", "L", "batch", "num_atoms"}
#
#
# def test_collate_returns_only_training_fields(split):
#     _, _, records, _ = split
#     batch = collate_crystals(records[:5])
#     assert set(batch) == TRAINING_FIELDS


def test_property_columns_collated(split):
    name, _, records, _ = split
    batch = collate_crystals(records[:3])
    assert DATASETS[name].prop in batch["props"]


def test_magnetic_density_stays_with_its_crystal(tmp_path):
    """After shuffling and collation, entry i of the magnetic density belongs to crystal i:
    the value is the CSV's value for batch["material_id"][i], and the atoms of crystal i have
    that row's formula."""
    path = FIXTURE_FILES["mp_20_mp"]
    cfg = DATASETS["mp_20_mp"]
    records = preprocess_split(
        path,
        niggli=cfg.niggli,
        primitive=cfg.primitive,
        formula_column=cfg.formula_column,
        workers=1,
        cache_path=tmp_path / "fixture.pt",
        progress=False,
    )
    csv = pd.read_csv(path, index_col=0).set_index("material_id")
    order = torch.randperm(len(records), generator=torch.Generator().manual_seed(0))[:12]
    batch = collate_crystals([records[i] for i in order])
    density = batch["props"][cfg.prop]
    assert density.shape == (12,)
    for i, mid in enumerate(batch["material_id"]):
        assert density[i].item() == pytest.approx(csv.at[mid, cfg.prop], rel=1e-12)
        z = batch["Z"][batch["batch"] == i]
        composition = Composition(Counter(Element.from_Z(int(n)).symbol for n in z))
        assert composition.reduced_formula == csv.at[mid, "pretty_formula"]

    # The explicit label y carries the same values, with has_y and source alongside.
    labelled = collate_crystals([records[i] for i in order], prop=cfg.prop)
    assert labelled["y"].dtype == torch.float32 and labelled["has_y"].all()
    torch.testing.assert_close(labelled["y"], density.float())
    assert labelled["source"] == [csv.at[m, "source"] for m in labelled["material_id"]]


def test_missing_labels_become_nan_and_has_y_false(split):
    _, _, records, _ = split
    some = [dict(r) for r in records[:3]]
    some[1]["label"] = None  # missing value
    some[0]["label"], some[2]["label"] = 0.1, float("nan")
    batch = collate_crystals(some, prop="label")
    assert batch["has_y"].tolist() == [True, False, False]
    assert batch["y"][0].item() == pytest.approx(0.1) and batch["y"][1:].isnan().all()
    # Without prop every label is missing; perov_5 and mp_20 records have no source.
    unlabelled = collate_crystals(records[:3])
    assert not unlabelled["has_y"].any() and unlabelled["y"].isnan().all()


@pytest.mark.skipif(not (DATA / "mp_20_mp").exists(), reason="needs data/mp_20_mp (not in CI)")
def test_mp_20_mp_material_ids_in_one_split_only():
    ids = [
        pd.read_csv(DATA / "mp_20_mp" / f"{s}.csv", usecols=["material_id"])["material_id"]
        for s in SPLITS
    ]
    for s, part in zip(SPLITS, ids, strict=True):
        assert not part.duplicated().any(), f"an ID appears twice in {s}"
    for a in range(3):
        for b in range(a + 1, 3):
            shared = set(ids[a]) & set(ids[b])
            assert not shared, f"{SPLITS[a]} and {SPLITS[b]} share {sorted(shared)[:5]}"


def test_cache_round_trip(split, tmp_path):
    _, _, records, cache = split
    # The fixture wrote a cache; loading it again must give equal records.
    cfg_flags = load_cache(cache)
    assert cfg_flags["niggli"] is True and cfg_flags["primitive"] is False
    path = tmp_path / "copy.pt"
    save_cache(records, path, niggli=True, primitive=False)
    loaded = load_cache(path)["records"]
    assert len(loaded) == len(records)
    for a, b in zip(records, loaded, strict=True):
        assert a.keys() == b.keys()
        for k in a:
            if isinstance(a[k], torch.Tensor):
                assert torch.equal(a[k], b[k])
            elif isinstance(a[k], float) and np.isnan(a[k]):
                assert np.isnan(b[k])
            else:
                assert a[k] == b[k]


def test_preprocess_split_uses_cache(split):
    name, _, records, cache = split
    cfg = DATASETS[name]
    again = preprocess_split(
        FIXTURE_FILES[name],
        niggli=cfg.niggli,
        primitive=cfg.primitive,
        cache_path=cache,
        progress=False,
    )
    assert len(again) == len(records)
    with pytest.raises(ValueError):
        preprocess_split(FIXTURE_FILES[name], niggli=False, cache_path=cache, progress=False)
