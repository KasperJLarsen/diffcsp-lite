"""Tests for model.py: CSPNet shapes, symmetries and the conditioning."""

from pathlib import Path

import pandas as pd
import pytest
import torch
from scipy.spatial.transform import Rotation

from diffcsp_lite.batching import batch_index
from diffcsp_lite.data import build_structure, structure_to_tensors
from diffcsp_lite.model import CSPNet, DistanceEmbedding, SinusoidalTimeEmbedding

FIXTURE = Path(__file__).parent / "fixtures" / "mp_20_mp_val32.csv"


def small_model(seed: int = 0) -> CSPNet:
    """A small CSPNet in float64, with the zero-initialised conditioning made non-zero so
    that every path (null vector, per-layer projections) is exercised."""
    torch.manual_seed(seed)
    model = CSPNet(hidden_dim=32, num_layers=2, time_dim=16, num_freqs=8, num_rbf=8).double()
    with torch.no_grad():
        model.property_embedding.null.normal_()
        for projection in model.cond_projections:
            projection.weight.normal_(std=0.3)
            projection.bias.normal_(std=0.3)
    return model.eval()


def random_inputs(num_atoms=(3, 1, 4), seed: int = 0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    num_atoms = torch.tensor(num_atoms)
    n, b = int(num_atoms.sum()), len(num_atoms)
    return {
        "A_t": torch.randn(n, 100, generator=g, dtype=dtype),
        "F_t": torch.rand(n, 3, generator=g, dtype=dtype),
        "L_t": torch.randn(b, 3, 3, generator=g, dtype=dtype) + 4 * torch.eye(3, dtype=dtype),
        "t": torch.randint(1, 1001, (b,), generator=g),
        "y": torch.rand(b, generator=g, dtype=dtype) * 0.2,
        "cond_mask": torch.tensor([True, False, True][:b] + [True] * max(0, b - 3)),
        "batch": batch_index(num_atoms),
        "num_atoms": num_atoms,
    }


def run(model, x):
    with torch.no_grad():
        return model(**x)


def close(a, b, tol=1e-9):
    torch.testing.assert_close(a, b, atol=tol, rtol=tol)


# ----- embeddings and shapes -------------------------------------------------------------------


def test_time_embedding_matches_original_formula():
    emb = SinusoidalTimeEmbedding(256)(torch.tensor([1, 500]))
    k = torch.arange(128)
    freqs = torch.exp(k * -(torch.log(torch.tensor(10000.0)) / 127))
    expected = torch.cat([torch.sin(500 * freqs), torch.cos(500 * freqs)])
    assert emb.shape == (2, 256)
    close(emb[1], expected, tol=1e-4)


def test_distance_embedding_layout():
    emb = DistanceEmbedding(n_freqs=4)
    d = torch.tensor([[0.1, 0.2, 0.3]])
    out = emb(d)
    assert out.shape == (1, 24) and emb.dim == 24
    # Layout [sin(axis0 k=0..3), sin(axis1 ...), sin(axis2 ...), cos(...)]; frequency 0 included.
    assert out[0, 0] == 0 and out[0, 12] == 1
    close(out[0, 5], torch.sin(torch.tensor(2 * torch.pi * 1 * 0.2)), tol=1e-6)


def test_default_model_output_shapes():
    model = CSPNet()  # DiffCSP's sizes: hidden 512, 6 layers, time 256, 128 frequencies
    x = random_inputs(dtype=torch.float32)
    eps_L, score_F, eps_A = run(model, x)
    assert eps_L.shape == (3, 3, 3) and score_F.shape == (8, 3) and eps_A.shape == (8, 100)
    assert all(torch.isfinite(o).all() for o in (eps_L, score_F, eps_A))
    n_params = sum(p.numel() for p in model.parameters())
    assert 10_000_000 < n_params < 15_000_000


def test_layer_widths_match_original():
    model = CSPNet()
    edge_in = model.layers[0].edge_mlp[0]
    assert edge_in.in_features == 2 * 512 + 9 + 768 and edge_in.out_features == 512
    assert model.atom_latent_emb.in_features == 512 + 256
    assert model.coord_out.bias is None and model.lattice_out.bias is None
    assert model.type_out.bias is not None


# ----- symmetries ------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1])
def test_rotation_equivariance(seed):
    model, x = small_model(seed), random_inputs(seed=seed)
    R = torch.from_numpy(Rotation.random(random_state=seed).as_matrix())  # float64
    eps_L, score_F, eps_A = run(model, x)
    rotated = dict(x, L_t=x["L_t"] @ R.T)
    eps_L_r, score_F_r, eps_A_r = run(model, rotated)
    close(eps_L_r, eps_L @ R.T)  # the lattice output rotates
    close(score_F_r, score_F)  # fractional outputs and types are unchanged
    close(eps_A_r, eps_A)


def test_atom_permutation_equivariance():
    model, x = small_model(), random_inputs()
    g = torch.Generator().manual_seed(3)
    offsets = [0, 3, 4]
    perm = torch.cat(
        [o + torch.randperm(n, generator=g) for o, n in zip(offsets, (3, 1, 4), strict=True)]
    )
    eps_L, score_F, eps_A = run(model, x)
    permuted = dict(x, A_t=x["A_t"][perm], F_t=x["F_t"][perm])
    eps_L_p, score_F_p, eps_A_p = run(model, permuted)
    close(eps_L_p, eps_L)
    close(score_F_p, score_F[perm])
    close(eps_A_p, eps_A[perm])


def test_translation_invariance():
    model, x = small_model(), random_inputs()
    shift = torch.tensor([0.37, 0.81, 0.05], dtype=torch.float64)
    shifted = dict(x, F_t=(x["F_t"] + shift) % 1.0)  # the same shift for every atom
    for a, b in zip(run(model, x), run(model, shifted), strict=True):
        close(a, b, tol=1e-7)


def test_mixed_batch_equals_crystals_alone():
    model, x = small_model(), random_inputs()
    eps_L, score_F, eps_A = run(model, x)
    start = 0
    for k, n in enumerate(x["num_atoms"].tolist()):
        atoms = slice(start, start + n)
        alone = {
            "A_t": x["A_t"][atoms],
            "F_t": x["F_t"][atoms],
            "L_t": x["L_t"][k : k + 1],
            "t": x["t"][k : k + 1],
            "y": x["y"][k : k + 1],
            "cond_mask": x["cond_mask"][k : k + 1],
            "batch": torch.zeros(n, dtype=torch.long),
            "num_atoms": torch.tensor([n]),
        }
        eps_L_k, score_F_k, eps_A_k = run(model, alone)
        close(eps_L_k[0], eps_L[k])
        close(score_F_k, score_F[atoms])
        close(eps_A_k, eps_A[atoms])
        start += n


def test_single_atom_crystal_sees_its_lattice():
    # With the self-pair, the Gram matrix reaches a one-atom crystal (crystal 1 here).
    model, x = small_model(), random_inputs()
    stretched = x["L_t"].clone()
    stretched[1] = stretched[1] * 1.3
    eps_A = run(model, x)[2]
    eps_A_s = run(model, dict(x, L_t=stretched))[2]
    assert not torch.allclose(eps_A[3], eps_A_s[3])  # atom 3 is the one-atom crystal
    close(eps_A_s[:3], eps_A[:3])  # other crystals unaffected


# ----- conditioning ----------------------------------------------------------------------------


def test_null_conditioning_ignores_y():
    model, x = small_model(), random_inputs()
    null = dict(x, cond_mask=torch.zeros(3, dtype=torch.bool))
    other_y = dict(null, y=torch.tensor([float("nan"), 5.0, -1.0], dtype=torch.float64))
    for a, b in zip(run(model, null), run(model, other_y), strict=True):
        close(a, b, tol=0.0)
        assert torch.isfinite(a).all()


def test_conditioning_changes_outputs():
    model, x = small_model(), random_inputs()
    x = dict(x, cond_mask=torch.ones(3, dtype=torch.bool))
    other = dict(x, y=x["y"] + 0.1)
    assert not torch.allclose(run(model, x)[1], run(model, other)[1])
    # ...and labelled differs from null for the same y.
    null = dict(x, cond_mask=torch.zeros(3, dtype=torch.bool))
    assert not torch.allclose(run(model, x)[1], run(model, null)[1])


def test_per_layer_conditioning_starts_at_zero():
    model = CSPNet(hidden_dim=32, num_layers=2, time_dim=16, num_freqs=8, num_rbf=8)
    for projection in model.cond_projections:
        assert torch.count_nonzero(projection.weight) == 0
        assert torch.count_nonzero(projection.bias) == 0
    assert torch.count_nonzero(model.property_embedding.null) == 0


def test_gradients_reach_all_parameters():
    model = small_model().train()
    x = random_inputs()
    x["cond_mask"] = torch.tensor([True, False, True])
    eps_L, score_F, eps_A = model(**x)
    (eps_L.square().sum() + score_F.square().sum() + eps_A.square().sum()).backward()
    missing = [name for name, p in model.named_parameters() if p.grad is None]
    assert not missing


# ----- lattice convention of the data ---------------------------------------------------------


def original_lattice_from_parameters(lengths, angles):
    """DiffCSP's lattice_params_to_matrix_torch (rows a, b, c)."""
    angles_r = torch.deg2rad(angles)
    coses, sins = torch.cos(angles_r), torch.sin(angles_r)
    val = (coses[:, 0] * coses[:, 1] - coses[:, 2]) / (sins[:, 0] * sins[:, 1])
    gamma_star = torch.arccos(torch.clamp(val, -1.0, 1.0))
    zeros = torch.zeros_like(lengths[:, 0])
    a = torch.stack([lengths[:, 0] * sins[:, 1], zeros, lengths[:, 0] * coses[:, 1]], dim=1)
    b = torch.stack(
        [
            -lengths[:, 1] * sins[:, 0] * torch.cos(gamma_star),
            lengths[:, 1] * sins[:, 0] * torch.sin(gamma_star),
            lengths[:, 1] * coses[:, 0],
        ],
        dim=1,
    )
    c = torch.stack([zeros, zeros, lengths[:, 2]], dim=1)
    return torch.stack([a, b, c], dim=1)


def test_stored_lattice_equals_original_construction():
    cifs = pd.read_csv(FIXTURE)["cif"].head(8)
    records = [structure_to_tensors(build_structure(c)) for c in cifs]
    L = torch.stack([r["lattice"] for r in records]).double()
    lengths = torch.stack([r["lengths"] for r in records]).double()
    angles = torch.stack([r["angles"] for r in records]).double()
    torch.testing.assert_close(
        L, original_lattice_from_parameters(lengths, angles), atol=1e-4, rtol=1e-5
    )
