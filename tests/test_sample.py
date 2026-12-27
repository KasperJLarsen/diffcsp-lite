"""Tests for sample.py: the predictor-corrector sampler and classifier-free guidance."""

import pytest
import torch

from diffcsp_lite.diffusion import Diffusion
from diffcsp_lite.model import CSPNet
from diffcsp_lite.sample import lattice_parameters, sample, sample_num_atoms


@pytest.fixture(scope="module")
def setup():
    """A small model and a 20-step schedule: enough to exercise every update quickly."""
    torch.manual_seed(0)
    model = CSPNet(hidden_dim=32, num_layers=2, time_dim=16, num_freqs=8, num_rbf=8).eval()
    with torch.no_grad():  # make the conditioning matter (it starts at zero per layer)
        for projection in model.cond_projections:
            projection.weight.normal_(std=0.3)
    diffusion = Diffusion(timesteps=20, sigma_norm_samples=500)
    return model, diffusion, torch.tensor([3, 1, 5])


def run(setup, **kwargs):
    model, diffusion, num_atoms = setup
    return sample(model, diffusion, num_atoms, generator=torch.Generator().manual_seed(7), **kwargs)


class ForcedConditioning(torch.nn.Module):
    """Wraps the model so that every call is conditioned on y_value (cond_mask all True)."""

    def __init__(self, model: CSPNet, y_value: float) -> None:
        super().__init__()
        self.model, self.y_value = model, y_value

    def forward(self, A, F, L, t, y, cond_mask, batch, num_atoms):
        y = torch.full_like(t, self.y_value, dtype=torch.float32)
        mask = torch.ones_like(cond_mask)
        return self.model(A, F, L, t, y, mask, batch, num_atoms)


def test_output_shapes_and_ranges(setup):
    out = run(setup, w=2.0, target_y=0.1)
    assert out["atom_types"].shape == (9,) and out["frac_coords"].shape == (9, 3)
    assert out["lattices"].shape == (3, 3, 3)
    assert out["lengths"].shape == (3, 3) and out["angles"].shape == (3, 3)
    assert out["atom_types"].min() >= 1 and out["atom_types"].max() <= 100
    assert (out["frac_coords"] >= 0).all() and (out["frac_coords"] < 1).all()
    assert out["w"] == 2.0 and torch.allclose(out["target_y"], torch.full((3,), 0.1))
    assert all(torch.isfinite(v).all() for v in (out["frac_coords"], out["lattices"]))


def test_w0_equals_unconditioned_run(setup):
    guided = run(setup, w=0.0, target_y=0.2)
    plain = run(setup)  # no target at all: the null pass
    for key in ("atom_types", "frac_coords", "lattices"):
        assert torch.equal(guided[key], plain[key])


def test_w1_equals_conditional_run(setup):
    model, diffusion, num_atoms = setup
    guided = run(setup, w=1.0, target_y=0.2)
    conditional = sample(
        ForcedConditioning(model, 0.2),
        diffusion,
        num_atoms,
        generator=torch.Generator().manual_seed(7),
    )  # w = 0: one pass per call, which the wrapper conditions on y = 0.2
    torch.testing.assert_close(guided["lattices"], conditional["lattices"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(
        guided["frac_coords"], conditional["frac_coords"], atol=1e-4, rtol=1e-4
    )
    assert torch.equal(guided["atom_types"], conditional["atom_types"])


def test_guidance_changes_the_result(setup):
    a = run(setup, w=0.0, target_y=0.2)
    b = run(setup, w=3.0, target_y=0.2)
    assert not torch.allclose(a["lattices"], b["lattices"])


def test_guidance_needs_a_target(setup):
    with pytest.raises(ValueError, match="target_y"):
        run(setup, w=1.0)


def test_csp_task_keeps_atom_types():
    torch.manual_seed(0)
    model = CSPNet(hidden_dim=32, num_layers=2, time_dim=16, num_freqs=8, num_rbf=8).eval()
    diffusion = Diffusion(task="csp", timesteps=10, sigma_norm_samples=200)
    types = torch.tensor([26, 26, 8, 8, 8])
    out = sample(
        model,
        diffusion,
        torch.tensor([5]),
        generator=torch.Generator().manual_seed(0),
        atom_types=types,
    )
    assert torch.equal(out["atom_types"], types)


def test_lattice_parameters_of_a_known_cell():
    L = torch.tensor(
        [
            [[3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 5.0]],
            [[1.0, 0.0, 0.0], [0.5, 3**0.5 / 2, 0.0], [0.0, 0.0, 2.0]],
        ]
    )
    lengths, angles = lattice_parameters(L)
    torch.testing.assert_close(lengths[0], torch.tensor([3.0, 4.0, 5.0]))
    torch.testing.assert_close(angles[0], torch.tensor([90.0, 90.0, 90.0]))
    torch.testing.assert_close(angles[1], torch.tensor([90.0, 90.0, 60.0]), atol=1e-4, rtol=0)


def test_sample_num_atoms_follows_distribution():
    p = torch.tensor([0.0, 0.0, 0.25, 0.0, 0.75])
    n = sample_num_atoms(p, 4000, torch.Generator().manual_seed(0))
    assert set(n.tolist()) == {2, 4}
    assert (n == 4).float().mean().item() == pytest.approx(0.75, abs=0.03)
