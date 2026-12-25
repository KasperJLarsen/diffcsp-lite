"""Tests for diffusion.py: schedules, wrapped-normal score, forward noising and loss."""

import math

import numpy as np
import pytest
import torch

from diffcsp_lite import diffusion as dif
from diffcsp_lite.batching import batch_index


@pytest.fixture(scope="module")
def diffusion() -> dif.Diffusion:
    """Full DiffCSP schedules (the sigma_norm Monte Carlo takes a few seconds, once)."""
    return dif.Diffusion()


# ----- original formulas, ported for comparison --------------------------------------------


def original_cosine_betas(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """DiffCSP diff_utils.cosine_beta_schedule (float32, as in the original)."""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


def original_d_log_p(x: torch.Tensor, sigma, N: int = 10, T: float = 1.0) -> torch.Tensor:
    """DiffCSP diff_utils.d_log_p_wrapped_normal, in float64 (it returns MINUS the score)."""
    x = x.double()
    num = sum(
        (x + T * i) / sigma**2 * torch.exp(-((x + T * i) ** 2) / 2 / sigma**2)
        for i in range(-N, N + 1)
    )
    den = sum(torch.exp(-((x + T * i) ** 2) / 2 / sigma**2) for i in range(-N, N + 1))
    return num / den


# ----- schedules ------------------------------------------------------------------------------


def test_beta_schedule_matches_original(diffusion):
    b = diffusion.beta_scheduler
    assert b.betas.shape == (1001,) and b.betas[0] == 0
    torch.testing.assert_close(b.betas[1:], original_cosine_betas(1000), atol=1e-6, rtol=1e-4)
    assert b.betas[1:].min() >= 0.0001 - 1e-9 and b.betas[1:].max() <= 0.9999 + 1e-7
    assert b.alphas_cumprod[0] == 1.0
    assert (b.alphas_cumprod[1:] < b.alphas_cumprod[:-1]).all()  # strictly decreasing
    torch.testing.assert_close(b.alphas_cumprod, torch.cumprod(1 - b.betas.double(), 0).float())
    # Posterior standard deviation sqrt(beta_t (1 - abar_{t-1}) / (1 - abar_t)), 0 at t = 0, 1.
    t = 500
    abar = b.alphas_cumprod.double()
    expected = math.sqrt(b.betas[t].item() * (1 - abar[t - 1]) / (1 - abar[t]))
    assert b.sigmas[t].item() == pytest.approx(expected, rel=1e-5)
    assert b.sigmas[0] == 0 and b.sigmas[1] == 0  # abar_0 = 1


def test_sigma_schedule_is_geometric(diffusion):
    s = diffusion.sigma_scheduler.sigmas
    assert s.shape == (1001,) and s[0] == 0
    assert s[1].item() == pytest.approx(0.005) and s[-1].item() == pytest.approx(0.5)
    ratios = s[2:] / s[1:-1]
    torch.testing.assert_close(ratios, torch.full_like(ratios, 100 ** (1 / 999)))


def test_sigma_norm_limits(diffusion):
    norms = diffusion.sigma_scheduler.sigmas_norm
    assert norms[0] == 1.0
    # Small sigma: the wrapped normal is a normal, E[(x / sigma^2)^2] = 1 / sigma^2 (MC: ~1.4 %).
    assert norms[1].item() == pytest.approx(1 / 0.005**2, rel=0.05)
    # Large sigma: compare with quadrature of p(x) score(x)^2 over one period.
    x = torch.linspace(0, 1, 20_001, dtype=torch.float64)[:-1]
    log_p = dif.wrapped_normal_log_density(x, 0.5)
    p = torch.exp(log_p - log_p.max())
    p = p / p.sum()
    exact = (p * dif.wrapped_normal_score(x, 0.5) ** 2).sum().item()
    assert norms[-1].item() == pytest.approx(exact, rel=0.05)


# ----- wrapped normal --------------------------------------------------------------------------


@pytest.mark.parametrize("sigma", [0.005, 0.05, 0.2, 0.5])
def test_score_matches_finite_difference(sigma):
    x = torch.linspace(-0.49, 0.49, 41, dtype=torch.float64)
    if sigma < 0.01:
        x = x * 0.02  # keep x within a few sigma, where log p is not astronomically steep
    h = 1e-6 * sigma
    fd = (
        dif.wrapped_normal_log_density(x + h, sigma) - dif.wrapped_normal_log_density(x - h, sigma)
    ) / (2 * h)
    torch.testing.assert_close(dif.wrapped_normal_score(x, sigma), fd, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("sigma", [0.01, 0.1, 0.5])
def test_score_is_periodic_and_odd(sigma):
    x = torch.rand(100, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    score = dif.wrapped_normal_score(x, sigma)
    torch.testing.assert_close(dif.wrapped_normal_score(x + 1, sigma), score)
    torch.testing.assert_close(dif.wrapped_normal_score(x - 3, sigma), score)
    torch.testing.assert_close(dif.wrapped_normal_score(-x, sigma), -score)


def test_score_is_minus_original_d_log_p():
    x = torch.linspace(-0.3, 0.3, 61, dtype=torch.float64)
    for sigma in (0.05, 0.2, 0.5):
        torch.testing.assert_close(dif.wrapped_normal_score(x, sigma), -original_d_log_p(x, sigma))


def test_score_is_finite_for_small_sigma_far_from_zero():
    # The original's float32 ratio of sums is 0 / 0 here.
    x = torch.tensor([0.5, 0.3, -0.4], dtype=torch.float64)
    assert torch.isfinite(dif.wrapped_normal_score(x, 0.005)).all()


def test_score_broadcasts_per_atom_sigma():
    x = torch.randn(4, 3, dtype=torch.float64) * 0.01
    sigma = torch.tensor([0.01, 0.02, 0.05, 0.1], dtype=torch.float64)[:, None]
    out = dif.wrapped_normal_score(x, sigma)
    assert out.shape == (4, 3)
    torch.testing.assert_close(out[2], dif.wrapped_normal_score(x[2], 0.05))


# ----- forward noising and loss ---------------------------------------------------------------


def toy_batch(num_atoms=(2, 3, 1)):
    g = torch.Generator().manual_seed(0)
    num_atoms = torch.tensor(num_atoms)
    n = int(num_atoms.sum())
    return {
        "F": torch.rand(n, 3, generator=g),
        "Z": torch.randint(1, 101, (n,), generator=g),
        "L": torch.randn(len(num_atoms), 3, 3, generator=g) + 4 * torch.eye(3),
        "num_atoms": num_atoms,
        "batch": batch_index(num_atoms),
    }


def test_sample_t_range(diffusion):
    t = diffusion.sample_t(10_000, torch.Generator().manual_seed(0))
    assert t.dtype == torch.long and t.min() == 1 and t.max() == 1000


def test_noise_follows_the_forward_equations(diffusion):
    b = toy_batch()
    t = torch.tensor([1, 500, 1000])
    noisy = diffusion.noise(b["F"], b["Z"], b["L"], b["num_atoms"], t, torch.Generator())
    abar = diffusion.beta_scheduler.alphas_cumprod[t]
    expected_L = (
        abar.sqrt()[:, None, None] * b["L"] + (1 - abar).sqrt()[:, None, None] * noisy["eps_L"]
    )
    torch.testing.assert_close(noisy["L_t"], expected_L)
    assert noisy["F_t"].shape == (6, 3) and (noisy["F_t"] >= 0).all() and (noisy["F_t"] < 1).all()
    assert noisy["A_t"].shape == (6, 100) and noisy["target_F"].shape == (6, 3)
    # Atom types: one-hot at index Z - 1, noised with the crystal's abar.
    one_hot = torch.nn.functional.one_hot(b["Z"] - 1, 100).float()
    abar_atom = abar.repeat_interleave(b["num_atoms"])[:, None]
    torch.testing.assert_close(
        noisy["A_t"], abar_atom.sqrt() * one_hot + (1 - abar_atom).sqrt() * noisy["eps_A"]
    )


def test_coordinate_target_sign_and_scale(diffusion):
    # At t = 1 (sigma 0.005) the wrapped normal is a normal: score(sigma eps) = -eps / sigma, so
    # the original's target d_log_p / sqrt(norm) = (eps / sigma) / (1 / sigma) = eps (about).
    b = toy_batch()
    t = torch.ones(3, dtype=torch.long)
    noisy = diffusion.noise(
        b["F"], b["Z"], b["L"], b["num_atoms"], t, torch.Generator().manual_seed(1)
    )
    g = torch.Generator().manual_seed(1)  # replay the draws: eps_L first, then eps_F
    torch.randn(3, 3, 3, generator=g)
    eps_F = torch.randn(6, 3, generator=g)
    torch.testing.assert_close(noisy["target_F"], eps_F, rtol=0.05, atol=0.02)
    wrapped = (b["F"] + 0.005 * eps_F) % 1.0
    torch.testing.assert_close(noisy["F_t"], wrapped)


def test_perfect_predictions_give_zero_loss(diffusion):
    b = toy_batch()
    t = diffusion.sample_t(3, torch.Generator().manual_seed(0))
    noisy = diffusion.noise(b["F"], b["Z"], b["L"], b["num_atoms"], t, torch.Generator())
    perfect = (noisy["eps_L"], noisy["target_F"], noisy["eps_A"])
    out = diffusion.loss_from_outputs(perfect, noisy)
    assert out["loss"].item() == 0.0
    zero = tuple(torch.zeros_like(p) for p in perfect)
    out = diffusion.loss_from_outputs(zero, noisy)
    expected = (
        (noisy["eps_L"] ** 2).mean()
        + (noisy["target_F"] ** 2).mean()
        + 20 * (noisy["eps_A"] ** 2).mean()
    )
    torch.testing.assert_close(out["loss"], expected)


def test_loss_calls_model_with_spec_signature(diffusion):
    b = toy_batch()
    seen = {}

    def model(A_t, F_t, L_t, t, y, cond_mask, batch, num_atoms):
        seen.update(A=A_t.shape, F=F_t.shape, L=L_t.shape, t=t.shape, batch=batch.shape)
        return torch.zeros_like(L_t), torch.zeros_like(F_t), torch.zeros_like(A_t)

    y, mask = torch.tensor([0.1, float("nan"), 0.0]), torch.tensor([True, False, True])
    out = diffusion.loss(model, b, y, mask, torch.Generator().manual_seed(0))
    assert seen == {"A": (6, 100), "F": (6, 3), "L": (3, 3, 3), "t": (3,), "batch": (6,)}
    assert set(out) == {"loss", "loss_lattice", "loss_coord", "loss_type"}
    assert all(torch.isfinite(v) for v in out.values())


def test_csp_task_keeps_types_clean_and_drops_type_loss():
    csp = dif.Diffusion(task="csp", sigma_norm_samples=100)  # fast; norms irrelevant here
    b = toy_batch()
    noisy = csp.noise(b["F"], b["Z"], b["L"], b["num_atoms"], torch.tensor([500, 500, 500]))
    torch.testing.assert_close(noisy["A_t"], torch.nn.functional.one_hot(b["Z"] - 1, 100).float())
    out = csp.loss_from_outputs((noisy["eps_L"], noisy["target_F"], torch.randn(6, 100)), noisy)
    assert out["loss_type"].item() == 0.0 and out["loss"].item() == 0.0


def test_unknown_task_rejected():
    with pytest.raises(ValueError, match="task"):
        dif.Diffusion(task="flow")


def test_sigma_grid_matches_original():
    # The original's grid: exp(linspace(log 0.005, log 0.5, 1000)) in numpy.
    grid = np.exp(np.linspace(np.log(0.005), np.log(0.5), 1000))
    s = dif.SigmaScheduler(n_samples=10).sigmas[1:]
    np.testing.assert_allclose(s.numpy(), grid, rtol=1e-6)
