"""Noise schedules, the wrapped-normal torus score, forward noising and the training loss.

Follows DiffCSP's ab initio model (diffcsp/pl_modules/diffusion_w_type.py and diff_utils.py);
docs/b1_diffusion_and_cspnet.md lists every constant taken from it and every difference.

Three variables are diffused, with one time step t in 1..T per crystal:
  lattice L (B, 3, 3)      DDPM:  L_t = sqrt(abar_t) L_0 + sqrt(1 - abar_t) eps_L
  atom types A (N, 100)    DDPM on one-hot vectors, same abar_t
  coordinates F (N, 3)     wrapped normal on the torus: F_t = (F_0 + sigma_t eps_F) mod 1
The network predicts eps_L, eps_A and the normalised coordinate target
-score(sigma_t eps_F; sigma_t) / sqrt(sigma_norm_t), the original's sign convention.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

MAX_ATOMIC_NUM = 100  # one-hot width; index Z - 1
TIMESTEPS = 1000
COSINE_S = 0.008
BETA_CLIP = (0.0001, 0.9999)
SIGMA_BEGIN = 0.005
SIGMA_END = 0.5
WRAPPED_NORMAL_TERMS = 10  # k = -10..10
SIGMA_NORM_SAMPLES = 10_000
COSTS = {"lattice": 1.0, "coord": 1.0, "type": 20.0}
TASKS = ("gen", "csp")  # gen: types diffused; csp: types given (clean one-hot, no type loss)


# --------------------------------------------------------------------------------------
# Schedules
# --------------------------------------------------------------------------------------


def cosine_beta_schedule(timesteps: int = TIMESTEPS, s: float = COSINE_S) -> Tensor:
    """(T,) float64 betas of the cosine schedule (Nichol and Dhariwal), clipped as DiffCSP."""
    x = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
    return betas.clamp(*BETA_CLIP)


class BetaScheduler(nn.Module):
    """DDPM schedule for the lattice and the atom types; every buffer has shape (T + 1,).

    Index t = 1..T; index 0 is padding: betas[0] = 0, alphas_cumprod[0] = 1, sigmas[0] = 0.
    `sigmas[t]` is the posterior standard deviation used by the ancestral sampler.
    """

    def __init__(self, timesteps: int = TIMESTEPS) -> None:
        super().__init__()
        self.timesteps = timesteps
        betas = torch.cat([torch.zeros(1, dtype=torch.float64), cosine_beta_schedule(timesteps)])
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        sigmas = torch.zeros_like(betas)
        sigmas[1:] = betas[1:] * (1.0 - alphas_cumprod[:-1]) / (1.0 - alphas_cumprod[1:])
        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas", alphas.float())
        self.register_buffer("alphas_cumprod", alphas_cumprod.float())
        self.register_buffer("sigmas", sigmas.sqrt().float())


class SigmaScheduler(nn.Module):
    """Coordinate noise levels; buffers `sigmas` and `sigmas_norm` have shape (T + 1,).

    sigmas[t] is geometric from sigma_begin (t = 1) to sigma_end (t = T); sigmas[0] = 0.
    sigmas_norm[t] = E[score(x; sigma_t)^2] for x = sigma_t * N(0, 1) wrapped mod 1, by seeded
    Monte Carlo as in DiffCSP; sigmas_norm[0] = 1.
    """

    def __init__(
        self,
        timesteps: int = TIMESTEPS,
        sigma_begin: float = SIGMA_BEGIN,
        sigma_end: float = SIGMA_END,
        n_samples: int = SIGMA_NORM_SAMPLES,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.timesteps = timesteps
        self.sigma_begin = sigma_begin
        self.sigma_end = sigma_end
        sigmas = torch.from_numpy(
            np.exp(np.linspace(np.log(sigma_begin), np.log(sigma_end), timesteps))
        )
        norms = sigma_norm(sigmas, n_samples, torch.Generator().manual_seed(seed))
        self.register_buffer("sigmas", torch.cat([torch.zeros(1), sigmas.float()]))
        self.register_buffer("sigmas_norm", torch.cat([torch.ones(1), norms.float()]))


# --------------------------------------------------------------------------------------
# Wrapped normal on the torus [0, 1)
# --------------------------------------------------------------------------------------


def _wrapped_exponents(x: Tensor, sigma: Tensor, n_terms: int) -> tuple[Tensor, Tensor]:
    """(..., 2 n_terms + 1) shifted values x + k and exponents -(x + k)^2 / (2 sigma^2)."""
    k = torch.arange(-n_terms, n_terms + 1, dtype=torch.float64, device=x.device)
    shifted = x.double().unsqueeze(-1) + k
    sigma = torch.as_tensor(sigma, dtype=torch.float64, device=x.device).unsqueeze(-1)
    return shifted, -(shifted**2) / (2 * sigma**2), sigma


def wrapped_normal_log_density(
    x: Tensor, sigma: Tensor | float, n_terms: int = WRAPPED_NORMAL_TERMS
) -> Tensor:
    """log of sum_k exp(-(x + k)^2 / (2 sigma^2)), k = -n_terms..n_terms; float64.

    Unnormalised (the constant does not affect the score). x and sigma broadcast.
    """
    _, exponents, _ = _wrapped_exponents(x, sigma, n_terms)
    return torch.logsumexp(exponents, dim=-1)


def wrapped_normal_score(
    x: Tensor, sigma: Tensor | float, n_terms: int = WRAPPED_NORMAL_TERMS
) -> Tensor:
    """d/dx log p_wn(x; sigma), the true derivative; float64, broadcasting x and sigma.

    Computed as sum_k w_k * (-(x + k) / sigma^2) with softmax weights w_k (log-sum-exp), which
    is stable for small sigma. DiffCSP's d_log_p_wrapped_normal returns MINUS this value.
    Periodic in x with period 1 and odd in x.
    """
    shifted, exponents, sigma64 = _wrapped_exponents(x, sigma, n_terms)
    weights = torch.softmax(exponents, dim=-1)
    return (weights * (-shifted / sigma64**2)).sum(dim=-1)


def sigma_norm(
    sigmas: Tensor,
    n_samples: int = SIGMA_NORM_SAMPLES,
    generator: torch.Generator | None = None,
    chunk: int = 50,
) -> Tensor:
    """(S,) float64 E[score(x; sigma)^2], x = sigma * N(0, 1) mod 1, by Monte Carlo.

    Args:
        sigmas: (S,) noise levels.
        n_samples: Monte Carlo samples per sigma (DiffCSP: 10,000).
        generator: for reproducible samples.
        chunk: sigmas processed at once (bounds memory: n_samples x chunk x 21 doubles).
    """
    sigmas = sigmas.double()
    out = torch.empty_like(sigmas)
    for start in range(0, len(sigmas), chunk):
        s = sigmas[start : start + chunk]
        x = (s * torch.randn(n_samples, len(s), generator=generator, dtype=torch.float64)) % 1.0
        out[start : start + chunk] = (wrapped_normal_score(x, s) ** 2).mean(dim=0)
    return out


# --------------------------------------------------------------------------------------
# Forward noising and loss
# --------------------------------------------------------------------------------------


class Diffusion(nn.Module):
    """Schedules plus forward noising and the loss of DiffCSP's ab initio model.

    Args:
        task: "gen" (atom types diffused) or "csp" (types given as clean one-hot, no type loss).
        timesteps, sigma_begin, sigma_end: schedule constants (DiffCSP's mp_20 values).
        costs: loss weights {"lattice", "coord", "type"} (DiffCSP: 1, 1, 20).
        sigma_norm_samples: Monte Carlo samples per noise level (DiffCSP: 10,000).
        seed: seed of the sigma_norm Monte Carlo.
    """

    def __init__(
        self,
        task: str = "gen",
        timesteps: int = TIMESTEPS,
        sigma_begin: float = SIGMA_BEGIN,
        sigma_end: float = SIGMA_END,
        costs: dict[str, float] | None = None,
        sigma_norm_samples: int = SIGMA_NORM_SAMPLES,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, got {task!r}")
        self.task = task
        self.timesteps = timesteps
        self.costs = dict(COSTS if costs is None else costs)
        self.beta_scheduler = BetaScheduler(timesteps)
        self.sigma_scheduler = SigmaScheduler(
            timesteps, sigma_begin, sigma_end, sigma_norm_samples, seed
        )

    def sample_t(self, batch_size: int, generator: torch.Generator | None = None) -> Tensor:
        """(B,) long time steps drawn uniformly from 1..T."""
        device = self.beta_scheduler.betas.device
        t = torch.randint(1, self.timesteps + 1, (batch_size,), generator=generator)
        return t.to(device)

    def noise(
        self,
        F0: Tensor,
        Z: Tensor,
        L0: Tensor,
        num_atoms: Tensor,
        t: Tensor,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        """Noisy inputs and regression targets at time steps t.

        Args:
            F0: (N, 3) clean fractional coordinates in [0, 1).
            Z: (N,) atomic numbers 1..100.
            L0: (B, 3, 3) clean lattices, vectors as rows, Angstrom.
            num_atoms: (B,) atoms per crystal.
            t: (B,) long time steps in 1..T.
            generator: for the noise (on CPU).

        Returns:
            F_t (N, 3) in [0, 1), A_t (N, 100), L_t (B, 3, 3), and the targets eps_L (B, 3, 3),
            eps_A (N, 100) and target_F (N, 3) = -score(sigma_t eps_F) / sqrt(sigma_norm_t).
        """
        device = L0.device

        def randn(*shape: int) -> Tensor:
            return torch.randn(*shape, generator=generator).to(device)

        abar = self.beta_scheduler.alphas_cumprod[t]  # (B,)
        c0, c1 = abar.sqrt(), (1.0 - abar).sqrt()
        sigma = self.sigma_scheduler.sigmas[t].repeat_interleave(num_atoms)[:, None]  # (N, 1)
        norm = self.sigma_scheduler.sigmas_norm[t].repeat_interleave(num_atoms)[:, None]

        eps_L = randn(*L0.shape)
        L_t = c0[:, None, None] * L0 + c1[:, None, None] * eps_L

        eps_F = randn(*F0.shape)
        F_t = (F0 + sigma * eps_F) % 1.0
        score = wrapped_normal_score(sigma * eps_F, sigma).float()
        target_F = -score / norm.sqrt()

        A0 = F.one_hot(Z.long() - 1, num_classes=MAX_ATOMIC_NUM).float()
        eps_A = randn(*A0.shape)
        if self.task == "gen":
            c0_atom = c0.repeat_interleave(num_atoms)[:, None]
            c1_atom = c1.repeat_interleave(num_atoms)[:, None]
            A_t = c0_atom * A0 + c1_atom * eps_A
        else:
            A_t = A0
        return {
            "F_t": F_t,
            "A_t": A_t,
            "L_t": L_t,
            "eps_L": eps_L,
            "eps_A": eps_A,
            "target_F": target_F,
        }

    def loss_from_outputs(
        self, outputs: tuple[Tensor, Tensor, Tensor], noisy: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """Weighted MSE of the model outputs (eps_L_hat, score_F_hat, eps_A_hat) vs targets.

        Each term is a mean over all its values; computed in float32. In task "csp" the type
        term is 0 and not added.
        """
        eps_L_hat, score_F_hat, eps_A_hat = (o.float() for o in outputs)
        loss_lattice = F.mse_loss(eps_L_hat, noisy["eps_L"])
        loss_coord = F.mse_loss(score_F_hat, noisy["target_F"])
        if self.task == "gen":
            loss_type = F.mse_loss(eps_A_hat, noisy["eps_A"])
        else:
            loss_type = torch.zeros((), device=loss_lattice.device)
        loss = (
            self.costs["lattice"] * loss_lattice
            + self.costs["coord"] * loss_coord
            + self.costs["type"] * loss_type
        )
        return {
            "loss": loss,
            "loss_lattice": loss_lattice,
            "loss_coord": loss_coord,
            "loss_type": loss_type,
        }

    def loss(
        self,
        model: Callable[..., tuple[Tensor, Tensor, Tensor]],
        batch: dict[str, Any],
        y: Tensor,
        cond_mask: Tensor,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        """Draw t and noise for a collated batch, run the model, return the loss terms.

        Args:
            model: called as model(A_t, F_t, L_t, t, y, cond_mask, batch, num_atoms).
            batch: from data.collate_crystals (keys F, Z, L, batch, num_atoms).
            y: (B,) magnetic density in muB/A^3 (ignored where cond_mask is False).
            cond_mask: (B,) bool, False = null conditioning.
        """
        num_atoms = batch["num_atoms"]
        t = self.sample_t(len(num_atoms), generator)
        noisy = self.noise(batch["F"], batch["Z"], batch["L"], num_atoms, t, generator)
        outputs = model(
            noisy["A_t"], noisy["F_t"], noisy["L_t"], t, y, cond_mask, batch["batch"], num_atoms
        )
        return self.loss_from_outputs(outputs, noisy)
