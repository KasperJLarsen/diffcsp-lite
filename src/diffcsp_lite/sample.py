"""Predictor-corrector sampler with classifier-free guidance.

The update equations are DiffCSP's (diffcsp/pl_modules/diffusion_w_type.py, CSPDiffusion.sample):
for t = T..1, a Langevin corrector step on the coordinates, then a predictor step: ancestral
DDPM for the lattice and the atom types, and the reverse wrapped-normal step for the
coordinates. The coordinate output of the network is DiffCSP's target (minus the normalised
score), so it is multiplied by sqrt(sigma_norm_t) and SUBTRACTED.

Guidance (ours): for w > 0 every network call evaluates the batch twice in one doubled batch,
conditioned on the target y and with the null label, and combines each output as
o = o_null + w * (o_cond - o_null). w = 0 runs only the null pass.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from diffcsp_lite.batching import batch_index
from diffcsp_lite.diffusion import MAX_ATOMIC_NUM, Diffusion
from diffcsp_lite.model import CSPNet

STEP_LR_GEN_MP20 = 5e-6  # DiffCSP's recommended step_lr for mp_20 generation


def lattice_parameters(L: Tensor) -> tuple[Tensor, Tensor]:
    """(B, 3, 3) lattices (rows a, b, c) -> lengths (B, 3) in A and angles (B, 3) in degrees
    (alpha between b and c, beta between a and c, gamma between a and b)."""
    lengths = L.norm(dim=-1)
    a, b, c = L[:, 0], L[:, 1], L[:, 2]

    def angle(u: Tensor, v: Tensor) -> Tensor:
        cos = (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1))
        return torch.rad2deg(torch.arccos(cos.clamp(-1.0, 1.0)))

    return lengths, torch.stack([angle(b, c), angle(a, c), angle(a, b)], dim=-1)


def sample_num_atoms(p_num_atoms: Tensor, n: int, generator: torch.Generator) -> Tensor:
    """(n,) atom counts drawn from p_num_atoms (index = number of atoms)."""
    return torch.multinomial(p_num_atoms.double().cpu(), n, replacement=True, generator=generator)


class _Guided:
    """Calls the network once (null or conditioned) or as one doubled batch (w > 0)."""

    def __init__(
        self,
        model: CSPNet,
        num_atoms: Tensor,
        w: float,
        y: Tensor | None,
        amp_dtype: torch.dtype | None,
    ) -> None:
        self.model, self.w, self.amp_dtype = model, w, amp_dtype
        device = num_atoms.device
        b = len(num_atoms)
        self.b, self.n = b, int(num_atoms.sum())
        self.batch = batch_index(num_atoms)
        nan = torch.full((b,), math.nan, device=device)
        if y is None:  # unconditioned: null pass only, whatever w is
            self.mode = "null"
        elif w == 0:
            self.mode = "null"
        else:
            self.mode = "guided"
        if self.mode == "null":
            self.num_atoms, self.y = num_atoms, nan
            self.mask = torch.zeros(b, dtype=torch.bool, device=device)
            self.batch_all = self.batch
        else:
            self.num_atoms = torch.cat([num_atoms, num_atoms])
            self.y = torch.cat([y, nan])
            self.mask = torch.cat(
                [
                    torch.ones(b, dtype=torch.bool, device=device),  # first half: conditioned
                    torch.zeros(b, dtype=torch.bool, device=device),  # second half: null
                ]
            )
            self.batch_all = batch_index(self.num_atoms)

    def __call__(self, A: Tensor, F: Tensor, L: Tensor, t: Tensor):
        if self.mode == "guided":
            A, F, L, t = (torch.cat([x, x]) for x in (A, F, L, t))
        with torch.autocast(
            device_type=A.device.type,
            dtype=self.amp_dtype or torch.bfloat16,
            enabled=self.amp_dtype is not None,
        ):
            outputs = self.model(A, F, L, t, self.y, self.mask, self.batch_all, self.num_atoms)
        eps_L, score_F, eps_A = (o.float() for o in outputs)
        if self.mode == "null":
            return eps_L, score_F, eps_A
        b, n, w = self.b, self.n, self.w
        return (
            eps_L[b:] + w * (eps_L[:b] - eps_L[b:]),
            score_F[n:] + w * (score_F[:n] - score_F[n:]),
            eps_A[n:] + w * (eps_A[:n] - eps_A[n:]),
        )


@torch.no_grad()
def sample(
    model: CSPNet,
    diffusion: Diffusion,
    num_atoms: Tensor,
    w: float = 0.0,
    target_y: float | Tensor | None = None,
    step_lr: float = STEP_LR_GEN_MP20,
    generator: torch.Generator | None = None,
    atom_types: Tensor | None = None,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Generate one batch of crystals.

    Args:
        model: the denoiser (use the EMA weights), in eval mode, on the target device.
        diffusion: schedules (same device as the model).
        num_atoms: (B,) atoms per crystal (e.g. from sample_num_atoms), on that device.
        w: guidance weight; 0 = unconditioned (null pass only).
        target_y: magnetic density in muB/A^3 to condition on (scalar or (B,)); needed for w > 0.
        step_lr: corrector step size (DiffCSP mp_20 generation: 5e-6).
        generator: CPU generator for all noise (reproducible across devices).
        atom_types: (N,) atomic numbers, only for diffusion.task == "csp" (types fixed).
        amp_dtype: e.g. torch.bfloat16 to run the network under autocast; None = float32.

    Returns:
        dict with ``atom_types`` (N,) long in 1..100, ``frac_coords`` (N, 3) in [0, 1),
        ``lattices`` (B, 3, 3), ``lengths`` and ``angles`` (B, 3), ``num_atoms`` (B,) (all on
        CPU), and the ``w`` and ``target_y`` used.
    """
    device = num_atoms.device
    if w > 0 and target_y is None:
        raise ValueError("guidance (w > 0) needs a target_y")
    b, n = len(num_atoms), int(num_atoms.sum())
    y = None
    if target_y is not None:
        y = torch.as_tensor(target_y, dtype=torch.float32, device=device).expand(b).clone()
    net = _Guided(model, num_atoms, w, y, amp_dtype)

    def randn(*shape: int) -> Tensor:
        return torch.randn(*shape, generator=generator).to(device)

    betas, sigmas = diffusion.beta_scheduler, diffusion.sigma_scheduler
    T = diffusion.timesteps
    L = randn(b, 3, 3)
    F = torch.rand(n, 3, generator=generator).to(device)
    if diffusion.task == "csp":
        if atom_types is None:
            raise ValueError("task 'csp' needs atom_types")
        A = torch.nn.functional.one_hot(atom_types.long() - 1, MAX_ATOMIC_NUM).float().to(device)
    else:
        A = randn(n, MAX_ATOMIC_NUM)

    for t in range(T, 0, -1):
        times = torch.full((b,), t, dtype=torch.long, device=device)
        alpha, abar = betas.alphas[t], betas.alphas_cumprod[t]
        posterior_std = betas.sigmas[t]
        sigma_x, norm = sigmas.sigmas[t], sigmas.sigmas_norm[t]
        c0 = 1.0 / alpha.sqrt()
        c1 = (1.0 - alpha) / (1.0 - abar).sqrt()
        last = t == 1

        # Corrector: Langevin step on the coordinates only.
        rand_F = torch.zeros(n, 3, device=device) if last else randn(n, 3)
        step = step_lr * (sigma_x / sigmas.sigma_begin) ** 2
        _, pred_F, _ = net(A, F, L, times)
        F_half = F - step * pred_F * norm.sqrt() + (2 * step).sqrt() * rand_F

        # Predictor: ancestral step for L and A, reverse wrapped-normal step for F.
        rand_L = torch.zeros(b, 3, 3, device=device) if last else randn(b, 3, 3)
        rand_A = torch.zeros(n, MAX_ATOMIC_NUM, device=device) if last else randn(n, MAX_ATOMIC_NUM)
        rand_F = torch.zeros(n, 3, device=device) if last else randn(n, 3)
        sigma_prev = sigmas.sigmas[t - 1]
        step = sigma_x**2 - sigma_prev**2
        std = (sigma_prev**2 * step / sigma_x**2).sqrt()
        pred_L, pred_F, pred_A = net(A, F_half, L, times)
        F = (F_half - step * pred_F * norm.sqrt() + std * rand_F) % 1.0
        L = c0 * (L - c1 * pred_L) + posterior_std * rand_L
        if diffusion.task == "gen":
            A = c0 * (A - c1 * pred_A) + posterior_std * rand_A

    lengths, angles = lattice_parameters(L)
    return {
        "atom_types": (A.argmax(dim=-1) + 1).cpu(),
        "frac_coords": F.cpu(),
        "lattices": L.cpu(),
        "lengths": lengths.cpu(),
        "angles": angles.cpu(),
        "num_atoms": num_atoms.cpu(),
        "w": float(w),
        "target_y": None if y is None else y.cpu(),
    }
