"""CSPNet denoiser with magnetic-density conditioning.

The network is DiffCSP's CSPNet (diffcsp/pl_modules/cspnet.py) with the settings of its
ab initio model: hidden 512, 6 layers, SiLU, LayerNorm, Gram-matrix edge features, sinusoidal
embedding of fractional differences with 128 frequencies, fully connected edges (self-pairs
included), mean aggregation. docs/b1_diffusion_and_cspnet.md lists every constant.

Our addition: a property embedding of the magnetic density (or a learned null vector where
cond_mask is False), added to the time embedding and, through zero-initialised per-layer
linear maps, to the node features at each layer.

Symmetries (tested): rotating the lattice L -> L R^T leaves the coordinate and type outputs
unchanged and rotates the lattice output, eps_L_hat -> eps_L_hat R^T; permuting atoms permutes
the per-atom outputs; translating F mod 1 changes nothing.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from diffcsp_lite.batching import all_pairs_edges, mean_pool, scatter_mean
from diffcsp_lite.diffusion import MAX_ATOMIC_NUM

HIDDEN_DIM = 512
NUM_LAYERS = 6
TIME_DIM = 256
NUM_FREQS = 128
NUM_RBF = 64
Y_SCALE = 0.25  # muB/A^3; y / Y_SCALE lies in about [0, 1]


class SinusoidalTimeEmbedding(nn.Module):
    """(B,) time steps -> (B, dim): [sin(t w_k), cos(t w_k)], w_k = 10000^(-k / (dim/2 - 1))."""

    def __init__(self, dim: int = TIME_DIM) -> None:
        super().__init__()
        half = dim // 2
        freqs = torch.exp(-math.log(10000) / (half - 1) * torch.arange(half, dtype=torch.float32))
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: Tensor) -> Tensor:
        args = t.float()[:, None] * self.freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class DistanceEmbedding(nn.Module):
    """(E, 3) fractional differences -> (E, 6 n_freqs): sin and cos of 2 pi k d, k = 0..n-1.

    Layout as DiffCSP: [sin of (axis 0: k = 0..n-1, axis 1: ..., axis 2: ...), cos of the same].
    """

    def __init__(self, n_freqs: int = NUM_FREQS) -> None:
        super().__init__()
        freqs = 2 * math.pi * torch.arange(n_freqs, dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=False)
        self.dim = 6 * n_freqs

    def forward(self, d: Tensor) -> Tensor:
        args = (d.unsqueeze(-1) * self.freqs).reshape(d.shape[0], -1)  # (E, 3 n)
        return torch.cat([args.sin(), args.cos()], dim=-1)


class PropertyEmbedding(nn.Module):
    """Magnetic density -> (B, dim), or the learned null vector where cond_mask is False.

    y / y_scale is expanded in n_rbf Gaussian radial basis functions with centres
    linspace(0, 1, n_rbf) and width 1 / n_rbf, then passed through Linear, SiLU, Linear.
    """

    def __init__(self, dim: int = TIME_DIM, n_rbf: int = NUM_RBF, y_scale: float = Y_SCALE):
        super().__init__()
        self.y_scale = y_scale
        self.width = 1.0 / n_rbf
        self.register_buffer("centres", torch.linspace(0, 1, n_rbf), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(n_rbf, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.null = nn.Parameter(torch.zeros(dim))

    def forward(self, y: Tensor, cond_mask: Tensor) -> Tensor:
        """y (B,) in muB/A^3 (NaN allowed where cond_mask is False), cond_mask (B,) bool."""
        y = torch.where(cond_mask, y, torch.zeros_like(y)).float() / self.y_scale
        rbf = torch.exp(-((y[:, None] - self.centres) ** 2) / (2 * self.width**2))
        return torch.where(cond_mask[:, None], self.mlp(rbf), self.null.expand(len(y), -1))


class CSPLayer(nn.Module):
    """One message-passing layer of CSPNet (pre-LayerNorm, residual)."""

    def __init__(self, hidden_dim: int, dis_dim: int) -> None:
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + 9 + dis_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: Tensor, edges: Tensor, edge_gram: Tensor, edge_dist: Tensor) -> Tensor:
        """h (N, H), edges (2, E), edge_gram (E, 9), edge_dist (E, dis_dim) -> (N, H)."""
        x = self.layer_norm(h)
        i, j = edges
        messages = self.edge_mlp(torch.cat([x[i], x[j], edge_gram, edge_dist], dim=1))
        aggregated = scatter_mean(messages, i, x.shape[0])
        return h + self.node_mlp(torch.cat([x, aggregated], dim=1))


class CSPNet(nn.Module):
    """Denoiser: model(A_t, F_t, L_t, t, y, cond_mask, batch, num_atoms).

    Args (constructor): sizes; the defaults are DiffCSP's mp_20 values.
    """

    def __init__(
        self,
        hidden_dim: int = HIDDEN_DIM,
        num_layers: int = NUM_LAYERS,
        time_dim: int = TIME_DIM,
        num_freqs: int = NUM_FREQS,
        num_rbf: int = NUM_RBF,
        y_scale: float = Y_SCALE,
    ) -> None:
        super().__init__()
        self.time_embedding = SinusoidalTimeEmbedding(time_dim)
        self.property_embedding = PropertyEmbedding(time_dim, num_rbf, y_scale)
        self.distance_embedding = DistanceEmbedding(num_freqs)
        self.node_embedding = nn.Linear(MAX_ATOMIC_NUM, hidden_dim)
        self.atom_latent_emb = nn.Linear(hidden_dim + time_dim, hidden_dim)
        self.layers = nn.ModuleList(
            CSPLayer(hidden_dim, self.distance_embedding.dim) for _ in range(num_layers)
        )
        self.cond_projections = nn.ModuleList(
            nn.Linear(time_dim, hidden_dim) for _ in range(num_layers)
        )
        for projection in self.cond_projections:  # start as "no per-layer conditioning"
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)
        self.final_layer_norm = nn.LayerNorm(hidden_dim)
        self.coord_out = nn.Linear(hidden_dim, 3, bias=False)
        self.lattice_out = nn.Linear(hidden_dim, 9, bias=False)
        self.type_out = nn.Linear(hidden_dim, MAX_ATOMIC_NUM)

    def forward(
        self,
        A_t: Tensor,
        F_t: Tensor,
        L_t: Tensor,
        t: Tensor,
        y: Tensor,
        cond_mask: Tensor,
        batch: Tensor,
        num_atoms: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Predict the noise of the lattice and the types and the coordinate score.

        Args:
            A_t: (N, 100) noisy one-hot atom types.
            F_t: (N, 3) noisy fractional coordinates in [0, 1).
            L_t: (B, 3, 3) noisy lattices, vectors as rows.
            t: (B,) long time steps 1..T.
            y: (B,) magnetic density in muB/A^3 (ignored where cond_mask is False).
            cond_mask: (B,) bool; False = null conditioning.
            batch: (N,) crystal index of each atom.
            num_atoms: (B,) atoms per crystal.

        Returns:
            eps_L_hat (B, 3, 3), score_F_hat (N, 3), eps_A_hat (N, 100).
        """
        num_crystals = num_atoms.shape[0]
        edges = all_pairs_edges(num_atoms)
        i, j = edges
        edge_dist = self.distance_embedding((F_t[j] - F_t[i]) % 1.0)
        gram = (L_t @ L_t.transpose(-1, -2)).reshape(num_crystals, 9)
        edge_gram = gram[batch[i]]

        cond = self.property_embedding(y, cond_mask)  # (B, time_dim)
        time_features = self.time_embedding(t) + cond
        h = torch.cat([self.node_embedding(A_t), time_features[batch]], dim=1)
        h = self.atom_latent_emb(h)
        for layer, projection in zip(self.layers, self.cond_projections, strict=True):
            h = h + projection(cond)[batch]
            h = layer(h, edges, edge_gram, edge_dist)
        h = self.final_layer_norm(h)

        score_F = self.coord_out(h)
        M = self.lattice_out(mean_pool(h, batch, num_crystals)).view(-1, 3, 3)
        eps_L = M @ L_t
        eps_A = self.type_out(h)
        return eps_L, score_F, eps_A
