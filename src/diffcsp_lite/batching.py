"""Ragged batches of crystals without torch-geometric.

Atoms of all crystals in a batch are concatenated into one tensor of length ``N_total``.
``num_atoms`` (B,) gives the atom count of each crystal and ``batch`` (N_total,) gives the
crystal index of each atom. Graphs are fully connected within a crystal: every ordered pair
``(i, j)`` with ``i != j``.
"""

from __future__ import annotations

import torch
from torch import Tensor


def batch_index(num_atoms: Tensor) -> Tensor:
    """Crystal index of every atom.

    Args:
        num_atoms: (B,) long, atoms per crystal.

    Returns:
        (N_total,) long, where ``N_total = num_atoms.sum()``.
    """
    num_atoms = num_atoms.long()
    crystals = torch.arange(num_atoms.numel(), device=num_atoms.device)
    return torch.repeat_interleave(crystals, num_atoms)


def crystal_offsets(num_atoms: Tensor) -> Tensor:
    """Index of the first atom of each crystal in the concatenated atom tensor.

    Args:
        num_atoms: (B,) long, atoms per crystal.

    Returns:
        (B,) long, the exclusive cumulative sum of ``num_atoms``.
    """
    num_atoms = num_atoms.long()
    return torch.cumsum(num_atoms, dim=0) - num_atoms


def all_pairs_edges(num_atoms: Tensor) -> Tensor:
    """All ordered atom pairs ``(i, j)``, ``i != j``, within each crystal.

    Edges are grouped by ``i`` in increasing order, with ``j`` increasing within each group.
    ``edge_index[0]`` holds ``i``, the atom that receives the message when edge features are
    aggregated (as in the original CSPNet); ``edge_index[1]`` holds ``j``.

    Self-pairs ``(i, i)`` are deliberately excluded, unlike the original CSPNet, whose fully
    connected graph includes them. A single-atom crystal therefore has no pairs; if the lattice
    enters the model only through pair messages, as in the original, that crystal's lattice is
    never seen by the model.

    Args:
        num_atoms: (B,) long, atoms per crystal.

    Returns:
        edge_index: (2, E) long, with ``E = sum(n * (n - 1))`` over crystals.
    """
    num_atoms = num_atoms.long()
    device = num_atoms.device
    batch = batch_index(num_atoms)  # (N,)
    n_total = batch.numel()

    # Each atom i is paired with every atom of its own crystal (including itself).
    pairs_per_atom = num_atoms[batch]  # (N,)
    src = torch.repeat_interleave(torch.arange(n_total, device=device), pairs_per_atom)  # (P,)

    # Position of each pair inside its atom's block gives the local index of j.
    block_start = torch.cumsum(pairs_per_atom, dim=0) - pairs_per_atom  # (N,)
    local_j = torch.arange(src.numel(), device=device) - block_start[src]  # (P,)
    dst = crystal_offsets(num_atoms)[batch[src]] + local_j  # (P,)

    keep = src != dst
    return torch.stack([src[keep], dst[keep]], dim=0)


def scatter_mean(src: Tensor, index: Tensor, dim_size: int) -> Tensor:
    """Mean of the rows of ``src`` that share an index.

    Args:
        src: (M, ...) values to average.
        index: (M,) long, the output row of each input row, in ``[0, dim_size)``.
        dim_size: number of output rows.

    Returns:
        (dim_size, ...) with the dtype and device of ``src``. Rows that receive no input are 0.
    """
    out = src.new_zeros((dim_size, *src.shape[1:]))
    out.index_add_(0, index, src)
    counts = torch.bincount(index, minlength=dim_size).clamp_(min=1)
    return out / counts.to(src.dtype).view(-1, *([1] * (src.dim() - 1)))


def mean_pool(x: Tensor, batch: Tensor, num_crystals: int) -> Tensor:
    """Average per-atom features over the atoms of each crystal.

    Args:
        x: (N_total, ...) per-atom features.
        batch: (N_total,) long, crystal index of each atom.
        num_crystals: B, the number of crystals.

    Returns:
        (B, ...) per-crystal means. A crystal with no atoms gives 0.
    """
    return scatter_mean(x, batch, num_crystals)
