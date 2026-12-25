import pytest
import torch

from diffcsp_lite.batching import (
    all_pairs_edges,
    batch_index,
    crystal_offsets,
    mean_pool,
    scatter_mean,
)


def brute_force_edges(num_atoms: list[int]) -> list[tuple[int, int]]:
    edges = []
    start = 0
    for n in num_atoms:
        for i in range(start, start + n):
            for j in range(start, start + n):
                edges.append((i, j))
        start += n
    return edges


def test_batch_index_and_offsets():
    num_atoms = torch.tensor([2, 3, 1])
    assert batch_index(num_atoms).tolist() == [0, 0, 1, 1, 1, 2]
    assert crystal_offsets(num_atoms).tolist() == [0, 2, 5]


def test_edges_small_example():
    edge_index = all_pairs_edges(torch.tensor([2, 3]))
    assert edge_index.tolist() == [
        [0, 0, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        [0, 1, 0, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4],
    ]


def test_single_atom_crystal_has_its_self_pair():
    # The lattice reaches the model only through edges, so a one-atom crystal needs (i, i).
    edge_index = all_pairs_edges(torch.tensor([1, 2, 1]))
    assert edge_index.tolist() == [[0, 1, 1, 2, 2, 3], [0, 1, 2, 1, 2, 3]]


def test_edges_match_original_dense_to_sparse():
    # The original builds edges as the nonzero entries, row-major, of a block-diagonal matrix of
    # ones (torch_geometric's dense_to_sparse); torch.nonzero gives the same order.
    num_atoms = torch.tensor([3, 1, 2])
    block = torch.block_diag(*[torch.ones(n, n) for n in num_atoms.tolist()])
    assert torch.equal(all_pairs_edges(num_atoms), block.nonzero().T)


@pytest.mark.parametrize("seed", range(5))
def test_edges_match_brute_force(seed):
    g = torch.Generator().manual_seed(seed)
    num_atoms = torch.randint(0, 8, (6,), generator=g)
    num_atoms[0] = 1  # always include a single-atom crystal
    edge_index = all_pairs_edges(num_atoms)

    expected = brute_force_edges(num_atoms.tolist())
    assert edge_index.dtype == torch.long
    assert edge_index.shape == (2, int((num_atoms * num_atoms).sum()))
    assert [tuple(e) for e in edge_index.T.tolist()] == expected


def test_edges_properties():
    num_atoms = torch.tensor([4, 1, 0, 3])
    edge_index = all_pairs_edges(num_atoms)
    batch = batch_index(num_atoms)
    i, j = edge_index
    assert int((i == j).sum()) == int(num_atoms.sum())  # one self-pair per atom
    assert (batch[i] == batch[j]).all()
    pairs = set(map(tuple, edge_index.T.tolist()))
    assert all((b, a) in pairs for a, b in pairs)


def test_edges_empty_batch():
    edge_index = all_pairs_edges(torch.zeros(0, dtype=torch.long))
    assert edge_index.shape == (2, 0)
    assert edge_index.dtype == torch.long


@pytest.mark.parametrize("feature_shape", [(), (5,), (3,)])
def test_mean_pool_matches_loop(feature_shape):
    num_atoms = torch.tensor([2, 3, 1])
    batch = batch_index(num_atoms)
    x = torch.randn(int(num_atoms.sum()), *feature_shape)
    pooled = mean_pool(x, batch, len(num_atoms))

    assert pooled.shape == (len(num_atoms), *feature_shape)
    for b in range(len(num_atoms)):
        torch.testing.assert_close(pooled[b], x[batch == b].mean(dim=0))


def test_mean_pool_empty_crystal_is_zero():
    num_atoms = torch.tensor([2, 0, 3])
    batch = batch_index(num_atoms)
    x = torch.randn(5, 4)
    pooled = mean_pool(x, batch, 3)
    assert torch.equal(pooled[1], torch.zeros(4))
    assert torch.isfinite(pooled).all()


def test_mean_pool_invariant_to_atom_order_within_crystal():
    num_atoms = torch.tensor([3, 4])
    batch = batch_index(num_atoms)
    x = torch.randn(7, 6)
    perm = torch.cat([torch.randperm(3), 3 + torch.randperm(4)])
    torch.testing.assert_close(mean_pool(x[perm], batch, 2), mean_pool(x, batch, 2))


def test_mean_pool_gradient():
    num_atoms = torch.tensor([2, 3])
    batch = batch_index(num_atoms)
    x = torch.randn(5, 2, requires_grad=True)
    mean_pool(x, batch, 2).sum().backward()
    expected = torch.tensor([0.5, 0.5, 1 / 3, 1 / 3, 1 / 3]).unsqueeze(1).expand(5, 2)
    torch.testing.assert_close(x.grad, expected)


def test_scatter_mean_edges_to_atoms():
    num_atoms = torch.tensor([3, 2])
    edge_index = all_pairs_edges(num_atoms)
    messages = torch.randn(edge_index.shape[1], 4)
    out = scatter_mean(messages, edge_index[0], 5)
    for a in range(5):
        torch.testing.assert_close(out[a], messages[edge_index[0] == a].mean(dim=0))
