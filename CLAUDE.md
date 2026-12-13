# diffcsp-lite

A clean, tested reimplementation of DiffCSP (Jiao et al., NeurIPS 2023, arXiv:2309.04475)
in modern PyTorch, followed by one extension (flow matching on the torus, or
property-conditioned generation). The original code (github.com/jiaor17/DiffCSP, MIT) is a
reference for conventions and hyperparameters, not a base to fork: write our own code and
credit the original in the README.

## Commands
- Install (laptop/CI): `uv sync --extra cpu`   ·   GPU pod: `uv sync --extra gpu`
- Tests: `uv run pytest` (fast tests only) · `uv run pytest -m slow` (short training runs)
- Lint/format: `uv run ruff check --fix . && uv run ruff format .`
- Add a dependency: `uv add <pkg>` (ask the user first). Never use pip.

## Layout
```
src/diffcsp_lite/
  batching.py    # ragged batches without torch-geometric
  data.py        # CIF -> tensors, caching, Dataset/collate
  diffusion.py   # lattice DDPM, wrapped-normal torus score, schedules
  model.py       # CSPNet denoiser
  sample.py      # predictor-corrector sampler
  eval.py        # StructureMatcher match rate / RMSE, validity metrics
  train.py       # training loop, EMA, checkpoint/resume
configs/         # YAML configs, one per experiment
data/            # dataset CSVs (gitignored except a tiny fixture)
tests/
```

## Conventions (do not change these without asking)
- **Lattice:** `L` has shape (B, 3, 3) with lattice vectors as ROWS. Cartesian = `F @ L`.
  A rotation R acts as `L -> L @ R.T`; the Gram matrix `L @ L.T` is invariant.
- **Fractional coordinates:** `F` has shape (N_total, 3), values in [0, 1), wrapped with `% 1.0`
  after every update.
- **Atom types:** integer atomic numbers `Z` of shape (N_total,), dtype long.
- **Batching:** concatenate atoms across crystals; `batch` (N_total,) gives each atom's crystal
  index and `num_atoms` (B,) gives atom counts. Edges are all ordered pairs (i != j) within a
  crystal, built with `torch.repeat_interleave`. Use `torch.Tensor.index_add_` / `scatter_reduce`
  for pooling. No torch-geometric or torch-scatter.
- Reproduce the original's data preprocessing (Niggli reduction, lattice convention) exactly:
  a different convention silently changes the lattice distribution.
- Type hints on public functions; docstrings that give tensor shapes.
- Default dtype float32. Seed everything through one `seed_everything(seed)` helper.

## Testing rules
- Every module gets tests. Fast tests (< 1 s each) run on CPU in CI; mark anything slower
  `@pytest.mark.slow`.
- CI uses only `tests/fixtures/` (a few dozen structures checked into git), never full datasets.
- Symmetry tests are required for the model: rotation (L -> L R^T), atom permutation, and
  translation of F mod 1.
- Overfitting test before any GPU spend: train on 8 structures until loss ~ 0 and the
  sampler reproduces them.

## Milestones (work on one at a time; stop and report when its "done when" holds)
0. **Scaffold** — package layout, `batching.py` with tests, GitHub Actions running
   `uv sync --extra cpu && uv run pytest` and ruff. *Done when:* CI is green.
1. **Data** — download the `mp_20` and `perov_5` CSVs (train/val/test, one CIF per row) from the
   original repo's `data/` folder; parse with pymatgen; cache tensors as `.pt`.
   *Done when:* round-trip test (tensors -> Structure -> StructureMatcher matches original)
   passes, and histograms of atom counts, lattice lengths and angles are saved.
2. **Evaluation harness** — match rate / RMSE with
   `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)` (confirm against the original's
   `compute_metrics.py`). *Done when:* it reproduces the original's numbers on structures
   sampled from their pretrained checkpoint.
3. **Model** — torus score (checked against finite differences), lattice DDPM (cosine, T=1000),
   CSPNet, training loop, predictor-corrector sampler. *Done when:* symmetry and overfitting
   tests pass.
4. **GPU training** on RunPod (perov_5, then mp_20). Resumable checkpoints, wandb logging.
5. **Ab initio generation** (atom-type diffusion) and stability metrics.
6. **Extension.**
