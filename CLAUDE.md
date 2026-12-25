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
- **Conditioning property:** magnetic density in muB/A^3 (Materials Project field
  `total_magnetization_normalized_vol`); a missing label means the null token.

## Testing rules
- Every module gets tests. Fast tests (< 1 s each) run on CPU in CI; mark anything slower
  `@pytest.mark.slow`.
- CI uses only `tests/fixtures/` (a few dozen structures checked into git), never full datasets.
- Symmetry tests are required for the model: rotation (L -> L R^T), atom permutation, and
  translation of F mod 1.
- Overfitting test before any GPU spend: train on 8 structures until loss ~ 0 and the
  sampler reproduces them.

## Milestones (work on one at a time; stop and report when it is done)
Done: Scaffold (package layout, `batching.py`, CI) and Data (mp_20 / perov_5 download,
preprocessing, `.pt` cache, round-trip test, histograms) — the old Milestones 0-1.

A. **Data and metrics:** magnetic-density labels, augmented training set, metric code,
   CHGNet check.
   - A1. **Labels and augmentation set:** fetch the magnetic density of every MP-20 crystal
     from the Materials Project, and fetch extra magnetic crystals to add to training.
     Stop and report.
     Decided: MP's current data is trusted over MP-20. MP-20 acts only as a filter on MP
     (which material_ids, in which split). `data/mp_20_mp/{train,val,test}.csv`
     (scripts/build_mp20_mp.py) has MP-20's columns filled from MP, plus
     total_magnetization, total_magnetization_normalized_vol, spacegroup.symbol and
     structure_run_type. Dropped: IDs MP no longer serves, structures with > 20 atoms, and
     duplicates (StructureMatcher, project tolerances, within a reduced formula, across all
     splits; one crystal kept per group, from test, else val, else train).
   - A2. **Dataset:** split the augmentation set 60/20/20 and add the parts to
     `mp_20_mp` train, val and test, so all three splits have the same share of magnetic
     crystals (no separate mag_val split; "val with density >= 0.05" serves that purpose).
     Check for duplicates and cross-split matches as above. Then pass the magnetic density
     through to each batch.
   - A3. **Metrics:** copy DiffCSP's match rate, RMSE, validity and coverage
     definitions (its `scripts/compute_metrics.py`) into `eval.py`.
     Decided: matminer is a dependency (coverage fingerprints only; it needs pandas<3, so
     pandas is 2.3.3). The metrics, with worked examples and our deviations from DiffCSP,
     are explained in `docs/evaluation_metrics.txt`.
   - A4. **CHGNet check:** relax one structure with CHGNet and print its magnetic density.
B1. **Diffusion components** (torus score, lattice DDPM, one-hot atom-type diffusion) and
    CSPNet with a property embedding plus a learned null embedding, added to the time
    embedding.
B2. **Training loop** with label dropout (p=0.15), EMA, bf16, resumable checkpoints; guided
    sampler for classifier-free guidance (eps = eps_null + w*(eps_cond - eps_null), applied
    to lattice, coordinate and atom-type outputs; cond and null evaluated as one doubled
    batch).
C. **Evaluation:** unconditional (w=0) metrics vs the DiffCSP paper; guidance sweep over
   w and target magnetic density, scored after CHGNet relaxation; comparison with MatterGen
   dft_mag_density.
