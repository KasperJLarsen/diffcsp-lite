# diffcsp-lite

A clean, tested reimplementation of DiffCSP (Jiao et al., NeurIPS 2023, arXiv:2309.04475)
in modern PyTorch, followed by one extension: generation conditioned on magnetic density,
with classifier-free guidance. The original code (github.com/jiaor17/DiffCSP, MIT) is a
reference for conventions and hyperparameters, not a base to fork: write our own code and
credit the original in the README.

## Commands
- Install (laptop/CI): `uv sync --extra cpu`   ·   GPU pod: `uv sync --extra gpu`
- Always `uv run --extra cpu ...` on the laptop (`--extra gpu` on the pod): a plain `uv run`
  re-syncs the environment without the extra and swaps the CPU torch build for PyPI's.
- Tests: `uv run --extra cpu pytest` (fast tests only) · `uv run --extra cpu pytest -m slow`
  (short training runs)
- Lint/format: `uv run --extra cpu ruff check --fix . && uv run --extra cpu ruff format .`
- Scripts: `uv run --extra cpu python scripts/<name>.py`
- Add a dependency: `uv add <pkg>` (ask the user first). Never use pip.

## Layout
```
src/diffcsp_lite/
  batching.py    # ragged batches without torch-geometric
  data.py        # CIF -> tensors, caching, Dataset/collate
  diffusion.py   # lattice DDPM, wrapped-normal torus score, schedules
  model.py       # CSPNet denoiser
  sample.py      # predictor-corrector sampler
  eval.py        # match rate / RMSE, validity, Wasserstein distances, coverage
  comp_scaler.py # composition-fingerprint scaling constants (copied from DiffCSP)
  train.py       # training loop, EMA, checkpoint/resume
scripts/
  download_data.py          # DiffCSP's mp_20 / perov_5 CSVs -> data/<dataset>/
  preprocess_data.py        # CSV -> data/<dataset>/<split>.pt
  data_stats.py             # histograms -> docs/figures/
  fetch_magnetism.py        # MP magnetic labels for every MP-20 ID -> data/raw/
  fetch_mp20_structures.py  # current MP structure for every MP-20 ID -> data/raw/
  build_mp20_mp.py          # data/mp_20_mp/{train,val,test}.csv from the two above
  fetch_augmentation.py     # extra magnetic MP crystals, split 60/20/20 into mp_20_mp
  chgnet_check.py           # CHGNet magnetic density vs MP labels (Block A4)
configs/         # YAML configs, one per experiment
data/            # gitignored; tests use tests/fixtures/ only
  mp_20/, perov_5/  # DiffCSP's datasets
  mp_20_mp/         # ours: MP-20 IDs and splits with current MP data + magnetic crystals
  raw/              # Materials Project downloads and caches
docs/            # evaluation_metrics.txt (what each metric means), figures/
tests/
```

## Conventions (do not change these without asking)
- **Lattice:** `L` has shape (B, 3, 3) with lattice vectors as ROWS. Cartesian = `F @ L`.
  A rotation R acts as `L -> L @ R.T`; the Gram matrix `L @ L.T` is invariant.
- **Fractional coordinates:** `F` has shape (N_total, 3), values in [0, 1), wrapped with `% 1.0`
  after every update.
- **Atom types:** integer atomic numbers `Z` of shape (N_total,), dtype long.
- **Batching:** concatenate atoms across crystals; `batch` (N_total,) gives each atom's crystal
  index and `num_atoms` (B,) gives atom counts. Edges are all ordered pairs (i, j) within a
  crystal, including i = j as in DiffCSP (the lattice reaches CSPNet only through edges, so a
  one-atom crystal needs its self-pair), built with `torch.repeat_interleave`. Use `torch.Tensor.index_add_` / `scatter_reduce`
  for pooling. No torch-geometric or torch-scatter.
- Reproduce DiffCSP's data preprocessing (Niggli reduction, lattice convention) exactly:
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
preprocessing, `.pt` cache, round-trip test, histograms) — the old Milestones 0-1 — and
A (Data and metrics).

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
     Result (scripts/chgnet_check.py, 3 crystals per MP ordering): CHGNet predicts only the
     magnitudes of the atomic moments, so sum |m_i| / V agrees with MP for non-magnetic and
     ferromagnetic crystals but gives ~0.06 muB/A^3 for antiferromagnets whose true value is 0.
Deadline: the main GPU run must start by 29 Dec 2026 and the project ends 8 Jan 2027.
B1+B2 are the critical path: keep to this spec, don't add features, and ask rather than
redesign. Full spec in "Spec for B1/B2" below.
B1. **Diffusion components** (torus score, lattice DDPM, one-hot atom-type diffusion) and
    CSPNet with a property embedding plus a learned null embedding, added to the time
    embedding. Done when: finite-difference check of the torus score and the symmetry tests pass.
B2. **Training loop** with label dropout (p=0.15), EMA, bf16, resumable checkpoints; guided
    sampler for classifier-free guidance (eps = eps_null + w*(eps_cond - eps_null), applied
    to lattice, coordinate and atom-type outputs; cond and null evaluated as one doubled
    batch). Done when: the CFG and resume tests pass and the 8-structure overfitting test
    passes on CPU, with labels and with null labels.
C. **Evaluation:** unconditional (w=0) metrics vs the DiffCSP paper; guidance sweep over
   w and target magnetic density, scored after CHGNet relaxation; comparison with MatterGen
   dft_mag_density.
   Caution: CHGNet's sum |m_i| / V overestimates antiferro- and ferrimagnets (see A4), so
   guided samples could score well by being antiferromagnetic. Decide how to handle this
   before trusting the sweep (e.g. treat CHGNet as an upper bound, or check top candidates
   with DFT).
   Caution: mp_20_mp test includes augmentation rows (source = aug, ~1.6%) and refreshed MP
   structures, so for the comparison with the DiffCSP paper use only source == mp20 rows and
   call it approximate.

## Data facts for B/C (measured 25 Dec on mp_20_mp)
- train 25,013 crystals (24,598 mp20 + 415 aug); test 8,757. No missing labels.
- Magnetic density >= 0.05 / 0.10 / 0.15 muB/A^3 in train: 12.3% / 4.0% / 0.7%
  (mp20 rows only: 10.8% / 3.6% / 0.7%). These are the base rates for guided hit rates in C.
- structure_run_type in train: r2SCAN 58%, GGA 32%, GGA+U 10%, SCAN 0.7%. The labels therefore
  mix functionals; GGA+U crystals (oxides, fluorides) carry most of the magnetic tail
  (median 0.041 vs 0.000). Open question for the user before C: report results per run type,
  or restrict the label to GGA/GGA+U. Does not affect B1/B2.

## Spec for B1/B2
Mirror the original DiffCSP ab initio model (`model=diffusion_w_type`); read its
`diffcsp/pl_modules/diffusion_w_type.py`, `cspnet.py`, `diff_utils.py` and the configs in
`conf/` (github.com/jiaor17/DiffCSP) and copy equations, signs and constants exactly. Where
this spec and the original differ, follow the original and tell the user. Values below come
from the original's mp_20 configs; confirm each one.

**Representation.** L (B,3,3) rows = lattice vectors, in Angstrom, not normalised. F (N,3) in
[0,1). Atom types as one-hot vectors A (N,100), index = Z-1 (MAX_ATOMIC_NUM = 100); final
types = argmax + 1. Atom count per crystal is not diffused: sample it from the empirical
p(N) of the training set (stored in the checkpoint).

**diffusion.py**
- BetaScheduler: T = 1000, cosine schedule, with the original's clipping and the original's
  index convention (t in 1..T, padded index 0). Gives alphas, alphas_cumprod, posterior sigmas.
- SigmaScheduler: sigma_begin = 0.005, sigma_end = 0.5, geometric over T; sigma_norm(t) =
  E|grad log p_wn(sigma_t * eps; sigma_t)|^2, precomputed by Monte Carlo as in the original.
- Wrapped normal on the torus: p_wn(x; s) ∝ sum_{k=-N..N} exp(-(x+k)^2 / (2 s^2)) with the
  original's N; score in float32/float64 (never bf16). Tests: matches a finite-difference
  derivative of log p_wn; is periodic in x; is odd in x.
- Forward noising, one t ~ U{1..T} per crystal:
  L_t = sqrt(abar_t) L_0 + sqrt(1-abar_t) eps_L;  A_t = sqrt(abar_t) A_0 + sqrt(1-abar_t) eps_A;
  F_t = (F_0 + sigma_t eps_F) mod 1.
- Targets and loss: eps_L, eps_A; for F, the original's normalised wrapped-normal score target
  (score / sqrt(sigma_norm_t)) — copy its sign convention.
  loss = cost_lattice*MSE_L + cost_coord*MSE_F + cost_type*MSE_A, with costs 1, 1, 20.

**model.py — CSPNet** (copy the original's layer structure, including where LayerNorm sits and
how fractional differences are embedded)
- hidden 512, 6 layers, SiLU, LayerNorm on; edges = all ordered pairs within a crystal
  (fc); edge input = [h_i, h_j, flattened Gram matrix L L^T (9 values, "ip"),
  sinusoidal embedding of f_j - f_i with 128 frequencies]; mean aggregation; residual updates.
- Node input: Linear(100 -> hidden) on the noisy one-hot A_t, concatenated with the time
  embedding (sinusoidal, time_dim 256), then a Linear, as in the original.
- Heads: coordinate score Linear(hidden -> 3) per atom; type noise Linear(hidden -> 100) per
  atom; lattice: mean-pool per crystal -> Linear(hidden -> 9) -> M (B,3,3), eps_L_hat = M @ L
  (rows convention, so L -> L R^T gives eps_L_hat -> eps_L_hat R^T).
- Conditioning (ours): y = magnetic density / 0.25, so y lies in about [0,1]. Embed with 64
  Gaussian radial basis functions on [0,1] (width 1/64), then MLP -> time_dim. A learned null
  vector (time_dim) replaces it where cond_mask is False. The result is added to the time
  embedding. In addition, each CSPNet layer adds Linear_l(c)[batch] to its node features, with
  Linear_l initialised to zero.
- Signature: model(A_t, F_t, L_t, t, y, cond_mask, batch, num_atoms)
  -> (eps_L_hat (B,3,3), score_F_hat (N,3), eps_A_hat (N,100)).
  cond_mask (B,) bool; False = use the null embedding (y ignored).
- Tests: rotation (L -> L R^T: F and A outputs unchanged, lattice output rotates), atom
  permutation, translation of F mod 1, a mixed batch of crystals of different sizes,
  and: with cond_mask all False the outputs do not depend on y.
- `task` option "csp" (types fixed: no type noise or type loss, types fed as clean one-hot)
  costs almost nothing and allows the optional CSP run; implement it, but no extra tests.

**Batches.** Add to `collate_crystals` an explicit `y` (B,) float32 (the config's `prop`,
NaN where missing) and `has_y` (B,) bool, and pass `source` through as a list. Today `props`
silently drops a column from the whole batch if any record lacks it.

**train.py**
- Config YAMLs in configs/train/: `perov_5_smoke.yaml` (no labels: all null) and
  `mp_20_mp_cfg.yaml` (main run).
- cond_mask = has_y & (rand(B) > 0.15).
- Adam lr 1e-3, betas (0.9, 0.999), no weight decay; ReduceLROnPlateau on val loss, factor
  0.6, patience 30 epochs, min_lr 1e-4. Batch size and gradient clipping: take from the
  original's conf (report the values). EMA decay 0.999; sample and checkpoint with the EMA
  weights.
- bf16 autocast for the CSPNet forward only; noising, schedules, score and loss in float32.
- Limits: max_epochs (original's value, ~1000) and max_hours; stop cleanly at whichever comes
  first.
- Checkpoints in `checkpoints/<run>/`: `last.pt` every 30 min and at each epoch end, written
  atomically (temp file, then rename), and `best.pt` by val loss. Contents: model, EMA,
  optimizer, LR scheduler, epoch, step, RNG states (python, numpy, torch, cuda), config,
  p(N) and the y scale. `--resume` continues from last.pt.
- Logging to wandb (offline mode if not logged in): each loss term, lr, grad norm, val loss,
  and val loss on the val crystals with y >= 0.05 with labels on (the magnetic tail).
- DataLoader num_workers from config (0 on Windows); seed_everything at start.

**sample.py**
- Start: N ~ p(N); L_T ~ N(0,I); F_T ~ U[0,1); A_T ~ N(0,I).
- For t = T..1, the original's predictor-corrector exactly: corrector (Langevin on F, step size
  step_lr * (sigma_t / sigma_1)^2), then predictor (ancestral DDPM step for L and A,
  reverse step for F); F wrapped mod 1. step_lr: the original's mp_20 value for generation
  (report it).
- CFG: for w > 0, each step evaluates [cond; null] as one doubled batch and combines each output
  o = o_null + w * (o_cond - o_null) for eps_L, score_F and eps_A; w = 0 runs the null pass only.
- Output: a list of structures (Z, F, L, lengths, angles) plus the w and target y used;
  `scripts/generate.py --ckpt --n --w --target --batch_size --seed` writes them to a .pt file
  and CIFs.
- Tests: shapes; F in [0,1); types in 1..100; with w = 0 the result equals an unconditioned
  run with the same seed; with w = 1 it equals a conditional run.

**Overfitting test (slow, CPU).** 8 mp_20_mp fixture crystals: train until the loss plateaus
near zero, once with labels and once with all-null labels; generated samples at w = 0 should
match training crystals (StructureMatcher) at a clearly non-zero rate. Report the rate and
how long it took.

**Resume test (fast).** Train 3 steps, save, train 2 more; reload the 3-step checkpoint and
train 2 steps: the losses match.
