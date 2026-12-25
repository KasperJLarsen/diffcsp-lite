# B1: diffusion components and CSPNet — constants and decisions

Source of every constant: github.com/jiaor17/DiffCSP (main branch), read 26 Dec 2026:
`diffcsp/pl_modules/diffusion_w_type.py`, `cspnet.py`, `diff_utils.py`,
`conf/model/{diffusion_w_type,decoder/cspnet,beta_scheduler/cosine,sigma_scheduler/wrapped}.yaml`,
`conf/{optim,train}/default.yaml`, `conf/data/mp_20.yaml`, `scripts/eval_utils.py` (step_lr).
Code: `src/diffcsp_lite/diffusion.py`, `src/diffcsp_lite/model.py`; tests: `tests/test_diffusion.py`,
`tests/test_model.py`.

## Constants taken from the original

Diffusion (`diffusion.py`):
- T = 1000 time steps; t drawn uniformly from 1..T, one per crystal; index 0 is padding.
- Cosine beta schedule: s = 0.008, betas clipped to [0.0001, 0.9999]; betas[0] = 0 prepended;
  alphas_cumprod = cumprod(1 - betas) of the clipped betas, so alphas_cumprod[0] = 1.
- Posterior standard deviation: sigmas[t] = sqrt(beta_t (1 - abar_{t-1}) / (1 - abar_t)),
  sigmas[0] = 0.
- Coordinate noise: geometric from sigma_begin = 0.005 to sigma_end = 0.5 over T (exp of a
  linspace of logs); sigmas[0] = 0, sigmas_norm[0] = 1.
- Wrapped normal on the torus: period 1, terms k = -10..10.
- sigma_norm(t) = E[score(x; sigma_t)^2], Monte Carlo with 10,000 samples x = sigma_t * randn,
  wrapped mod 1.
- Atom types: one-hot over MAX_ATOMIC_NUM = 100, index Z - 1, noised like the lattice with the
  same abar_t.
- Forward noising: L_t = sqrt(abar_t) L_0 + sqrt(1 - abar_t) eps_L;
  A_t = sqrt(abar_t) A_0 + sqrt(1 - abar_t) eps_A; F_t = (F_0 + sigma_t eps_F) mod 1.
- Loss: cost_lattice 1, cost_coord 1, cost_type 20; each term is torch's mean MSE (lattice over
  B x 9 values, coordinates over N x 3, types over N x 100).

CSPNet (`model.py`):
- Time embedding: sinusoidal, dimension 256, frequencies exp(-k ln(10000) / 127) for
  k = 0..127, output [sin, cos]; applied to the integer t (not t / T).
- hidden 512, 6 layers, SiLU, LayerNorm on, Gram matrix L L^T on each edge (9 values),
  fully connected edges, mean aggregation.
- Node input: Linear(100 -> 512) on the noisy A_t, concatenated with the 256 time features,
  then Linear(768 -> 512), no activation.
- Distance embedding: frequencies 2 pi k for k = 0..127, applied to (f_j - f_i) mod 1 on each
  axis; output [sin (3 x 128), cos (3 x 128)] = 768 values.
- Layer: LayerNorm on the node input; edge MLP Linear(2*512 + 9 + 768 -> 512), SiLU,
  Linear(512 -> 512), SiLU; mean over the edges of atom i; node MLP Linear(1024 -> 512), SiLU,
  Linear(512 -> 512), SiLU; output = input + node MLP output (the residual bypasses the
  LayerNorm).
- Final LayerNorm before the heads. Heads: coordinates Linear(512 -> 3, no bias); lattice:
  mean over the atoms of each crystal, Linear(512 -> 9, no bias), reshaped to M (3, 3), output
  M @ L_t; types Linear(512 -> 100, with bias).

For B2 (read now, used later):
- Batch size 256 (train), 128 (validation and test).
- Gradient clipping by value at 0.5. max_epochs 1000.
- Adam lr 1e-3, betas (0.9, 0.999), eps 1e-8, no weight decay; ReduceLROnPlateau factor 0.6,
  patience 30, min_lr 1e-4.
- Sampling step_lr for mp_20 generation 5e-6 (the sample() default is 1e-5); the corrector step
  size is step_lr * (sigma_t / sigma_begin)^2.

## Where the original differs from our spec (we follow the original)

- **Score sign.** The original's `d_log_p_wrapped_normal` returns MINUS the derivative of
  log p_wn. The coordinate target is that divided by sqrt(sigma_norm), and the sampler subtracts
  the prediction. We implement `wrapped_normal_score` as the true derivative (it passes the
  finite-difference test and is odd) and set the target to -score / sqrt(sigma_norm), so the
  network learns exactly the original's target. B2's sampler must subtract, as the original.
- **Self-pairs.** The original's fully connected graph includes (i, i) edges. Decided 26 Dec:
  include them (`batching.all_pairs_edges`); otherwise one-atom crystals (33 in mp_20_mp train)
  get no edges and the network never sees their lattice.
- **Frequency 0 in the distance embedding.** k starts at 0, so 3 of the 768 values are always
  sin 0 = 0 and 3 are always cos 0 = 1. The spec just says 128 frequencies. Copied as is.
- **Lattice matrix.** The original rebuilds L from lengths and angles
  (`lattice_params_to_matrix_torch`), with pymatgen's `Lattice.from_parameters` formula, which
  our data.py already uses; so our stored L is the same matrix. A test checks this on the
  fixture.
- **Final LayerNorm and head biases.** Not in the spec; copied from the original.

## Deviations (numerics only, same mathematics)

- The wrapped-normal score is computed with log-sum-exp in float64. The original's float32
  ratio of sums gives 0/0 when sigma is small and x is far from 0.
- The schedules are computed in float64 and stored as float32 (the original computes in
  float32).
- The sigma_norm Monte Carlo is seeded (the original's is not) and stored as a buffer.

## Our additions (spec, not in the original)

- **Conditioning.** y = magnetic density / 0.25. 64 Gaussian radial basis functions, centres
  linspace(0, 1, 64), width 1/64: exp(-(y - c)^2 / (2 w^2)). MLP Linear(64 -> 256), SiLU,
  Linear(256 -> 256). A learned null vector (256, initialised to zero) replaces it where
  cond_mask is False. The result is added to the time embedding. In addition, each layer adds
  Linear_l(256 -> 512)(c)[batch] to its node features at the layer input, where c is the
  conditioning vector (not the time embedding) and Linear_l is initialised to zero.
- **task = "csp".** Types are fed as clean one-hot vectors; no type noise and no type loss.
- **Batch changes** (y, has_y and source in `collate_crystals`) are left to B2, where training
  first needs them.

## Done when

Finite-difference check of the torus score and the symmetry tests pass (rotation L -> L R^T,
atom permutation, translation of F mod 1, a mixed batch, and y-independence with cond_mask all
False). Then commit "B1: diffusion components and CSPNet".
