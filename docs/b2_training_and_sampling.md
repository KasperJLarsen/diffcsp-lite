# B2: training loop and guided sampler — decisions and checks

Code: `src/diffcsp_lite/train.py`, `src/diffcsp_lite/sample.py`, `scripts/generate.py`,
`collate_crystals` in `src/diffcsp_lite/data.py`; configs `configs/train/perov_5_smoke.yaml`
and `configs/train/mp_20_mp_cfg.yaml`. Tests: `tests/test_train.py`, `tests/test_sample.py`,
`tests/test_overfit.py` (slow), new cases in `tests/test_data.py`.

## Taken from DiffCSP (conf/optim, conf/train, conf/data/mp_20.yaml, conf/logging)

- Adam lr 1e-3, betas (0.9, 0.999), eps 1e-8, no weight decay.
- ReduceLROnPlateau on the validation loss: factor 0.6, patience 30 epochs, min_lr 1e-4.
- Batch size 256 (train), 128 (validation). Gradient clipping by value at 0.5.
- max_epochs 1000. Validation every 5 epochs (`val_check_interval: 5`). Seed 42.
- A step whose loss is not finite is skipped (DiffCSP's training_step returns None).
- Sampler: DiffCSP's predictor-corrector, copied term by term; step_lr 5e-6 for mp_20
  generation (`recommand_step_lr['gen']['mp_20']`). The coordinate output is subtracted
  (DiffCSP's sign convention, see docs/b1_diffusion_and_cspnet.md).

## Ours (spec) and implementation choices

- **Labels.** `collate_crystals(records, prop)` adds `y` (B,) float32 (NaN where missing),
  `has_y` (B,) bool and `source` (list). Label dropout: `cond_mask = has_y & (rand > 0.15)`.
- **EMA** with decay 0.999; validation, `best.pt` selection and sampling use the EMA weights.
  Consequence: early in a run the validation loss is far above the training loss (the EMA still
  remembers the initial weights; it averages over roughly the last 1,000 steps).
- **Validation** uses fixed noise (the same seed at every validation), so successive values are
  comparable. Reported: `val_loss` (labels on where present) and `val_tail_loss` (val crystals
  with density >= 0.05 muB/A^3, labels on; 1,083 crystals in mp_20_mp).
- **LR scheduler** is stepped every epoch with the latest validation loss (between validations
  the previous value is reused), which is how PyTorch Lightning behaves when validation runs
  every 5 epochs and the monitored metric persists. So "patience 30" counts epochs.
- **bf16** autocast around the CSPNet forward on CUDA only; noising, schedules, score and loss
  in float32. On CPU the model runs in float32.
- **Checkpoints** in `checkpoints/<run>/`: `last.pt` every 30 min, at each epoch end and when
  stopping, written atomically; `best.pt` when the validation loss improves. Contents: model,
  EMA, optimizer, scheduler, epoch, position in the epoch, step, RNG states (python, numpy,
  torch, cuda, and the training-noise generator), config, p(N), y scale, wandb run id. About
  210 MB each.
- **Exact resume.** The crystal order of epoch e is a permutation seeded by (seed, e), and all
  training noise comes from one generator saved in the checkpoint, so a resumed run uses
  exactly the batches and noise it would have used. Losses agree to float rounding: CPU
  scatter-adds are multi-threaded, so even two fresh runs differ in the last digits.
- **Stopping**: max_epochs, max_hours (wall time of this invocation) or max_steps, whichever
  comes first; always with a final `last.pt`.
- **wandb**: online if logged in (WANDB_API_KEY or a netrc entry), otherwise offline under
  `checkpoints/<run>/wandb/` (upload later with `wandb sync`). Resuming continues the same run.
- **DataLoader workers**: from the config on Linux; always 0 on Windows (spawned workers
  re-import everything and receive the whole dataset, which stalled a local run).
- **Guidance**: for w > 0 every network call runs [conditioned; null] as one doubled batch and
  combines o = o_null + w (o_cond - o_null) for eps_L, the coordinate output and eps_A; w = 0
  runs the null pass only.

## Checks run locally (26 Dec 2026, laptop CPU)

- Fast tests: 137 passed (resume, label dropout, checkpoint contents, sampler w = 0 / w = 1
  equivalences, collate labels).
- perov_5 smoke (2 min): training loss 20.0 -> 2.6; wandb offline logs; last.pt and best.pt
  written; `--resume` continued from epoch 1 step 80 under the same wandb run id.
- mp_20_mp main config: a full 256-crystal step takes 5-6 s on the laptop CPU; every crystal is
  labelled; 1,083 tail crystals in validation.
- generate.py from the smoke checkpoint, w = 0 and w = 2: samples.pt and CIFs written. (The
  lattices are absurd after 100 training steps, as expected: near t = T the reverse step
  multiplies L by up to 100, which only a trained network cancels.)
- Overfitting probe, 8 smallest fixture crystals, full-size model, labels on: 8,000 steps ->
  6/32 samples match a training crystal; 20,000 steps (19-25 min) -> 31/32, all 8 crystals
  regenerated, including the one-atom Co cell.

## Before the full RunPod run

1. Copy `data/mp_20_mp/*.csv` (or the `.pt` caches) to the pod; `data/` is not in git.
2. `uv sync --extra gpu`; `wandb login` (or set WANDB_API_KEY).
3. A 5-10 minute run of `mp_20_mp_cfg.yaml` with `--max-hours 0.15`: check seconds per epoch
   (does 1,000 epochs fit in max_hours = 96?), GPU memory at batch 256, bf16 on, wandb online.
4. Then the full run; after an interruption, the same command with `--resume`.
