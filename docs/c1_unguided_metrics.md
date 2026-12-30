# C1: unguided generation (w = 0) against the DiffCSP paper

Checkpoint `checkpoints/mp_20_mp_cfg/best.pt` (epoch 1000, validation loss 0.998; EMA weights).
10,000 crystals from `scripts/generate.py --n 10000 --batch_size 500 --w 0 --seed 0`, float32,
step_lr 5e-6, atom counts from the training p(N). RTX 4090: 86 s per 500 crystals, 29 min in all.
Scored with `scripts/evaluate_generation.py` (laptop, 8 workers, 9 min) against the 8,619
`source == mp20` crystals of `data/mp_20_mp/test.csv`, read from their CIFs as DiffCSP does.
Results: `outputs/mp_20_mp_cfg/c1_w0_seed0/metrics.json` (gitignored).

## Protocol (as DiffCSP's scripts/generation.py and compute_metrics.py --tasks gen)

- Validity and coverage over all 10,000 generated crystals; Wasserstein distances on 1,000
  crystals drawn from the valid ones (seed 0 for the draw) against every reference crystal.
- Coverage cutoffs 0.4 (structure fingerprint) and 10 (composition fingerprint).
- The energy distance d_E needs DiffCSP's pretrained property model; not computed.

## Results

| Metric | Ours | DiffCSP paper (Table 4, MP-20) | CDVAE (same table) |
|---|---|---|---|
| Structure validity (%) | 99.73 | 100.0 | 100.0 |
| Composition validity (%) | 83.03 | 83.25 | 86.70 |
| COV-R (%) | 99.50 | 99.71 | 99.15 |
| COV-P (%) | 99.64 | 99.76 | 99.49 |
| d_rho (density, g/cm^3) | 0.099 | 0.3502 | 0.6875 |
| d_elem (number of elements) | 0.453 | 0.3398 | 1.432 |

Also: AMSD recall / precision 0.108 / 0.127; AMCD recall / precision 3.02 / 3.30. Overall
validity (both tests) 82.90%. All 10,000 crystals could be constructed.

**Comparison is approximate**: our test crystals are the refreshed Materials Project structures
of the MP-20 test IDs (duplicates and > 20-atom structures removed), training included the
magnetic augmentation set (1.7% of train), and the paper reports one run without seeds, as do we.

## Reading

- Validity and coverage match the paper to within 0.3 percentage points. 27 of 10,000 crystals
  have two atoms closer than 0.5 A (the paper reports none).
- The density distribution is closer to the test set than in the paper (0.099 vs 0.350), but
  0.099 was a lucky draw. Over 200 draws of 1,000 valid crystals, d_rho = 0.170 +- 0.063. A
  perfect model (1,000 test crystals drawn against all of them) scores 0.114 +- 0.038, so ours is
  near the noise floor. The refreshed test set is 2.8% denser than the original MP-20 test
  (mean 6.90 vs 6.71 g/cm^3; old vs refreshed d_rho 0.186). d_elem is not noise: ours is
  0.475 +- 0.032 against a floor of 0.026, and refreshing MP barely changes element counts
  (0.018).
- The number of distinct elements per crystal is too broad (0.453 vs 0.340): 5.8% of generated
  crystals have 6 or more elements, against 0.09% of test crystals (up to 15 elements in one
  20-atom crystal). Generated crystals average 3.45 elements (test: 3.00). Counting, per crystal,
  the elements that occur exactly once in the unit cell (in Fe3MnO5F, Mn and F: count 2) gives an
  average of 1.38 for generated crystals against 0.77 for test crystals. Larger cells show it most
  (20 atoms: 4.14 elements vs 3.45). This looks like stray single-atom substitutions from the
  independent per-atom argmax at the end of the type diffusion; DiffCSP shares the mechanism,
  ours shows it more. Sampling precision is not the cause (C1 sampled in float32), and the
  averaged (EMA) weights are not either (next section).

## Averaged (EMA) vs raw weights (30 Dec)

1,000 crystals sampled from best.pt with the raw optimizer weights (`generate.py --weights raw`,
seed 0, float32), compared with 200 random subsets of 1,000 of the 10,000 EMA crystals (mean, and
standard deviation from sampling noise). Wasserstein distances use all valid crystals.

| | Raw | EMA | EMA spread (sd) | Test (mp20) |
|---|---|---|---|---|
| Composition validity | 78.7% | 82.9% | 1.1 | |
| Structure validity | 97.7% | 99.7% | 0.16 | |
| d_rho | 0.429 | 0.185 | 0.066 | |
| d_elem | 0.458 | 0.482 | 0.037 | |
| Mean elements per crystal | 3.38 | 3.45 | 0.04 | 3.00 |
| Crystals with 6+ elements | 4.9% | 5.8% | 0.7 | 0.09% |
| Single-atom elements per crystal | 1.35 | 1.38 | 0.04 | 0.77 |
| ... in cells of 12+ atoms | 1.09 | 1.20 | 0.06 | 0.28 |

- The broad element counts are the same with raw weights, so EMA does not cause them.
- EMA improves validity and density: raw weights give 2 points fewer structurally valid crystals,
  4 points fewer composition-valid ones, and d_rho 0.43 instead of 0.19, close to the paper's
  0.35. Our lower d_rho than the paper's is therefore plausibly due to the EMA weights.

## Diagnostics (ours; eval.generation_diagnostics)

| | Generated | Test (mp20) |
|---|---|---|
| Median density (g/cm^3) | 6.30 | 6.51 |
| Median volume per atom (A^3) | 17.6 | 18.2 |
| Volume per atom > 35 A^3 | 3.96% | 4.18% |
| Longest edge > 30 A | 2.72% | 0.75% |

Long thin cells (one edge above 30 A) are about 3.6 times as common as in the test set; many have
large empty gaps along the long edge (see the 100-sample check of 27 Dec). Sparse cells as such
are not over-represented.
