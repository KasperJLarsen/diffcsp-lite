"""Evaluation metrics, following DiffCSP's scripts/compute_metrics.py and scripts/eval_utils.py.

docs/evaluation_metrics.txt explains every metric; the item numbers below refer to it.

Building blocks (computed per crystal):
  1. composition_validity   smact charge neutrality + electronegativity test
  2. structure_validity     all atoms >= 0.5 A apart, volume >= 0.1 A^3
  3. assess_crystal         both of the above, plus "fingerprints computable" (generation only)
Structure prediction (one test crystal, k predictions):
  4-6. match_rate_and_rmse  StructureMatcher match rate and RMSE; k = 1 or k > 1
Generation (generated set vs the whole test set):
  7. validity_rates         fractions of composition / structure / overall valid crystals
  8. wasserstein_metrics    Wasserstein distances of density and number of elements
  9. coverage               COV-R, COV-P, AMSD and AMCD from the two fingerprints

The functions take pymatgen Structures; structures_from_batch converts sampler output (our
tensor conventions) into them. Functions with a `workers` argument use a process pool when
workers > 1, so call them under `if __name__ == "__main__":`.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache, reduce
from typing import Any

import numpy as np
import smact
import torch
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition, Element, Lattice, Structure
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
from smact.screening import pauling_test

from diffcsp_lite import comp_scaler

# StructureMatcher tolerances of DiffCSP's RecEval (looser than pymatgen's defaults).
MATCHER_TOLERANCES = {"stol": 0.5, "angle_tol": 10, "ltol": 0.3}
MIN_DISTANCE = 0.5  # A; closer atom pairs make a structure invalid
MIN_VOLUME = 0.1  # A^3; smaller cells are treated as not constructed
MAX_OXIDATION_COMBINATIONS = 1e7  # smact test gives up (returns False) above this
N_WASSERSTEIN_SAMPLES = 1000  # valid generated crystals sampled for item 8
# Coverage cutoffs (structure, composition) per dataset, from DiffCSP's COV_Cutoffs.
# mp_20_mp uses mp_20's: same kind of crystals, and the cutoffs were never tuned per dataset.
COV_CUTOFFS = {
    "mp_20": {"struc": 0.4, "comp": 10.0},
    "mp_20_mp": {"struc": 0.4, "comp": 10.0},
    "perov_5": {"struc": 0.2, "comp": 4.0},
}


# --------------------------------------------------------------------------------------
# Building structures from sampler output
# --------------------------------------------------------------------------------------


def build_structure(
    frac_coords: np.ndarray | torch.Tensor,
    atom_types: np.ndarray | torch.Tensor,
    lattice: np.ndarray | torch.Tensor,
) -> Structure | None:
    """One crystal as a pymatgen Structure, or None if it cannot be constructed.

    Args:
        frac_coords: (N, 3) fractional coordinates.
        atom_types: (N,) atomic numbers.
        lattice: (3, 3) lattice vectors as rows.

    Returns None (DiffCSP's "not constructed") when any value is not finite, pymatgen raises,
    or the cell volume is below MIN_VOLUME.
    """
    frac = np.asarray(frac_coords, dtype=np.float64)
    types = np.asarray(atom_types, dtype=np.int64)
    matrix = np.asarray(lattice, dtype=np.float64)
    if not (np.isfinite(frac).all() and np.isfinite(matrix).all()):
        return None
    try:
        structure = Structure(Lattice(matrix), types.tolist(), frac, coords_are_cartesian=False)
    except Exception:
        return None
    if structure.volume < MIN_VOLUME:
        return None
    return structure


def structures_from_batch(
    frac_coords: torch.Tensor,
    atom_types: torch.Tensor,
    lattice: torch.Tensor,
    num_atoms: torch.Tensor,
) -> list[Structure | None]:
    """Split a batch of B crystals into B Structures (None where construction fails).

    Args:
        frac_coords: (N_total, 3).
        atom_types: (N_total,) atomic numbers.
        lattice: (B, 3, 3) lattice vectors as rows.
        num_atoms: (B,) atoms per crystal.
    """
    counts = num_atoms.tolist()
    frac = frac_coords.detach().cpu().split(counts)
    types = atom_types.detach().cpu().split(counts)
    lat = lattice.detach().cpu()
    return [build_structure(f, t, m) for f, t, m in zip(frac, types, lat, strict=True)]


# --------------------------------------------------------------------------------------
# Items 1-3: validity
# --------------------------------------------------------------------------------------


def composition_validity(atom_types: Iterable[int]) -> bool:
    """Item 1: smact charge-neutrality and Pauling electronegativity test (DiffCSP's).

    Args:
        atom_types: atomic numbers of all atoms in the cell, any order.

    True for a single element and for an all-metal composition. Otherwise True if some choice
    of one oxidation state per element makes the reduced formula charge neutral and passes the
    electronegativity test. False if there are more than MAX_OXIDATION_COMBINATIONS choices.
    """
    counter = Counter(int(z) for z in atom_types)
    elements = sorted(counter)
    symbols = tuple(Element.from_Z(z).symbol for z in elements)
    divisor = reduce(math.gcd, counter.values())
    counts = [counter[z] // divisor for z in elements]

    if len(symbols) == 1:
        return True
    if all(s in smact.metals for s in symbols):
        return True

    space = smact.element_dictionary(symbols)
    smact_elements = [space[s] for s in symbols]
    electronegativities = [e.pauling_eneg for e in smact_elements]
    # smact 4 gives None for elements without known oxidation states (noble gases, Pm, At,
    # Fr, Ra, ...): no state to choose, so no charge-neutral assignment exists.
    oxidation_choices = [e.oxidation_states or [] for e in smact_elements]
    if math.prod(len(c) for c in oxidation_choices) > MAX_OXIDATION_COMBINATIONS:
        return False

    threshold = max(counts)
    stoichs = [(c,) for c in counts]
    for oxidation_states in itertools.product(*oxidation_choices):
        # smact >= 3 returns the list of neutral ratios (empty if none); older versions
        # returned (bool, list). Only whether a neutral ratio exists matters here.
        if not smact.neutral_ratios(oxidation_states, stoichs=stoichs, threshold=threshold):
            continue
        try:
            electronegativity_ok = pauling_test(oxidation_states, electronegativities)
        except TypeError:  # missing electronegativity data: assume it is fine (as DiffCSP)
            electronegativity_ok = True
        if electronegativity_ok:
            return True
    return False


def structure_validity(structure: Structure | None, cutoff: float = MIN_DISTANCE) -> bool:
    """Item 2: every pair of atoms at least `cutoff` A apart, and volume >= MIN_VOLUME.

    Distances are periodic (pymatgen's distance_matrix: nearest image). A crystal with one
    atom has no pairs and passes on volume alone. None (not constructed) is invalid.
    """
    if structure is None or structure.volume < MIN_VOLUME:
        return False
    if len(structure) < 2:
        return True
    distances = structure.distance_matrix
    np.fill_diagonal(distances, np.inf)
    return bool(distances.min() >= cutoff)


@dataclass
class CrystalAssessment:
    """Per-crystal results for the generation metrics (items 3, 7 and 9)."""

    composition_valid: bool
    structure_valid: bool
    structure_fp: np.ndarray | None  # (61,) or None if it could not be computed
    composition_fp: np.ndarray | None  # (132,) raw (unscaled) Magpie features, or None

    @property
    def valid(self) -> bool:
        """Item 3: composition valid, structure valid and fingerprints computable."""
        return self.composition_valid and self.structure_valid and self.structure_fp is not None


def assess_crystal(atom_types: Sequence[int], structure: Structure | None) -> CrystalAssessment:
    """Items 1-3 plus both fingerprints for one generated crystal.

    Args:
        atom_types: (N,) atomic numbers (used even when the structure is None).
        structure: the crystal, or None if it could not be constructed.

    As DiffCSP: fingerprints are computed for every constructed crystal (also structurally
    invalid ones, which still enter coverage); if the structure fingerprint fails, both
    fingerprints are None.
    """
    comp_valid = composition_validity(atom_types)
    struct_valid = structure_validity(structure)
    if structure is None:
        return CrystalAssessment(comp_valid, struct_valid, None, None)
    try:
        struct_fp = structure_fingerprint(structure)
    except Exception:
        return CrystalAssessment(comp_valid, struct_valid, None, None)
    return CrystalAssessment(
        comp_valid, struct_valid, struct_fp, composition_fingerprint(atom_types)
    )


# --------------------------------------------------------------------------------------
# Items 4-6: match rate and RMSE (structure prediction)
# --------------------------------------------------------------------------------------


def _rms_dist(pair: tuple[Structure, Structure]) -> float | None:
    """StructureMatcher RMS displacement of (prediction, target), or None if no match."""
    prediction, target = pair
    matcher = StructureMatcher(**MATCHER_TOLERANCES)
    try:
        result = matcher.get_rms_dist(prediction, target)
    except Exception:
        return None
    return None if result is None else float(result[0])


def _map(fn: Callable[[Any], Any], items: list[Any], workers: int) -> list[Any]:
    """map(fn, items), in a process pool when workers > 1 (order preserved)."""
    if workers <= 1:
        return [fn(item) for item in items]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items, chunksize=max(1, len(items) // (8 * workers))))


def match_rate_and_rmse(
    predictions: Sequence[Sequence[Structure | None]],
    targets: Sequence[Structure],
    valid: Sequence[Sequence[bool]] | None = None,
    workers: int = 1,
) -> dict[str, float]:
    """Items 4-6: StructureMatcher match rate and mean RMSE over the matched test crystals.

    Args:
        predictions: (n_targets, k) predicted structures; k = 1 gives items 4-5, k > 1
            item 6. None means the prediction could not be constructed.
        targets: (n_targets,) the true structures from test.csv.
        valid: (n_targets, k) which predictions may count. Default: composition_validity and
            structure_validity of each prediction. Only the prediction is checked, in both
            the k = 1 and k > 1 cases (DiffCSP's k = 1 code also checked the target).
        workers: processes for StructureMatcher (> 1 needs a __main__ guard).

    Returns:
        match_rate: fraction of targets with at least one valid matching prediction.
        rmse: mean over matched targets of the smallest RMS displacement among their
            matching predictions (normalized by (volume / atoms)^(1/3)); NaN if none match.
    """
    if len(predictions) != len(targets):
        raise ValueError(f"{len(predictions)} prediction lists for {len(targets)} targets")
    if valid is None:
        smact_ok: dict[tuple[int, ...], bool] = {}  # the k predictions share one composition

        def is_valid(p: Structure | None) -> bool:
            if p is None or not structure_validity(p):
                return False
            key = tuple(sorted(p.atomic_numbers))
            if key not in smact_ok:
                smact_ok[key] = composition_validity(key)
            return smact_ok[key]

        valid = [[is_valid(p) for p in row] for row in predictions]

    pairs, owners = [], []
    for i, (row, row_valid, target) in enumerate(zip(predictions, valid, targets, strict=True)):
        for prediction, ok in zip(row, row_valid, strict=True):
            if ok:
                pairs.append((prediction, target))
                owners.append(i)

    best: list[float | None] = [None] * len(targets)
    for i, rms in zip(owners, _map(_rms_dist, pairs, workers), strict=True):
        if rms is not None and (best[i] is None or rms < best[i]):
            best[i] = rms

    matched = [b for b in best if b is not None]
    return {
        "match_rate": len(matched) / len(targets),
        "rmse": float(np.mean(matched)) if matched else float("nan"),
    }


# --------------------------------------------------------------------------------------
# Items 7-8: validity rates and Wasserstein distances (generation)
# --------------------------------------------------------------------------------------


def validity_rates(assessments: Sequence[CrystalAssessment]) -> dict[str, float]:
    """Item 7: fractions of all generated crystals that are composition / structure / valid."""
    return {
        "comp_valid": float(np.mean([a.composition_valid for a in assessments])),
        "struct_valid": float(np.mean([a.structure_valid for a in assessments])),
        "valid": float(np.mean([a.valid for a in assessments])),
    }


def wasserstein_metrics(
    valid_generated: Sequence[Structure],
    reference: Sequence[Structure],
    rng: np.random.Generator,
    n_samples: int = N_WASSERSTEIN_SAMPLES,
) -> dict[str, float]:
    """Item 8: Wasserstein distances of density (g/cm^3) and number of distinct elements.

    Args:
        valid_generated: the valid generated crystals; n_samples of them are drawn without
            replacement with `rng`.
        reference: all test crystals (no validity filter, as DiffCSP).
        rng: e.g. np.random.default_rng(seed), for reproducible draws.

    Raises ValueError when fewer than n_samples valid crystals are given (as DiffCSP).
    """
    if len(valid_generated) < n_samples:
        raise ValueError(f"only {len(valid_generated)} valid crystals; {n_samples} needed")
    chosen = rng.choice(len(valid_generated), n_samples, replace=False)
    sample = [valid_generated[i] for i in chosen]
    return {
        "wdist_density": float(
            wasserstein_distance([s.density for s in sample], [s.density for s in reference])
        ),
        "wdist_num_elems": float(
            wasserstein_distance(
                [len(s.composition) for s in sample], [len(s.composition) for s in reference]
            )
        ),
    }


# --------------------------------------------------------------------------------------
# Item 9: fingerprints and coverage (generation)
# --------------------------------------------------------------------------------------


@cache
def _crystal_nn_fingerprint() -> Any:
    from matminer.featurizers.site.fingerprint import CrystalNNFingerprint

    return CrystalNNFingerprint.from_preset("ops")


@cache
def _magpie() -> Any:
    from matminer.featurizers.composition.composite import ElementProperty

    return ElementProperty.from_preset("magpie")


def structure_fingerprint(structure: Structure) -> np.ndarray:
    """Item 9: matminer's CrystalNNFingerprint("ops") averaged over sites, shape (61,).

    Per site: for each coordination number the CrystalNN weight of that number and how
    close the neighbours are to ideal shapes (tetrahedral, octahedral, ...). Raises if
    CrystalNN fails.
    """
    featurizer = _crystal_nn_fingerprint()
    with warnings.catch_warnings():  # CrystalNN warns about missing oxidation states
        warnings.simplefilter("ignore")
        sites = [featurizer.featurize(structure, i) for i in range(len(structure))]
    return np.asarray(sites, dtype=np.float64).mean(axis=0)


def composition_fingerprint(atom_types: Iterable[int]) -> np.ndarray:
    """Item 9: matminer's Magpie ElementProperty features, shape (132,), unscaled.

    22 element properties x 6 statistics (minimum, maximum, range, mean, mean absolute
    deviation, mode) over the composition, weighted by atom fraction. May contain NaN for
    elements with missing data; scale_composition_fingerprints turns those into 0.
    """
    composition = Composition(Counter(Element.from_Z(int(z)).symbol for z in atom_types))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(_magpie().featurize(composition), dtype=np.float64)


def scale_composition_fingerprints(fps: np.ndarray) -> np.ndarray:
    """(M, 132) -> (M, 132): DiffCSP's CompScaler, (x - mean) / std with NaN -> 0."""
    scaled = (fps - np.asarray(comp_scaler.MEANS)) / np.asarray(comp_scaler.STDS)
    return np.where(np.isnan(scaled), 0.0, scaled)


def coverage(
    generated_struct_fps: Sequence[np.ndarray | None],
    generated_comp_fps: Sequence[np.ndarray | None],
    reference_struct_fps: Sequence[np.ndarray],
    reference_comp_fps: Sequence[np.ndarray],
    struc_cutoff: float,
    comp_cutoff: float,
) -> dict[str, float]:
    """Item 9: COV-R, COV-P, AMSD and AMCD (DiffCSP's compute_cov).

    Args:
        generated_struct_fps: (G,) structure fingerprints (61,) of ALL generated crystals;
            None where it could not be computed (dropped, but still counted in COV-P's
            denominator G).
        generated_comp_fps: (G,) unscaled composition fingerprints (132,), None as above.
        reference_struct_fps, reference_comp_fps: (T,) the same for the test crystals.
        struc_cutoff, comp_cutoff: e.g. COV_CUTOFFS["mp_20"]["struc"], ["comp"].

    Distances are Euclidean, composition after scale_composition_fingerprints. As DiffCSP,
    the nearest crystal by structure and the nearest by composition are found separately
    (they may be different crystals).

    Returns:
        cov_recall: fraction of the T test crystals with min structure distance <= struc_cutoff
            and min composition distance <= comp_cutoff over the generated crystals.
        cov_precision: number of generated crystals within the cutoffs of the test set, / G.
        amsd_recall / amsd_precision: mean nearest structure distance, per test crystal /
            per (fingerprinted) generated crystal.
        amcd_recall / amcd_precision: the same for composition.
    """
    n_generated = len(generated_struct_fps)
    if len(generated_comp_fps) != n_generated:
        raise ValueError("generated structure and composition fingerprints differ in number")
    kept = [
        (s, c)
        for s, c in zip(generated_struct_fps, generated_comp_fps, strict=True)
        if s is not None and c is not None
    ]
    if not kept:
        raise ValueError("no generated crystal has fingerprints")
    gen_struct = np.stack([s for s, _ in kept])
    gen_comp = scale_composition_fingerprints(np.stack([c for _, c in kept]))
    ref_struct = np.stack(reference_struct_fps)
    ref_comp = scale_composition_fingerprints(np.stack(reference_comp_fps))

    struct_dist = cdist(gen_struct, ref_struct)  # (G_kept, T)
    comp_dist = cdist(gen_comp, ref_comp)
    struct_recall, struct_precision = struct_dist.min(axis=0), struct_dist.min(axis=1)
    comp_recall, comp_precision = comp_dist.min(axis=0), comp_dist.min(axis=1)

    covered_test = (struct_recall <= struc_cutoff) & (comp_recall <= comp_cutoff)
    covered_gen = (struct_precision <= struc_cutoff) & (comp_precision <= comp_cutoff)
    return {
        "cov_recall": float(covered_test.mean()),
        "cov_precision": float(covered_gen.sum() / n_generated),
        "amsd_recall": float(struct_recall.mean()),
        "amsd_precision": float(struct_precision.mean()),
        "amcd_recall": float(comp_recall.mean()),
        "amcd_precision": float(comp_precision.mean()),
    }


# --------------------------------------------------------------------------------------
# Items 7-9 together
# --------------------------------------------------------------------------------------


def _assess_pair(pair: tuple[list[int], Structure | None]) -> CrystalAssessment:
    return assess_crystal(*pair)


def _reference_fps(structure: Structure) -> tuple[np.ndarray, np.ndarray]:
    return structure_fingerprint(structure), composition_fingerprint(structure.atomic_numbers)


def evaluate_generation(
    atom_types: Sequence[Sequence[int]],
    structures: Sequence[Structure | None],
    reference: Sequence[Structure],
    dataset: str,
    rng: np.random.Generator,
    n_samples: int = N_WASSERSTEIN_SAMPLES,
    workers: int = 1,
) -> dict[str, float]:
    """Items 7-9 for G generated crystals against the T test crystals.

    Args:
        atom_types: (G,) atomic numbers of each generated crystal.
        structures: (G,) the generated crystals (None where not constructed).
        reference: (T,) the test crystals.
        dataset: key of COV_CUTOFFS.
        rng: for the Wasserstein sample (item 8).
        workers: processes for fingerprints (> 1 needs a __main__ guard).
    """
    pairs = [(list(t), s) for t, s in zip(atom_types, structures, strict=True)]
    assessments = _map(_assess_pair, pairs, workers)
    reference_fps = _map(_reference_fps, list(reference), workers)
    valid = [s for s, a in zip(structures, assessments, strict=True) if a.valid]

    metrics = validity_rates(assessments)
    metrics.update(wasserstein_metrics(valid, reference, rng, n_samples))
    cutoffs = COV_CUTOFFS[dataset]
    metrics.update(
        coverage(
            [a.structure_fp for a in assessments],
            [a.composition_fp for a in assessments],
            [s for s, _ in reference_fps],
            [c for _, c in reference_fps],
            struc_cutoff=cutoffs["struc"],
            comp_cutoff=cutoffs["comp"],
        )
    )
    return metrics


# --------------------------------------------------------------------------------------
# Extra diagnostics (ours, not DiffCSP's)
# --------------------------------------------------------------------------------------

SPARSE_VOLUME_PER_ATOM = 35.0  # A^3; about twice the mp_20 median (18.6): "column" cells
LONG_EDGE = 30.0  # A; 0.7% of mp_20_mp train and test cells have a longer edge


def generation_diagnostics(
    generated: Sequence[Structure | None], reference: Sequence[Structure]
) -> dict[str, Any]:
    """Shape statistics of the generated crystals next to the reference (test) crystals.

    Args:
        generated: (G,) all generated crystals, None where not constructed.
        reference: (T,) the test crystals.

    Returns, for "generated" (constructed crystals only) and "reference": the fraction of
    crystals with 1, 2, ... distinct elements, the fraction with volume per atom above
    SPARSE_VOLUME_PER_ATOM, the fraction with an edge longer than LONG_EDGE, and the medians
    of density (g/cm^3) and volume per atom (A^3). Plus "not_constructed": the fraction of
    generated crystals that are None.
    """

    def stats(structures: Sequence[Structure]) -> dict[str, Any]:
        n = len(structures)
        elements = Counter(len(s.composition) for s in structures)
        return {
            "n": n,
            "num_elements": {k: elements[k] / n for k in sorted(elements)},
            "sparse": sum(s.volume / len(s) > SPARSE_VOLUME_PER_ATOM for s in structures) / n,
            "long_edge": sum(max(s.lattice.abc) > LONG_EDGE for s in structures) / n,
            "median_density": float(np.median([s.density for s in structures])),
            "median_volume_per_atom": float(np.median([s.volume / len(s) for s in structures])),
        }

    built = [s for s in generated if s is not None]
    return {
        "not_constructed": 1 - len(built) / len(generated),
        "generated": stats(built),
        "reference": stats(list(reference)),
    }
