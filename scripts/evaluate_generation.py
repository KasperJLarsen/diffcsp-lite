"""Score generated crystals (samples.pt from generate.py) with DiffCSP's generation metrics.

Usage:
  uv run --extra cpu python scripts/evaluate_generation.py --samples outputs/<run>/<dir>/samples.pt
      [--test_csv data/mp_20_mp/test.csv] [--source mp20] [--workers 8] [--seed 0]

As DiffCSP's compute_metrics.py --tasks gen: validity over all generated crystals; the
Wasserstein distances of density and number of elements on 1,000 crystals drawn from the
valid ones, against every reference crystal; coverage of all generated against every
reference crystal. Reference crystals are read from the CSV's CIFs as they are (DiffCSP's
get_gt_crys_ori), keeping only rows with the given `source` ("all" keeps every row; mp20 is
the comparable set for the DiffCSP paper). Adds our diagnostics (eval.generation_diagnostics)
and writes <samples dir>/metrics.json.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pymatgen.core import Structure

from diffcsp_lite.eval import (
    N_WASSERSTEIN_SAMPLES,
    build_structure,
    evaluate_generation,
    generation_diagnostics,
)


def load_reference(test_csv: Path, source: str) -> list[Structure]:
    """(T,) reference structures from the CSV's ``cif`` column, optionally one source only."""
    df = pd.read_csv(test_csv)
    if source != "all":
        df = df[df["source"] == source]
    return [Structure.from_str(cif, fmt="cif", primitive=False) for cif in df["cif"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--test_csv", type=Path, default=Path("data/mp_20_mp/test.csv"))
    parser.add_argument("--source", default="mp20", help='"mp20", "aug" or "all"')
    parser.add_argument("--dataset", default="mp_20_mp", help="key of eval.COV_CUTOFFS")
    parser.add_argument("--n_samples", type=int, default=N_WASSERSTEIN_SAMPLES)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--seed", type=int, default=0, help="for the Wasserstein draw")
    parser.add_argument("--out", type=Path, help="default: metrics.json next to --samples")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")  # pymatgen/matminer warn on every odd structure

    start = time.monotonic()
    saved = torch.load(args.samples, weights_only=False)
    crystals = saved["crystals"]
    generated = [build_structure(c["frac_coords"], c["atom_types"], c["lattice"]) for c in crystals]
    atom_types = [c["atom_types"].tolist() for c in crystals]
    reference = load_reference(args.test_csv, args.source)
    print(f"{len(crystals)} generated, {len(reference)} reference crystals ({args.source})")

    metrics = evaluate_generation(
        atom_types,
        generated,
        reference,
        args.dataset,
        np.random.default_rng(args.seed),
        n_samples=args.n_samples,
        workers=args.workers,
    )
    report = {
        "metrics": metrics,
        "diagnostics": generation_diagnostics(generated, reference),
        "samples": str(args.samples),
        "w": saved.get("w"),
        "target": saved.get("target"),
        "sample_seed": saved.get("seed"),
        "test_csv": str(args.test_csv),
        "source": args.source,
        "wasserstein_seed": args.seed,
        "minutes": round((time.monotonic() - start) / 60, 1),
    }
    out = args.out or args.samples.with_name("metrics.json")
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(metrics, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
