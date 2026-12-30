"""Relax crystals with CHGNet and score their aligned-moment magnetic density (Block C2.1).

Usage (pod):
  uv run --extra gpu python scripts/relax_chgnet.py --samples outputs/c3/*/samples.pt \
      [--workers 16] [--device cuda] [--limit 50] [--chunk 25]

Each --samples file (generate.py's format: crystals with atom_types, frac_coords, lattice)
gets <its folder>/chgnet/chunk<size>_XXXX.pt files and, when all chunks are done, chgnet.pt: one
record per crystal, in order, with index, structure_valid, and (if valid) the output of
magnetism.relax_and_score, or an error message. Structurally invalid crystals (atoms closer
than 0.5 A, or no lattice) are not relaxed. Finished chunks are skipped on a rerun, so a lost
pod loses at most the chunks in flight. --limit relaxes only the first crystals of each file
(benchmark; its chunks are kept and reused by the full run).
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
import warnings
from pathlib import Path

import torch

from diffcsp_lite.eval import build_structure, structure_validity
from diffcsp_lite.magnetism import RELAX_FMAX, RELAX_STEPS, relax_and_score

_STATE: dict = {}


def _init(device: str, threads: int) -> None:
    """Load CHGNet once per worker process."""
    warnings.filterwarnings("ignore")
    torch.set_num_threads(threads)
    from chgnet.model import CHGNet, StructOptimizer

    model = CHGNet.load(verbose=False, use_device=device)
    _STATE["model"] = model
    _STATE["relaxer"] = StructOptimizer(model=model, use_device=device, on_isolated_atoms="ignore")


def _relax_chunk(job: tuple) -> tuple[str, int, float]:
    """Relax one chunk of crystals and write it; returns (path, crystals, seconds)."""
    path, items, fmax, steps = job
    start = time.perf_counter()
    records = []
    for index, crystal in items:
        record = {"index": index, "structure_valid": False}
        structure = build_structure(
            crystal["frac_coords"], crystal["atom_types"], crystal["lattice"]
        )
        if structure is not None and structure_validity(structure):
            record["structure_valid"] = True
            try:
                record.update(
                    relax_and_score(structure, _STATE["model"], _STATE["relaxer"], fmax, steps)
                )
            except Exception as error:  # noqa: BLE001 - keep the run going, record why
                record["error"] = f"{type(error).__name__}: {error}"
        records.append(record)
    tmp = Path(str(path) + ".tmp")
    torch.save(records, tmp)
    os.replace(tmp, path)
    return str(path), len(items), time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=Path, nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2, help="torch threads per worker")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--chunk", type=int, default=10, help="crystals per chunk file")
    parser.add_argument("--limit", type=int, help="only the first crystals of each file")
    parser.add_argument("--fmax", type=float, default=RELAX_FMAX)
    parser.add_argument("--steps", type=int, default=RELAX_STEPS)
    args = parser.parse_args()

    jobs, layout = [], []
    for samples in args.samples:
        crystals = torch.load(samples, weights_only=False)["crystals"]
        n = len(crystals) if args.limit is None else min(args.limit, len(crystals))
        out = samples.parent / "chgnet"
        out.mkdir(exist_ok=True)
        chunks = []
        for k, first in enumerate(range(0, len(crystals), args.chunk)):
            path = out / f"chunk{args.chunk}_{k:04d}.pt"
            chunks.append(path)
            if first < n and not path.exists():
                items = [
                    (i, crystals[i]) for i in range(first, min(first + args.chunk, len(crystals)))
                ]
                jobs.append((path, items, args.fmax, args.steps))
        layout.append((samples, out, chunks))
    total = sum(len(j[1]) for j in jobs)
    print(
        f"{len(jobs)} chunks ({total} crystals) to relax, {args.workers} workers on {args.device}"
    )

    start, done = time.monotonic(), 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init, initargs=(args.device, args.threads)) as pool:
        for path, count, seconds in pool.imap_unordered(_relax_chunk, jobs):
            done += count
            elapsed = time.monotonic() - start
            rate = done / elapsed
            print(
                f"{done}/{total} crystals, {elapsed / 60:.1f} min, {rate * 60:.1f} per min, "
                f"about {(total - done) / rate / 60:.0f} min left ({path}, {seconds:.0f} s)",
                flush=True,
            )

    for samples, out, chunks in layout:
        if all(p.exists() for p in chunks):
            records = [r for p in chunks for r in torch.load(p, weights_only=False)]
            torch.save(
                {
                    "records": records,
                    "samples": str(samples),
                    "fmax": args.fmax,
                    "steps": args.steps,
                },
                out / "chgnet.pt",
            )
            relaxed = [r for r in records if "m_align" in r]
            print(
                f"{out / 'chgnet.pt'}: {len(records)} crystals, {len(relaxed)} relaxed, "
                f"{sum(r['converged'] for r in relaxed)} converged"
            )


if __name__ == "__main__":
    main()
