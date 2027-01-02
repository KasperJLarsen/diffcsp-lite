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
(benchmark; its chunks are kept and reused by the full run). --retry_errors also redoes the
crystals that failed in finished chunks.

GPU memory and the CPU fallback. A GPU pod has CPU cores and RAM as well as its GPU (the RTX
PRO 6000 pod: 32 cores, 188 GB). The fallback uses that CPU, on the same pod and inside the same
worker process; nothing has to be arranged by hand. For each crystal a worker:
  1. relaxes it on the GPU, within its memory share (0.9 / workers of the GPU's memory, about
     3.6 GB with 24 workers on a 96 GB GPU);
  2. if that runs out of memory, releases the GPU memory, loads a second copy of CHGNet on the
     CPU (once per worker, a few seconds) and relaxes the same crystal there;
  3. records the device used in the crystal's record ("device"); the summary counts the
     crystals done on the CPU.
Only crystals whose CHGNet graphs become very large (cells squeezed during relaxation, so each
atom has many neighbours) should reach the CPU. They are slower there, but fit in RAM, and no
longer make crystals in other workers fail, as happened in the first run (Dec 30) before the
memory share existed: about 1,300 of 5,000 generated crystals failed with out-of-memory errors.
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


def _init(device: str, threads: int, memory_fraction: float) -> None:
    """Load CHGNet once per worker process, with a fixed share of the GPU's memory."""
    warnings.filterwarnings("ignore")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torch.set_num_threads(threads)
    if device.startswith("cuda"):
        # One crystal whose graph explodes must not take the memory of the other workers.
        torch.cuda.set_per_process_memory_fraction(memory_fraction)
    _STATE["device"] = device
    _STATE["model"], _STATE["relaxer"] = _load(device)


def _load(device: str) -> tuple:
    from chgnet.model import CHGNet, StructOptimizer

    model = CHGNet.load(verbose=False, use_device=device)
    return model, StructOptimizer(model=model, use_device=device, on_isolated_atoms="ignore")


def _relax_one(structure, fmax: float, steps: int) -> dict:
    """Relax on the worker's device; on GPU out-of-memory, release it and redo on the CPU."""
    try:
        result = relax_and_score(structure, _STATE["model"], _STATE["relaxer"], fmax, steps)
        result["device"] = _STATE["device"]
        return result
    except torch.OutOfMemoryError:
        pass  # leave the except block first, so its traceback stops holding GPU tensors
    finally:
        if _STATE["device"].startswith("cuda"):
            torch.cuda.empty_cache()
    if "cpu" not in _STATE:
        _STATE["cpu"] = _load("cpu")
    result = relax_and_score(structure, *_STATE["cpu"], fmax, steps)
    result["device"] = "cpu (after GPU out of memory)"
    return result


def _relax_chunk(job: tuple) -> tuple[str, int, float]:
    """Relax one chunk of crystals and write it; returns (path, crystals relaxed, seconds).

    With previous records (--retry_errors), only the crystals that failed are redone.
    """
    path, items, fmax, steps, previous = job
    start = time.perf_counter()
    done = {r["index"]: r for r in previous or [] if "error" not in r}
    records = []
    for index, crystal in items:
        if index in done:
            records.append(done[index])
            continue
        record = {"index": index, "structure_valid": False}
        structure = build_structure(
            crystal["frac_coords"], crystal["atom_types"], crystal["lattice"]
        )
        if structure is not None and structure_validity(structure):
            record["structure_valid"] = True
            try:
                record.update(_relax_one(structure, fmax, steps))
            except Exception as error:  # noqa: BLE001 - keep the run going, record why
                record["error"] = f"{type(error).__name__}: {error}"
        records.append(record)
    tmp = Path(str(path) + ".tmp")
    torch.save(records, tmp)
    os.replace(tmp, path)
    return str(path), len(items) - len(done), time.perf_counter() - start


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
    parser.add_argument(
        "--retry_errors", action="store_true", help="redo crystals whose record has an error"
    )
    parser.add_argument(
        "--memory_fraction", type=float, help="GPU memory share per worker (default 0.9/workers)"
    )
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
            if first >= n:
                continue
            items = [(i, crystals[i]) for i in range(first, min(first + args.chunk, len(crystals)))]
            if not path.exists():
                jobs.append((path, items, args.fmax, args.steps, None))
            elif args.retry_errors:
                previous = torch.load(path, weights_only=False)
                if any("error" in r for r in previous):
                    jobs.append((path, items, args.fmax, args.steps, previous))
        layout.append((samples, out, chunks))
    total = sum(len(j[1]) - sum("error" not in r for r in j[4] or []) for j in jobs)
    print(
        f"{len(jobs)} chunks ({total} crystals) to relax, {args.workers} workers on {args.device}"
    )

    start, done = time.monotonic(), 0
    ctx = mp.get_context("spawn")
    fraction = args.memory_fraction or 0.9 / args.workers
    init_args = (args.device, args.threads, fraction)
    with ctx.Pool(args.workers, initializer=_init, initargs=init_args) as pool:
        for path, count, seconds in pool.imap_unordered(_relax_chunk, jobs):
            done += count
            elapsed = time.monotonic() - start
            rate = max(done, 1) / elapsed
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
            errors = sum("error" in r for r in records)
            on_cpu = sum(r.get("device", "").startswith("cpu (") for r in relaxed)
            print(
                f"{out / 'chgnet.pt'}: {len(records)} crystals, {len(relaxed)} relaxed "
                f"({on_cpu} on CPU after GPU out of memory), "
                f"{sum(r['converged'] for r in relaxed)} converged, {errors} errors"
            )


if __name__ == "__main__":
    main()
