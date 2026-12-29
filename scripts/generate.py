"""Generate crystals from a checkpoint, optionally guided towards a magnetic density.

Usage:
  uv run --extra cpu python scripts/generate.py --ckpt checkpoints/<run>/best.pt --n 100
      [--w 2.0 --target 0.1] [--batch_size 500] [--seed 0] [--step_lr 5e-6] [--out DIR]
      [--weights raw]

Uses the EMA weights (--weights raw: the optimizer's weights, for comparison) and the
atom-count distribution p(N) stored in the checkpoint. Writes
<out>/samples.pt (atom_types, frac_coords, lattices, lengths, angles, num_atoms per crystal,
plus w, target and seed) and one CIF per crystal in <out>/cif/. Default out:
outputs/<run>/w<w>_y<target>_seed<seed>/.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from pymatgen.core import Lattice, Structure
from pymatgen.io.cif import CifWriter

from diffcsp_lite.sample import STEP_LR_GEN_MP20, sample, sample_num_atoms
from diffcsp_lite.train import load_for_sampling


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--n", type=int, required=True, help="number of crystals")
    parser.add_argument("--w", type=float, default=0.0, help="guidance weight; 0 = none")
    parser.add_argument("--target", type=float, help="magnetic density, muB/A^3 (for w > 0)")
    parser.add_argument("--batch_size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--step_lr", type=float, default=STEP_LR_GEN_MP20)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bf16", action="store_true", help="run the network in bf16 (GPU)")
    parser.add_argument("--weights", choices=["ema", "raw"], default="ema")
    parser.add_argument("--out", help="output directory")
    args = parser.parse_args()
    if args.w > 0 and args.target is None:
        parser.error("--w > 0 needs --target")

    model, diffusion, p_n, cfg = load_for_sampling(args.ckpt, args.device, args.weights)
    out = Path(args.out or f"outputs/{cfg['run']}/w{args.w:g}_y{args.target}_seed{args.seed}")
    (out / "cif").mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(args.seed)
    num_atoms = sample_num_atoms(p_n, args.n, generator)

    crystals = []
    start = time.monotonic()
    for first in range(0, args.n, args.batch_size):
        counts = num_atoms[first : first + args.batch_size].to(args.device)
        result = sample(
            model,
            diffusion,
            counts,
            w=args.w,
            target_y=args.target,
            step_lr=args.step_lr,
            generator=generator,
            amp_dtype=torch.bfloat16 if args.bf16 else None,
        )
        atoms = result["atom_types"].split(result["num_atoms"].tolist())
        coords = result["frac_coords"].split(result["num_atoms"].tolist())
        for k in range(len(counts)):
            crystals.append(
                {
                    "atom_types": atoms[k],
                    "frac_coords": coords[k],
                    "lattice": result["lattices"][k],
                    "lengths": result["lengths"][k],
                    "angles": result["angles"][k],
                    "num_atoms": int(result["num_atoms"][k]),
                }
            )
        print(f"{len(crystals)}/{args.n} crystals, {time.monotonic() - start:.0f} s")

    torch.save(
        {
            "crystals": crystals,
            "w": args.w,
            "target": args.target,
            "seed": args.seed,
            "ckpt": str(args.ckpt),
            "step_lr": args.step_lr,
            "weights": args.weights,
        },
        out / "samples.pt",
    )
    failed = 0
    for i, c in enumerate(crystals):
        try:
            s = Structure(
                Lattice(c["lattice"].double().numpy()),
                c["atom_types"].tolist(),
                c["frac_coords"].double().numpy(),
            )
            CifWriter(s).write_file(out / "cif" / f"{i:05d}.cif")
        except Exception:  # degenerate lattice: kept in samples.pt, no CIF
            failed += 1
    print(f"wrote {out / 'samples.pt'} and {len(crystals) - failed} CIFs ({failed} failed)")


if __name__ == "__main__":
    main()
