"""Overfitting test (slow, CPU): the full CSPNet memorises 8 crystals and generates them again.

Run before any GPU spend:  uv run --extra cpu pytest -m slow -s
Trains the full-size model (DiffCSP's mp_20 settings, batch = the 8 crystals) once with labels
(label dropout 0.15) and once with every label null, then samples at w = 0 with the EMA weights
and counts how many generated crystals StructureMatcher matches to a training crystal. The
result (match rate, final losses, times) is printed and written to
outputs/overfit/<labels|null>.json. OVERFIT_STEPS overrides the number of training steps.
"""

import json
import os
import time
from pathlib import Path

import pytest
import torch
from pymatgen.analysis.structure_matcher import StructureMatcher

from diffcsp_lite.eval import MATCHER_TOLERANCES, build_structure
from diffcsp_lite.sample import sample, sample_num_atoms
from diffcsp_lite.train import Trainer, load_config

FIXTURE = Path(__file__).parent / "fixtures" / "mp_20_mp_overfit8.csv"
STEPS = int(os.environ.get("OVERFIT_STEPS", "20000"))  # ~20 min per run on a laptop CPU
N_SAMPLES = 32
MIN_MATCH_RATE = 0.5  # 20k steps gave 31/32 (labels) in the first trial
REPORT_DIR = Path("outputs") / "overfit"


def overfit(tmp_path: Path, labels: bool) -> dict:
    cfg = load_config(
        None,
        run=f"overfit_{'labels' if labels else 'null'}",
        checkpoint_dir=str(tmp_path),
        device="cpu",
        data={
            "dataset": "mp_20_mp",
            "train_csv": str(FIXTURE),
            "val_csv": str(FIXTURE),
            "cache_dir": str(tmp_path),
            "labels": labels,
            "batch_size": 8,
            "preprocess_workers": 1,
        },
        train={
            "max_steps": STEPS,
            "max_epochs": 10**9,  # one batch per epoch here; stop on steps
            "max_hours": 2.0,
            "val_every_epochs": 10**9,
            "checkpoint_every_epoch": False,
            "checkpoint_minutes": 1e9,
            "log_every_steps": 10**9,
        },
        wandb={"mode": "disabled"},
    )
    trainer = Trainer(cfg)
    losses: list[dict[str, float]] = []
    start = time.monotonic()
    trainer.fit(on_step=lambda step, logged: losses.append(logged))
    train_seconds = time.monotonic() - start

    generator = torch.Generator().manual_seed(0)
    num_atoms = sample_num_atoms(trainer.p_num_atoms, N_SAMPLES, generator)
    start = time.monotonic()
    out = sample(
        trainer.ema.module.eval(), trainer.diffusion, num_atoms, w=0.0, generator=generator
    )
    sample_seconds = time.monotonic() - start

    training = [
        build_structure(r["frac_coords"], r["atom_types"], r["lattice"])
        for r in trainer.train_records
    ]
    matcher = StructureMatcher(**MATCHER_TOLERANCES)
    counts = out["num_atoms"].tolist()
    generated = [
        build_structure(f, z, lat)
        for f, z, lat in zip(
            out["frac_coords"].split(counts),
            out["atom_types"].split(counts),
            out["lattices"],
            strict=True,
        )
    ]
    matched = [s is not None and any(matcher.fit(s, t) for t in training) for s in generated]

    last = losses[-100:]
    report = {
        "labels": labels,
        "steps": STEPS,
        "train_minutes": round(train_seconds / 60, 1),
        "sample_seconds": round(sample_seconds),
        "final_loss": {
            k: round(sum(x[k] for x in last) / len(last), 4)
            for k in ("loss", "loss_lattice", "loss_coord", "loss_type")
        },
        "first_loss": round(losses[0]["loss"], 3),
        "match_rate": sum(matched) / N_SAMPLES,
        "generated": [
            {"formula": s.composition.reduced_formula if s else None, "matched": m}
            for s, m in zip(generated, matched, strict=True)
        ],
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"{'labels' if labels else 'null'}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "generated"}, indent=1))
    return report


@pytest.mark.slow
@pytest.mark.parametrize("labels", [True, False], ids=["labels", "null"])
def test_overfit_and_regenerate(tmp_path, labels):
    report = overfit(tmp_path, labels)
    assert report["final_loss"]["loss"] < 0.5 * report["first_loss"]
    assert report["match_rate"] >= MIN_MATCH_RATE, report["match_rate"]
