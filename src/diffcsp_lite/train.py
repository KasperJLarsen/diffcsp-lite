"""Training loop: label dropout, EMA, bf16 forward, resumable checkpoints, wandb logging.

Run:  uv run --extra cpu python -m diffcsp_lite.train --config configs/train/perov_5_smoke.yaml
      ... --resume   continues from checkpoints/<run>/last.pt

Optimizer, schedule, batch size, clipping and epochs are DiffCSP's mp_20 values
(conf/optim/default.yaml, conf/train/default.yaml, conf/data/mp_20.yaml); see
docs/b1_diffusion_and_cspnet.md. Ours: label dropout, EMA, bf16 and the checkpoint format.

Reproducibility and exact resume: the order of training crystals in epoch e is a permutation
seeded by (seed, e), and all training noise (time steps, noise, label dropout) comes from one
torch.Generator whose state is saved in every checkpoint. A run resumed from last.pt therefore
continues with exactly the batches and noise it would have used.

Validation runs with the EMA weights and fixed noise (the same seed at every validation), so
successive validation losses are comparable. It reports the loss with labels on (has_y) and,
for labelled data, the loss on the magnetic tail (y >= 0.05) with labels on.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import random
import secrets
import time
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import Tensor, nn
from torch.utils.data import DataLoader

from diffcsp_lite.data import (
    CrystalDataset,
    collate_crystals,
    load_dataset_config,
    preprocess_split,
)
from diffcsp_lite.diffusion import Diffusion
from diffcsp_lite.model import CSPNet

TAIL_THRESHOLD = 0.05  # muB/A^3: "magnetic" crystals for the tail validation loss

DEFAULTS: dict[str, Any] = {
    "run": "default",
    "checkpoint_dir": "checkpoints",
    "device": "auto",  # auto = cuda if available, else cpu
    "data": {
        "dataset": "mp_20_mp",  # configs/data/<dataset>.yaml gives niggli / primitive / prop
        "train_csv": None,  # default data/<dataset>/train.csv
        "val_csv": None,  # default data/<dataset>/val.csv
        "cache_dir": None,  # where the .pt caches go; default next to the CSVs
        "labels": True,  # condition on the dataset's prop; False = every label null
        "batch_size": 256,  # DiffCSP conf/data/mp_20.yaml
        "val_batch_size": 128,
        "num_workers": 0,  # DataLoader workers; 0 on Windows
        "preprocess_workers": None,  # None = all CPUs (only used when a cache is missing)
        "max_crystals": None,  # use only the first n training crystals (tests)
    },
    "model": {
        "hidden_dim": 512,
        "num_layers": 6,
        "time_dim": 256,
        "num_freqs": 128,
        "num_rbf": 64,
        "y_scale": 0.25,
    },
    "diffusion": {
        "task": "gen",
        "timesteps": 1000,
        "sigma_begin": 0.005,
        "sigma_end": 0.5,
        "costs": {"lattice": 1.0, "coord": 1.0, "type": 20.0},
        "seed": 0,  # sigma_norm Monte Carlo
    },
    "train": {
        "seed": 42,  # DiffCSP conf/train/default.yaml random_seed
        "max_epochs": 1000,
        "max_hours": 24.0,
        "max_steps": None,
        "label_dropout": 0.15,
        "lr": 1e-3,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "weight_decay": 0.0,
        "lr_factor": 0.6,
        "lr_patience": 30,  # epochs
        "min_lr": 1e-4,
        "grad_clip_value": 0.5,  # clipping by value, as DiffCSP
        "ema_decay": 0.999,
        "bf16": True,  # bf16 autocast for the CSPNet forward; used on CUDA only
        "val_every_epochs": 5,  # DiffCSP conf/logging/default.yaml val_check_interval
        "checkpoint_minutes": 30,
        "checkpoint_every_epoch": True,  # also write last.pt at each epoch end
        "log_every_steps": 50,
    },
    "wandb": {"project": "diffcsp-lite", "mode": "auto"},  # auto: online if logged in
}


# --------------------------------------------------------------------------------------
# Configuration and helpers
# --------------------------------------------------------------------------------------


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key not in out:
            raise ValueError(f"unknown config key {key!r}")
        if isinstance(out[key], dict) and isinstance(value, dict) and key != "costs":
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None = None, **overrides: Any) -> dict[str, Any]:
    """DEFAULTS, updated by the YAML file at `path` and then by `overrides` (nested dicts)."""
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        with open(path, encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    return _merge(cfg, overrides)


def seed_everything(seed: int) -> None:
    """Seed Python, numpy and torch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 (the global generator, used by libraries)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_save(obj: Any, path: Path) -> None:
    """torch.save to a temporary file, then rename: a crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def p_num_atoms(records: list[dict[str, Any]]) -> Tensor:
    """Empirical distribution of atoms per crystal: (max_atoms + 1,), index = atom count."""
    counts = torch.bincount(torch.tensor([int(r["num_atoms"]) for r in records]))
    return counts.double() / counts.sum()


def _wandb_mode(mode: str) -> str:
    if mode != "auto":
        return mode
    if os.environ.get("WANDB_API_KEY"):
        return "online"
    for name in (".netrc", "_netrc"):
        netrc = Path.home() / name
        text = netrc.read_text(errors="ignore") if netrc.exists() else ""
        # `wandb login` stores the key under api.wandb.ai, or since CoreWeave's takeover
        # under api.forge.coreweave.com
        if "api.wandb.ai" in text or "coreweave.com" in text:
            return "online"
    return "offline"


class EMA:
    """Exponential moving average of a model's parameters (buffers are copied)."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for ema_p, p in zip(self.module.parameters(), model.parameters(), strict=True):
            ema_p.lerp_(p.detach(), 1.0 - self.decay)
        for ema_b, b in zip(self.module.buffers(), model.buffers(), strict=True):
            ema_b.copy_(b)


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: v.to(device) if isinstance(v, Tensor) else v for k, v in batch.items()}


def build_model(cfg: dict[str, Any]) -> CSPNet:
    return CSPNet(**cfg["model"])


def build_diffusion(cfg: dict[str, Any]) -> Diffusion:
    d = cfg["diffusion"]
    return Diffusion(
        task=d["task"],
        timesteps=d["timesteps"],
        sigma_begin=d["sigma_begin"],
        sigma_end=d["sigma_end"],
        costs=d["costs"],
        seed=d["seed"],
    )


def load_for_sampling(
    path: str | Path, device: str | torch.device = "cpu", weights: str = "ema"
) -> tuple[CSPNet, Diffusion, Tensor, dict[str, Any]]:
    """Model, diffusion schedules, p(N) and config from a checkpoint.

    weights: "ema" (the default, as for every reported result) or "raw" (the optimizer's
    weights, for comparison).
    """
    if weights not in ("ema", "raw"):
        raise ValueError(f"weights must be 'ema' or 'raw', not {weights!r}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = state["config"]
    model = build_model(cfg)
    model.load_state_dict(state["ema" if weights == "ema" else "model"])
    return (
        model.to(device).eval(),
        build_diffusion(cfg).to(device),
        state["p_num_atoms"],
        cfg,
    )


# --------------------------------------------------------------------------------------
# Trainer
# --------------------------------------------------------------------------------------


class Trainer:
    """Holds the model, EMA, optimizer, data and state of one training run.

    Args:
        cfg: from load_config.
        resume: continue from <checkpoint_dir>/<run>/last.pt (or start fresh if absent).
        resume_from: continue from this checkpoint file instead.
    """

    def __init__(
        self, cfg: dict[str, Any], resume: bool = False, resume_from: str | Path | None = None
    ) -> None:
        self.cfg = cfg
        t = cfg["train"]
        seed_everything(t["seed"])
        if cfg["device"] == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(cfg["device"])
        self.use_bf16 = bool(t["bf16"]) and self.device.type == "cuda"
        self.run_dir = Path(cfg["checkpoint_dir"]) / cfg["run"]

        self._load_data()
        self.model = build_model(cfg).to(self.device)
        self.diffusion = build_diffusion(cfg).to(self.device)
        self.ema = EMA(self.model, t["ema_decay"])
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=t["lr"],
            betas=tuple(t["betas"]),
            eps=t["eps"],
            weight_decay=t["weight_decay"],
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, factor=t["lr_factor"], patience=t["lr_patience"], min_lr=t["min_lr"]
        )
        self.noise_gen = torch.Generator().manual_seed(t["seed"])

        self.epoch = 0
        self.batch_in_epoch = 0
        self.step = 0
        self.best_val = math.inf
        self.last_val: float | None = None
        self.wandb_id: str | None = None
        path = Path(resume_from) if resume_from else self.run_dir / "last.pt"
        if resume_from or (resume and path.exists()):
            self.load_checkpoint(path)
        self._wandb = None

    # ----- data --------------------------------------------------------------------------

    def _load_data(self) -> None:
        d = self.cfg["data"]
        dataset_cfg = load_dataset_config(d["dataset"])
        root = Path("data") / d["dataset"]

        def records(split: str, csv: str | None) -> list[dict[str, Any]]:
            csv_path = Path(csv) if csv else root / f"{split}.csv"
            cache = Path(d["cache_dir"]) / f"{csv_path.stem}.pt" if d["cache_dir"] else None
            return preprocess_split(
                csv_path,
                niggli=dataset_cfg.niggli,
                primitive=dataset_cfg.primitive,
                formula_column=dataset_cfg.formula_column,
                workers=d["preprocess_workers"],
                cache_path=cache,
                progress=False,
            )

        self.train_records = records("train", d["train_csv"])
        if d["max_crystals"]:
            self.train_records = self.train_records[: d["max_crystals"]]
        self.val_records = records("val", d["val_csv"])
        self.prop = dataset_cfg.prop if d["labels"] else None
        self.collate = partial(collate_crystals, prop=self.prop)
        self.tail_records = []
        if self.prop is not None:
            self.tail_records = [
                r
                for r in self.val_records
                if isinstance(r.get(self.prop), int | float) and r[self.prop] >= TAIL_THRESHOLD
            ]
        self.p_num_atoms = p_num_atoms(self.train_records)

    def _epoch_batches(self, epoch: int) -> list[list[int]]:
        g = torch.Generator().manual_seed(self.cfg["train"]["seed"] * 100_003 + epoch)
        order = torch.randperm(len(self.train_records), generator=g).tolist()
        size = self.cfg["data"]["batch_size"]
        return [order[i : i + size] for i in range(0, len(order), size)]

    def _loader(self, records: list[dict[str, Any]], batches: list[list[int]]) -> DataLoader:
        return DataLoader(
            CrystalDataset(records),
            batch_sampler=batches,
            collate_fn=self.collate,
            # Windows starts each worker as a fresh process that re-imports everything and
            # receives the whole dataset: far slower than loading in the main process.
            num_workers=0 if os.name == "nt" else self.cfg["data"]["num_workers"],
        )

    # ----- steps -------------------------------------------------------------------------

    def _forward(self, model: nn.Module) -> Callable[..., tuple[Tensor, Tensor, Tensor]]:
        def run(*args: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            with torch.autocast(
                device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16
            ):
                return model(*args)

        return run

    def train_step(self, batch: dict[str, Any]) -> dict[str, float]:
        """One optimizer step on a collated batch; returns the logged values."""
        self.model.train()
        batch = _to_device(batch, self.device)
        b = len(batch["num_atoms"])
        dropout = torch.rand(b, generator=self.noise_gen).to(self.device)
        cond_mask = batch["has_y"] & (dropout > self.cfg["train"]["label_dropout"])
        out = self.diffusion.loss(
            self._forward(self.model), batch, batch["y"], cond_mask, self.noise_gen
        )
        self.optimizer.zero_grad(set_to_none=True)
        logged = {k: float(v.detach()) for k, v in out.items()}
        if not torch.isfinite(out["loss"]):  # DiffCSP skips such a step
            logged["skipped"] = 1.0
            return logged
        out["loss"].backward()
        params = list(self.model.parameters())
        grad_norm = torch.nn.utils.clip_grad_norm_(params, math.inf)  # measure only
        torch.nn.utils.clip_grad_value_(params, self.cfg["train"]["grad_clip_value"])
        self.optimizer.step()
        self.ema.update(self.model)
        logged["grad_norm"] = float(grad_norm)
        logged["lr"] = self.optimizer.param_groups[0]["lr"]
        return logged

    @torch.no_grad()
    def _evaluate(self, records: list[dict[str, Any]], all_labelled: bool) -> dict[str, float]:
        """Mean loss terms of the EMA model over `records`, with fixed noise."""
        if not records:
            return {}
        g = torch.Generator().manual_seed(self.cfg["train"]["seed"] + 12_345)
        size = self.cfg["data"]["val_batch_size"]
        batches = [
            list(range(i, min(i + size, len(records)))) for i in range(0, len(records), size)
        ]
        sums: dict[str, float] = {}
        total = 0
        for batch in self._loader(records, batches):
            batch = _to_device(batch, self.device)
            b = len(batch["num_atoms"])
            cond_mask = batch["has_y"] if not all_labelled else torch.ones_like(batch["has_y"])
            out = self.diffusion.loss(
                self._forward(self.ema.module), batch, batch["y"], cond_mask, g
            )
            for k, v in out.items():
                sums[k] = sums.get(k, 0.0) + float(v) * b
            total += b
        return {k: v / total for k, v in sums.items()}

    def validate(self) -> dict[str, float]:
        """Validation loss (labels on where present) and the magnetic-tail loss."""
        metrics = {f"val_{k}": v for k, v in self._evaluate(self.val_records, False).items()}
        tail = self._evaluate(self.tail_records, True)
        metrics.update({f"val_tail_{k}": v for k, v in tail.items()})
        return metrics

    # ----- checkpoints -------------------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "ema": self.ema.module.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "epoch": self.epoch,
            "batch_in_epoch": self.batch_in_epoch,
            "step": self.step,
            "best_val": self.best_val,
            "last_val": self.last_val,
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),  # noqa: NPY002
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                "noise": self.noise_gen.get_state(),
            },
            "config": self.cfg,
            "p_num_atoms": self.p_num_atoms,
            "y_scale": self.cfg["model"]["y_scale"],
            "wandb_id": self.wandb_id,
        }

    def save_checkpoint(self, name: str = "last.pt") -> Path:
        path = self.run_dir / name
        atomic_save(self.state_dict(), path)
        return path

    def load_checkpoint(self, path: str | Path) -> None:
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.ema.module.load_state_dict(state["ema"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.epoch, self.batch_in_epoch = state["epoch"], state["batch_in_epoch"]
        self.step, self.best_val = state["step"], state["best_val"]
        self.last_val, self.wandb_id = state["last_val"], state["wandb_id"]
        rng = state["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])  # noqa: NPY002
        torch.set_rng_state(rng["torch"].cpu())
        if rng["cuda"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
        self.noise_gen.set_state(rng["noise"].cpu())

    # ----- logging -----------------------------------------------------------------------

    def _log(self, values: dict[str, float]) -> None:
        if self._wandb is not None:
            self._wandb.log(values, step=self.step)

    def _start_wandb(self) -> None:
        mode = _wandb_mode(self.cfg["wandb"]["mode"])
        if mode == "disabled":
            return
        import wandb

        if self.wandb_id is None:
            self.wandb_id = secrets.token_hex(4)  # stored in checkpoints: resume = same run
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._wandb = wandb.init(
            project=self.cfg["wandb"]["project"],
            name=self.cfg["run"],
            id=self.wandb_id,
            resume="allow",
            mode=mode,
            dir=str(self.run_dir),
            config=self.cfg,
        )
        print(f"wandb: {mode} run {self.wandb_id}")

    # ----- loop --------------------------------------------------------------------------

    def _batches(self) -> Iterator[dict[str, Any]]:
        """Remaining batches of the current epoch."""
        batches = self._epoch_batches(self.epoch)[self.batch_in_epoch :]
        yield from self._loader(self.train_records, batches)

    def fit(self, on_step: Callable[[int, dict[str, float]], None] | None = None) -> str:
        """Train until max_epochs, max_hours or max_steps; returns why it stopped.

        last.pt is written every checkpoint_minutes, at every epoch end and when stopping;
        best.pt whenever the validation loss improves. `on_step(step, logged)` is called after
        every step (tests).
        """
        t = self.cfg["train"]
        start = time.monotonic()
        last_save = start
        self._start_wandb()
        n_batches = len(self._epoch_batches(0))
        print(
            f"{self.cfg['run']}: {len(self.train_records)} training crystals, "
            f"{n_batches} batches per epoch, device {self.device}, bf16 {self.use_bf16}, "
            f"starting at epoch {self.epoch} step {self.step}"
        )
        reason = "max_epochs"
        try:
            while self.epoch < t["max_epochs"]:
                for batch in self._batches():
                    logged = self.train_step(batch)
                    self.step += 1
                    self.batch_in_epoch += 1
                    if on_step is not None:
                        on_step(self.step, logged)
                    if self.step % t["log_every_steps"] == 0:
                        self._log({f"train_{k}": v for k, v in logged.items()})
                        print(
                            f"epoch {self.epoch} step {self.step} loss {logged['loss']:.4f} "
                            f"(lattice {logged['loss_lattice']:.4f}, coord "
                            f"{logged['loss_coord']:.4f}, type {logged['loss_type']:.4f})"
                        )
                    now = time.monotonic()
                    if t["max_steps"] is not None and self.step >= t["max_steps"]:
                        reason = "max_steps"
                    elif (now - start) / 3600 >= t["max_hours"]:
                        reason = "max_hours"
                    else:
                        if (now - last_save) / 60 >= t["checkpoint_minutes"]:
                            self.save_checkpoint()
                            last_save = now
                        continue
                    self.save_checkpoint()
                    return reason
                self._end_epoch()
                last_save = time.monotonic()
            self.save_checkpoint()
            return reason
        finally:
            if self._wandb is not None:
                self._wandb.finish()
                self._wandb = None

    def _end_epoch(self) -> None:
        self.epoch += 1
        self.batch_in_epoch = 0
        if self.epoch % self.cfg["train"]["val_every_epochs"] == 0:
            metrics = self.validate()
            self.last_val = metrics["val_loss"]
            self._log(metrics | {"epoch": self.epoch})
            tail = metrics.get("val_tail_loss")
            print(
                f"epoch {self.epoch} val_loss {self.last_val:.4f}"
                + (f" val_tail_loss {tail:.4f}" if tail is not None else "")
            )
            if self.last_val < self.best_val:
                self.best_val = self.last_val
                self.save_checkpoint("best.pt")
        if self.last_val is not None:  # every epoch, with the latest validation loss
            self.scheduler.step(self.last_val)
        if self.cfg["train"]["checkpoint_every_epoch"]:
            self.save_checkpoint()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CSPNet with classifier-free guidance.")
    parser.add_argument("--config", required=True, help="configs/train/<name>.yaml")
    parser.add_argument("--resume", action="store_true", help="continue from last.pt")
    parser.add_argument("--max-hours", type=float, help="override train.max_hours")
    parser.add_argument("--max-steps", type=int, help="override train.max_steps")
    args = parser.parse_args()
    overrides: dict[str, Any] = {}
    if args.max_hours is not None or args.max_steps is not None:
        overrides["train"] = {}
        if args.max_hours is not None:
            overrides["train"]["max_hours"] = args.max_hours
        if args.max_steps is not None:
            overrides["train"]["max_steps"] = args.max_steps
    cfg = load_config(args.config, **overrides)
    trainer = Trainer(cfg, resume=args.resume)
    reason = trainer.fit()
    print(
        f"stopped ({reason}) at epoch {trainer.epoch} step {trainer.step}; "
        f"checkpoints in {trainer.run_dir}"
    )


if __name__ == "__main__":
    main()
