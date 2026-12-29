"""Tests for train.py: resume, checkpoints, label dropout and stopping."""

from pathlib import Path

import pytest
import torch

from diffcsp_lite.train import EMA, Trainer, load_config, load_for_sampling, p_num_atoms

FIXTURE = Path(__file__).parent / "fixtures" / "mp_20_mp_val32.csv"
_CACHE: dict[str, Path] = {}


@pytest.fixture(scope="module", autouse=True)
def shared_cache(tmp_path_factory):
    """Preprocess the fixture CIFs once for the whole module."""
    _CACHE["dir"] = tmp_path_factory.mktemp("cache")


def tiny_config(tmp_path: Path, **train) -> dict:
    """A tiny model on the 32-crystal mp_20_mp fixture (labelled), on CPU, no wandb."""
    return load_config(
        None,
        run="test",
        checkpoint_dir=str(tmp_path / "checkpoints"),
        device="cpu",
        data={
            "dataset": "mp_20_mp",
            "train_csv": str(FIXTURE),
            "val_csv": str(FIXTURE),
            "cache_dir": str(_CACHE.get("dir", tmp_path / "cache")),
            "batch_size": 4,
            "val_batch_size": 16,
            "preprocess_workers": 1,
        },
        model={"hidden_dim": 32, "num_layers": 2, "time_dim": 16, "num_freqs": 8, "num_rbf": 8},
        diffusion={"timesteps": 50},
        train={"log_every_steps": 1000, "checkpoint_minutes": 1e9, **train},
        wandb={"mode": "disabled"},
    )


def collect(trainer: Trainer) -> list[float]:
    losses: list[float] = []
    trainer.fit(on_step=lambda step, logged: losses.append(logged["loss"]))
    return losses


def test_resume_continues_exactly(tmp_path):
    cfg = tiny_config(tmp_path, max_steps=3)
    first = Trainer(cfg)
    collect(first)  # 3 steps, then last.pt
    saved = tmp_path / "after3.pt"
    saved.write_bytes((first.run_dir / "last.pt").read_bytes())
    first.cfg["train"]["max_steps"] = 5
    continued = collect(first)  # steps 4 and 5 without reloading

    second = Trainer(tiny_config(tmp_path, max_steps=5), resume_from=saved)
    assert second.step == 3 and second.batch_in_epoch == 3
    resumed = collect(second)
    assert len(continued) == len(resumed) == 2
    # Equal up to float rounding: CPU scatter-adds are multi-threaded, so even two fresh runs
    # differ in the last digits; resuming adds nothing beyond that.
    assert resumed == pytest.approx(continued, rel=1e-5)


def test_resume_across_an_epoch_boundary_and_validation(tmp_path):
    # 32 crystals / batch 4 = 8 steps per epoch; validate every epoch.
    cfg = tiny_config(tmp_path, max_steps=6, val_every_epochs=1)
    first = Trainer(cfg)
    collect(first)
    saved = tmp_path / "after6.pt"
    saved.write_bytes((first.run_dir / "last.pt").read_bytes())
    first.cfg["train"]["max_steps"] = 12
    continued = collect(first)
    second = Trainer(tiny_config(tmp_path, max_steps=12, val_every_epochs=1), resume_from=saved)
    assert collect(second) == pytest.approx(continued, rel=1e-5)
    assert second.epoch == 1 and second.last_val is not None
    assert (second.run_dir / "best.pt").exists()


def test_checkpoint_contents_and_atomic_write(tmp_path):
    trainer = Trainer(tiny_config(tmp_path, max_steps=2))
    trainer.fit()
    files = sorted(p.name for p in trainer.run_dir.iterdir())
    assert files == ["last.pt"]  # no temporary file left behind
    state = torch.load(trainer.run_dir / "last.pt", weights_only=False)
    for key in (
        "model",
        "ema",
        "optimizer",
        "scheduler",
        "epoch",
        "step",
        "rng",
        "config",
        "p_num_atoms",
        "y_scale",
    ):
        assert key in state
    assert set(state["rng"]) == {"python", "numpy", "torch", "cuda", "noise"}
    assert state["step"] == 2 and state["y_scale"] == 0.25
    assert state["p_num_atoms"].sum().item() == pytest.approx(1.0)


def test_load_for_sampling_picks_ema_or_raw_weights(tmp_path):
    trainer = Trainer(tiny_config(tmp_path, max_steps=2))
    trainer.fit()
    path = trainer.run_dir / "last.pt"
    state = torch.load(path, weights_only=False)
    for weights, key in (("ema", "ema"), ("raw", "model")):
        model = load_for_sampling(path, weights=weights)[0]
        for name, tensor in model.state_dict().items():
            assert torch.equal(tensor, state[key][name])
    assert any(not torch.equal(state["ema"][k], state["model"][k]) for k in state["model"])
    with pytest.raises(ValueError):
        load_for_sampling(path, weights="best")


def test_label_dropout_only_where_labels_exist(tmp_path):
    trainer = Trainer(tiny_config(tmp_path, max_steps=1, label_dropout=0.5))
    masks = []
    original = trainer.diffusion.loss

    def spy(model, batch, y, cond_mask, generator=None):
        masks.append((batch["has_y"].clone(), cond_mask.clone()))
        return original(model, batch, y, cond_mask, generator)

    trainer.diffusion.loss = spy
    batch = trainer.collate(trainer.train_records[:16])
    batch["has_y"][:4] = False  # pretend four crystals are unlabelled
    for _ in range(20):
        trainer.train_step(batch)
    has_y = torch.cat([h for h, _ in masks])
    cond = torch.cat([c for _, c in masks])
    assert not cond[~has_y].any()  # never conditioned without a label
    assert 0.3 < cond[has_y].float().mean().item() < 0.7  # about half dropped at p = 0.5


def test_unlabelled_config_has_no_labels(tmp_path):
    cfg = tiny_config(tmp_path, max_steps=1)
    cfg["data"]["labels"] = False
    trainer = Trainer(cfg)
    batch = trainer.collate(trainer.train_records[:4])
    assert not batch["has_y"].any() and trainer.tail_records == []


def test_stops_on_max_hours(tmp_path):
    trainer = Trainer(tiny_config(tmp_path, max_hours=0.0))
    assert trainer.fit() == "max_hours"
    assert trainer.step == 1 and (trainer.run_dir / "last.pt").exists()


def test_ema_moves_towards_the_weights():
    model = torch.nn.Linear(2, 2)
    ema = EMA(model, decay=0.9)
    with torch.no_grad():
        model.weight.add_(1.0)
    before = ema.module.weight.clone()
    ema.update(model)
    torch.testing.assert_close(ema.module.weight, before + 0.1 * (model.weight - before))


def test_p_num_atoms():
    p = p_num_atoms([{"num_atoms": 2}, {"num_atoms": 2}, {"num_atoms": 4}, {"num_atoms": 1}])
    torch.testing.assert_close(p, torch.tensor([0, 0.25, 0.5, 0, 0.25], dtype=torch.float64))


def test_unknown_config_key_rejected():
    with pytest.raises(ValueError, match="unknown config key"):
        load_config(None, train={"learning_rate": 1e-3})
