"""scripts/evaluate_generation.py end to end: three test crystals scored against themselves."""

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

from diffcsp_lite.eval import build_structure

ROOT = Path(__file__).parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "mp_20_mp_val32.csv"


def load_script():
    spec = importlib.util.spec_from_file_location(
        "evaluate_generation", ROOT / "scripts" / "evaluate_generation.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reference_filters_by_source():
    script = load_script()
    df = pd.read_csv(FIXTURE)
    assert len(script.load_reference(FIXTURE, "all")) == len(df)
    assert len(script.load_reference(FIXTURE, "mp20")) == (df["source"] == "mp20").sum()


def test_script_scores_test_crystals_against_themselves(tmp_path, monkeypatch):
    script = load_script()
    csv = tmp_path / "test.csv"
    pd.read_csv(FIXTURE).query("source == 'mp20'").head(3).to_csv(csv, index=False)
    crystals = []
    for s in script.load_reference(csv, "mp20"):
        crystals.append(
            {
                "atom_types": torch.tensor(s.atomic_numbers),
                "frac_coords": torch.tensor(s.frac_coords, dtype=torch.float32),
                "lattice": torch.tensor(s.lattice.matrix, dtype=torch.float32),
            }
        )
    assert all(build_structure(**{k: c[k] for k in c}) for c in crystals)
    samples = tmp_path / "samples.pt"
    torch.save({"crystals": crystals, "w": 0.0, "target": None, "seed": 0}, samples)

    argv = ["x", "--samples", str(samples), "--test_csv", str(csv), "--n_samples", "2"]
    monkeypatch.setattr(sys, "argv", [*argv, "--workers", "1"])
    script.main()
    report = json.loads((tmp_path / "metrics.json").read_text())
    m = report["metrics"]
    assert m["struct_valid"] == 1.0
    assert m["cov_recall"] == 1.0  # every reference crystal has itself among the generated
    assert m["wdist_num_elems"] == pytest.approx(0.0, abs=0.5)
    assert report["diagnostics"]["not_constructed"] == 0.0
