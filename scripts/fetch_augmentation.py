"""Fetch the magnetic augmentation set from the Materials Project and merge it into mp_20_mp.

1. Query the MP summary endpoint for crystals with nsites <= 20, energy_above_hull <= 0.1
   eV/atom and total_magnetization_normalized_vol >= 0.05 muB/A^3, plus the method of each
   structure from the materials endpoint. Raw responses are cached in
   data/raw/augmentation_*.json.gz; MP is queried only when they do not exist.
2. Remove from the new crystals (never from MP-20), counting each rule:
   (a) material_id is in any MP-20 split (including IDs dropped from mp_20_mp);
   (b) structure matches a crystal in mp_20_mp train, val or test (StructureMatcher with the
       project's tolerances, within the same reduced formula);
   (c) duplicates within the new set (one kept per group: lowest e_above_hull);
   (d) contains an element that does not occur in mp_20_mp train.
3. Split the remaining crystals 60/20/20 at random (fixed seed) into train, val and test.
4. Write data/mp_20_mp/{train,val,test}.csv: the MP-20 rows (as written by
   scripts/build_mp20_mp.py) followed by the augmentation rows, with a `source` column
   (mp20 / aug). The MP-20 rows are taken from rows whose source is not "aug", so a rerun
   replaces the augmentation rows instead of adding them twice.
5. Report: drops per rule, rows per split, the fraction of crystals with magnetic density
   >= 0.05, 0.10 and 0.15 (MP-20 train, augmentation, combined train), and log-scale
   histograms in docs/figures/mag_density_histograms.png. Dropped IDs are listed in
   data/raw/augmentation_dropped.csv.

The API key is read from the MP_API_KEY environment variable only.

Usage:
    uv run --extra cpu python scripts/fetch_augmentation.py [--workers N]
"""

from __future__ import annotations

import argparse
import ast
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from build_mp20_mp import MATCHER, NEW_COLUMNS, OLD_COLUMNS, describe  # noqa: E402
from pymatgen.analysis.structure_matcher import StructureMatcher  # noqa: E402
from pymatgen.core import Structure  # noqa: E402
from tqdm import tqdm  # noqa: E402

SPLITS = ("train", "val", "test")
FRACTIONS = {"train": 0.6, "val": 0.2, "test": 0.2}
SEED = 0
THRESHOLDS = (0.05, 0.10, 0.15)
SUMMARY_FIELDS = [
    "material_id",
    "structure",
    "nsites",
    "energy_above_hull",
    "formation_energy_per_atom",
    "band_gap",
    "total_magnetization_normalized_vol",
    "total_magnetization",
    "is_magnetic",
    "ordering",
]
CHUNK = 500


def plain(value: object) -> object:
    """Convert MP's enum and ID types to plain JSON values."""
    if value is None or isinstance(value, bool | int | float | dict):
        return value
    return getattr(value, "value", str(value))


def cached_query(path: Path, query) -> dict:
    """Return the cached JSON at `path`, or run `query()` once and cache its result."""
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    result = query()
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(result, f)
    return result


def query_summary() -> dict:
    """All MP crystals passing the augmentation filters, with structures."""
    from mp_api.client import MPRester

    with MPRester(api_key=os.environ["MP_API_KEY"], mute_progress_bars=True) as mpr:
        docs = mpr.materials.summary.search(
            num_sites=(1, 20),
            energy_above_hull=(0, 0.1),
            total_magnetization_normalized_vol=(0.05, 1000),
            deprecated=False,
            fields=SUMMARY_FIELDS,
        )
        records = []
        for d in docs:
            r = {f: plain(getattr(d, f, None)) for f in SUMMARY_FIELDS if f != "structure"}
            r["structure"] = d.structure.as_dict()
            records.append(r)
        return {"db_version": mpr.db_version, "records": records}


def query_run_types(ids: list[str]) -> dict:
    """Calculation method (r2SCAN, GGA, ...) of each material's structure."""
    from mp_api.client import MPRester

    out = {}
    with MPRester(api_key=os.environ["MP_API_KEY"], mute_progress_bars=True) as mpr:
        for start in range(0, len(ids), CHUNK):
            for d in mpr.materials.search(
                material_ids=ids[start : start + CHUNK],
                fields=["material_id", "origins", "run_types"],
            ):
                origin = next((o for o in d.origins if o.name == "structure"), None)
                task = str(origin.task_id) if origin is not None else None
                run_types = {str(k): plain(v) for k, v in (d.run_types or {}).items()}
                out[str(d.material_id)] = run_types.get(task)
    return {"run_types": out}


def screen_formula(args: tuple[list[str], list[str], list[str]]) -> tuple[dict, list[list[str]]]:
    """For one reduced formula: which new crystals match an existing one (rule b), and the
    groups of matching new crystals among the rest (rule c)."""
    import warnings

    warnings.filterwarnings("ignore")
    new_ids, new_cifs, old_cifs = args
    matcher = StructureMatcher(**MATCHER)
    new = [Structure.from_str(c, fmt="cif") for c in new_cifs]
    old = [Structure.from_str(c, fmt="cif") for c in old_cifs]
    matched_old = {}
    for i, s in enumerate(new):
        for j, t in enumerate(old):
            if matcher.fit(s, t):
                matched_old[new_ids[i]] = j
                break
    rest = [i for i in range(len(new)) if new_ids[i] not in matched_old]
    parent = {i: i for i in rest}

    def root(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for a, i in enumerate(rest):
        for j in rest[a + 1 :]:
            if root(i) != root(j) and matcher.fit(new[i], new[j]):
                parent[root(j)] = root(i)
    groups: dict[int, list[str]] = {}
    for i in rest:
        groups.setdefault(root(i), []).append(new_ids[i])
    return matched_old, [g for g in groups.values() if len(g) > 1]


def fraction_table(name: str, values: pd.Series) -> str:
    cells = "  ".join(
        f">= {t:.2f}: {(values >= t).sum():5d} ({(values >= t).mean():6.2%})" for t in THRESHOLDS
    )
    return f"  {name:22s} n={len(values):6d}  {cells}"


def plot_histograms(mp20: pd.Series, aug: pd.Series, path: Path) -> None:
    """Magnetic density histograms (log count axis), MP-20 train and augmentation set."""
    color, ink, muted = "#257de0", "#191919", "#666666"
    bins = np.linspace(0, max(mp20.max(), aug.max()), 61)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for ax, values, title in (
        (axes[0], mp20, f"mp_20_mp train, MP-20 rows (n = {len(mp20):,})"),
        (axes[1], aug, f"Augmentation set, after removal (n = {len(aug):,})"),
    ):
        ax.hist(values, bins=bins, color=color, edgecolor="white", linewidth=1)
        ax.set_yscale("log")
        ax.set_title(title, color=ink, fontsize=11, loc="left")
        ax.set_xlabel("magnetic density (muB / Å³)", color=muted)
        ax.set_ylabel("crystals (log scale)", color=muted)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bbbbbb")
        ax.tick_params(colors=muted)
        ax.axvline(0.05, color=muted, linestyle="--", linewidth=1)
    axes[0].text(0.052, axes[0].get_ylim()[1] * 0.5, "0.05", color=muted, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--figures", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    raw = args.root / "raw"

    # The existing MP-20 rows of mp_20_mp (augmentation rows from an earlier run removed).
    base = {}
    for split in SPLITS:
        part = pd.read_csv(args.root / "mp_20_mp" / f"{split}.csv", index_col=0)
        if "source" in part.columns:
            part = part[part["source"] != "aug"]
        base[split] = part.assign(source="mp20")
    existing = pd.concat([base[s].assign(split=s) for s in SPLITS], ignore_index=True)

    summary = cached_query(raw / "augmentation_summary.json.gz", query_summary)
    print(f"MP database version: {summary['db_version']}")
    new = pd.DataFrame(summary["records"])
    print(f"Crystals passing the filters: {len(new)}")
    run_types = cached_query(
        raw / "augmentation_run_types.json.gz", lambda: query_run_types(sorted(new["material_id"]))
    )["run_types"]
    dropped = []

    # (a) IDs in any MP-20 split
    mp20_ids = set()
    for split in SPLITS:
        mp20_ids |= set(
            pd.read_csv(args.root / "mp_20" / f"{split}.csv", usecols=["material_id"])[
                "material_id"
            ]
        )
    rule_a = new["material_id"].isin(mp20_ids)
    dropped += [(m, "(a) ID in MP-20", "") for m in new.loc[rule_a, "material_id"]]
    new = new[~rule_a].reset_index(drop=True)

    # Columns as in mp_20_mp (also gives the reduced formula used by rules b and c).
    records = [
        {
            "material_id": r.material_id,
            "structure": r.structure,
            "structure_run_type": run_types.get(r.material_id),
        }
        for r in new.itertuples()
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        described = pd.DataFrame(
            tqdm(pool.map(describe, records, chunksize=32), total=len(records), desc="cells")
        )
    new = new.drop(columns=["structure", "nsites"]).merge(described, on="material_id")
    new = new.rename(columns={"energy_above_hull": "e_above_hull"})

    # (b) matches to existing crystals and (c) duplicates within the new set
    jobs, formulas = [], []
    for formula, group in new.groupby("pretty_formula"):
        old_cifs = existing.loc[existing["pretty_formula"] == formula, "cif"].tolist()
        jobs.append((group["material_id"].tolist(), group["cif"].tolist(), old_cifs))
        formulas.append(formula)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(
            tqdm(pool.map(screen_formula, jobs, chunksize=4), total=len(jobs), desc="matching")
        )
    hull = new.set_index("material_id")["e_above_hull"].fillna(float("inf"))
    remove = set()
    for formula, (matched_old, groups) in zip(formulas, results, strict=True):
        old_ids = existing.loc[existing["pretty_formula"] == formula, "material_id"].tolist()
        for m, j in matched_old.items():
            remove.add(m)
            dropped.append((m, "(b) matches mp_20_mp crystal", old_ids[j]))
        for group in groups:
            keep = min(group, key=lambda m: (hull[m], m))
            for m in group:
                if m != keep:
                    remove.add(m)
                    dropped.append((m, "(c) duplicate within new set", keep))
    new = new[~new["material_id"].isin(remove)].reset_index(drop=True)

    # (d) elements not present in mp_20_mp train
    train_elements = {el for els in base["train"]["elements"] for el in ast.literal_eval(els)}
    rule_d = new["elements"].map(lambda els: not set(ast.literal_eval(els)) <= train_elements)
    dropped += [(m, "(d) element not in train", "") for m in new.loc[rule_d, "material_id"]]
    new = new[~rule_d].reset_index(drop=True)

    # 60/20/20 split with a fixed seed
    order = np.random.default_rng(SEED).permutation(len(new))
    n_train = round(FRACTIONS["train"] * len(new))
    n_val = round(FRACTIONS["val"] * len(new))
    assignment = np.empty(len(new), dtype=object)
    assignment[order[:n_train]] = "train"
    assignment[order[n_train : n_train + n_val]] = "val"
    assignment[order[n_train + n_val :]] = "test"
    new["split"] = assignment
    new["Unnamed: 0"] = pd.NA  # MP-20's original index: none for new crystals
    new["source"] = "aug"

    columns = OLD_COLUMNS + NEW_COLUMNS + ["source"]
    out_dir = args.root / "mp_20_mp"
    for split in SPLITS:
        merged = pd.concat(
            [base[split][columns], new.loc[new["split"] == split, columns]], ignore_index=True
        )
        assert not merged["material_id"].duplicated().any()
        merged.to_csv(out_dir / f"{split}.csv")
    pd.DataFrame(dropped, columns=["material_id", "rule", "matched_material_id"]).to_csv(
        raw / "augmentation_dropped.csv", index=False
    )

    print("\nDropped from the new set, per rule (applied in order):")
    print(pd.Series([d[1] for d in dropped]).value_counts().sort_index().to_string())
    print(f"\nAugmentation crystals kept: {len(new)}")
    print(f"{'split':5s} {'mp20':>6s} {'aug':>6s} {'total':>6s}")
    for split in SPLITS:
        a = (new["split"] == split).sum()
        print(f"{split:5s} {len(base[split]):6d} {a:6d} {len(base[split]) + a:6d}")

    density = "total_magnetization_normalized_vol"
    mp20_train = base["train"][density]
    aug_train = new.loc[new["split"] == "train", density]
    print("\nMagnetic density (muB/A^3):")
    print(fraction_table("MP-20 rows of train", mp20_train))
    print(fraction_table("augmentation (all)", new[density]))
    print(fraction_table("combined train", pd.concat([mp20_train, aug_train])))
    figure = args.figures / "mag_density_histograms.png"
    plot_histograms(mp20_train, new[density], figure)
    print(f"\nSaved {figure}")


if __name__ == "__main__":
    main()
