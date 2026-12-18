"""Reproduce the scPerturBench GEARS simulation split and freeze its manifest."""

from __future__ import annotations

import hashlib
import json
import pickle
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    ARTIFACTS_DIR,
    DATASET_NAME,
    SCPERTURBENCH_SEED1_RESULTS_URL,
    SPLIT_ID,
    SPLIT_SEED,
    SPLITS_DIR,
    TRAIN_GENE_SET_SIZE,
    VAL_GENE_SET_SIZE,
)
from .data import (
    download_file,
    ensure_adamson_h5ad,
    ensure_gears_cache,
    get_target_genes,
    load_adamson,
    sha256_file,
)


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def allowed_target_genes(
    perturbations: list[str], gene2go_path: Path, essential_path: Path
) -> tuple[list[str], list[str]]:
    """Apply GEARS default perturbation-graph filter (essential genes intersected with gene2go)."""
    gene2go = _load_pickle(gene2go_path)
    essential = _load_pickle(essential_path)
    if not isinstance(gene2go, dict) or not isinstance(essential, np.ndarray):
        raise TypeError("unexpected GEARS cache types")
    allowed = {str(x) for x in essential.tolist()} & {str(k) for k in gene2go.keys()}
    keep = [p for p in perturbations if p in allowed]
    excluded = [p for p in perturbations if p not in allowed]
    return keep, excluded


def gears_simulation_split(
    allowed_genes: list[str],
    seed: int = 1,
    train_gene_set_size: float = 0.8,
    val_gene_set_size: float = 0.9,
) -> dict[str, list[str]]:
    """Replicate GEARS PertData.prepare_split('simulation', train_gene_set_size=.8).

    GEARS represents single perturbations as ``GENE+ctrl``; after filtering to the
    default perturbation graph (essential_all_data_pert_genes intersected with
    gene2go), the first call draws a train gene set of size
    ``int(n * train_gene_set_size)`` with ``np.random.seed(seed)``, the remainder
    is test. A second call on the training set draws ``int(n_train *
    val_gene_set_size)`` for train, remainder for val.
    """
    genes = np.unique(np.asarray(allowed_genes, dtype=str))
    if len(genes) == 0:
        raise ValueError("no allowed target genes")
    np.random.seed(seed)
    train_candidates = np.random.choice(genes, int(len(genes) * train_gene_set_size), replace=False)
    ood_genes = np.setdiff1d(genes, train_candidates)
    train_genes1 = sorted(str(x) for x in train_candidates.tolist())
    test_genes = sorted(str(x) for x in ood_genes.tolist())

    train_arr = np.unique(np.asarray(train_genes1, dtype=str))
    np.random.seed(seed)
    val_candidates = np.random.choice(
        train_arr, int(len(train_arr) * val_gene_set_size), replace=False
    )
    val_genes = np.setdiff1d(train_arr, val_candidates)
    train_genes = sorted(str(x) for x in val_candidates.tolist())
    val_genes_sorted = sorted(str(x) for x in val_genes.tolist())
    return {
        "train": train_genes,
        "val": val_genes_sorted,
        "test": test_genes,
    }


def canonical_split_hash(split: dict[str, Any]) -> str:
    payload = {k: split[k] for k in ("train", "val", "test")}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def official_adamson_seed1_test_genes(cache_dir: Path | None = None) -> list[str]:
    base = cache_dir or (ARTIFACTS_DIR / "reference")
    path = base / "all_dataset_genetic_seed1.csv"
    download_file(SCPERTURBENCH_SEED1_RESULTS_URL, path)
    import pandas as pd

    frame = pd.read_csv(path)
    subset = frame[(frame["DataSet"] == DATASET_NAME) & (frame["seed"] == SPLIT_SEED)]
    genes = sorted(str(x) for x in subset["perturb"].unique().tolist())
    return genes


def build_and_freeze_split() -> dict[str, Any]:
    h5ad_path = ensure_adamson_h5ad()
    gene2go_path, essential_path = ensure_gears_cache()
    adata = load_adamson(h5ad_path)
    targets = get_target_genes(adata)
    keep, excluded = allowed_target_genes(targets, gene2go_path, essential_path)
    split = gears_simulation_split(
        keep,
        seed=SPLIT_SEED,
        train_gene_set_size=TRAIN_GENE_SET_SIZE,
        val_gene_set_size=VAL_GENE_SET_SIZE,
    )
    official_test = official_adamson_seed1_test_genes()
    test_matches = split["test"] == official_test
    if not test_matches:
        raise RuntimeError(
            "reproduced test split does not match committed seed1 results: "
            f"{split['test']} vs {official_test}"
        )
    split_hash = canonical_split_hash(split)
    manifest: dict[str, Any] = {
        "benchmark": "scPerturBench",
        "dataset": DATASET_NAME,
        "split_id": SPLIT_ID,
        "split_type": "GEARS simulation (train_gene_set_size=0.8, val_gene_set_size=0.9)",
        "seed": SPLIT_SEED,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {
            "figshare_doi": "10.6084/m9.figshare.28147883",
            "zenodo_record": "14638780",
            "scperturbench_commit": "63fd9b95071b894c4f39c8f7eb2bd42ca9a70a77",
            "adamson_h5ad_sha256": sha256_file(h5ad_path),
            "adamson_h5ad_gz_sha256": (
                sha256_file(h5ad_path.parents[1] / "Adamson.h5ad.gz")
                if (h5ad_path.parents[1] / "Adamson.h5ad.gz").exists()
                else None
            ),
            "gene2go_all_sha256": sha256_file(gene2go_path),
            "essential_all_data_pert_genes_sha256": sha256_file(essential_path),
        },
        "preprocessing_filter": {
            "gears_default_pert_graph": (
                "essential_all_data_pert_genes intersected with gene2go_all"
            ),
            "excluded_genes": excluded,
            "n_target_genes_raw": len(targets),
            "n_target_genes_allowed": len(keep),
        },
        "counts": {
            "train": len(split["train"]),
            "val": len(split["val"]),
            "test": len(split["test"]),
        },
        "official_seed1_test_verification": {
            "matches_committed_results": test_matches,
            "test_genes": official_test,
        },
        "split_sha256": split_hash,
        "train": split["train"],
        "val": split["val"],
        "test": split["test"],
    }
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    out = SPLITS_DIR / f"{SPLIT_ID}.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return manifest
