"""Data acquisition and AnnData inspection for Adamson."""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np

from .config import (
    ARTIFACTS_DIR,
    GEARS_ESSENTIAL_PERT_GENES_URL,
    GEARS_GENE2GO_URL,
)
from .datasets import ADAMSON, DatasetSpec


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as out:
        shutil.copyfileobj(response, out)
    tmp.replace(dest)
    return dest


def ensure_gears_cache(cache_dir: Path | None = None) -> tuple[Path, Path]:
    base = cache_dir or (ARTIFACTS_DIR / "gears_cache")
    base.mkdir(parents=True, exist_ok=True)
    gene2go = base / "gene2go_all.pkl"
    essential = base / "essential_all_data_pert_genes.pkl"
    download_file(GEARS_GENE2GO_URL, gene2go)
    download_file(GEARS_ESSENTIAL_PERT_GENES_URL, essential)
    return gene2go, essential


def ensure_dataset_h5ad(spec: DatasetSpec = ADAMSON, artifacts_dir: Path | None = None) -> Path:
    base = artifacts_dir or ARTIFACTS_DIR
    gz_path = spec.gz_path(base)
    h5ad_path = spec.h5ad_path(base)
    if h5ad_path.exists() and h5ad_path.stat().st_size > 0:
        return h5ad_path
    download_file(spec.figshare_url, gz_path)
    h5ad_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = h5ad_path.with_suffix(".h5ad.tmp")
    with gzip.open(gz_path, "rb") as src, tmp.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    tmp.replace(h5ad_path)
    return h5ad_path


def ensure_adamson_h5ad(artifacts_dir: Path | None = None) -> Path:
    return ensure_dataset_h5ad(ADAMSON, artifacts_dir)


def load_dataset(spec: DatasetSpec = ADAMSON, path: Path | None = None) -> ad.AnnData:
    h5ad_path = path or ensure_dataset_h5ad(spec)
    adata = ad.read_h5ad(h5ad_path)
    if not isinstance(adata, ad.AnnData):
        raise TypeError("expected AnnData")
    return adata


def load_adamson(path: Path | None = None) -> ad.AnnData:
    return load_dataset(ADAMSON, path)


def load_kg_sentences(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)
    return {str(k): str(v) for k, v in data.items()}


def as_dense(matrix: Any) -> np.ndarray:
    if hasattr(matrix, "toarray"):
        return np.asarray(matrix.toarray(), dtype=np.float32)
    return np.asarray(matrix, dtype=np.float32)


def dense_x(adata: ad.AnnData) -> np.ndarray:
    return as_dense(adata.X)


def get_target_genes(adata: ad.AnnData) -> list[str]:
    perts = adata.obs["perturbation"].astype(str)
    return sorted(p for p in perts.unique() if p != "control")


def get_gene_symbols(adata: ad.AnnData) -> list[str]:
    symbols = [str(v).upper() for v in adata.var_names]
    if len(set(symbols)) != len(symbols):
        raise ValueError("uppercased gene symbols are not unique")
    return symbols


def get_condition_counts(adata: ad.AnnData) -> dict[str, int]:
    values = adata.obs["perturbation"].astype(str).value_counts()
    return {str(k): int(v) for k, v in values.items()}


def condition_index(adata: ad.AnnData, condition: str) -> np.ndarray:
    labels = adata.obs["perturbation"].astype(str).to_numpy()
    return np.flatnonzero(labels == condition)


def condition_mean(adata: ad.AnnData, condition: str) -> np.ndarray:
    idx = condition_index(adata, condition)
    if idx.size == 0:
        raise KeyError(f"unknown condition: {condition}")
    x = dense_x(adata)
    return x[idx].astype(np.float64).mean(axis=0)


def control_mean(adata: ad.AnnData) -> np.ndarray:
    return condition_mean(adata, "control")


def condition_means(adata: ad.AnnData, conditions: list[str]) -> dict[str, np.ndarray]:
    return {c: condition_mean(adata, c) for c in conditions}


def train_mean_shift(adata: ad.AnnData, train_genes: list[str]) -> np.ndarray:
    """Equal-weight mean of per-perturbation deltas over training perturbations only."""
    ctrl = control_mean(adata)
    deltas = [condition_mean(adata, gene) - ctrl for gene in train_genes]
    if not deltas:
        raise ValueError("train_genes must not be empty")
    return np.asarray(np.mean(np.stack(deltas, axis=0), axis=0), dtype=np.float64)


def preflight(adata: ad.AnnData, kg: dict[str, str], target_genes: list[str]) -> dict[str, Any]:
    symbols = get_gene_symbols(adata)
    counts = get_condition_counts(adata)
    kg_missing_targets = [g for g in target_genes if g.upper() not in kg]
    kg_missing_vars = [g for g in symbols if g not in kg]
    var_uppercase = [str(v) for v in adata.var_names if str(v) != str(v).upper()]
    x_norm = getattr(adata, "layers", None) is not None and "logNor" in adata.layers
    return {
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "n_target_genes": len(target_genes),
        "n_controls": int(counts.get("control", 0)),
        "target_genes": target_genes,
        "control_mean_sum": float(control_mean(adata).sum()),
        "x_is_logNor": bool(x_norm),
        "n_hvg5000": int(np.asarray(adata.var["highly_variable_5000"]).sum())
        if "highly_variable_5000" in adata.var
        else None,
        "var_symbols_uppercase": len(symbols),
        "var_symbols_unique_after_upper": len(set(symbols)) == len(symbols),
        "var_names_not_uppercase_count": len(var_uppercase),
        "var_names_not_uppercase_sample": var_uppercase[:20],
        "kg_keys": len(kg),
        "kg_missing_targets": kg_missing_targets,
        "kg_missing_var_count": len(kg_missing_vars),
        "kg_missing_var_sample": kg_missing_vars[:20],
    }
