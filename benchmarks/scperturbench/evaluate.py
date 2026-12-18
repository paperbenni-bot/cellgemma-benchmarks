"""Train the train-only decoder and evaluate a scPerturBench genetic slice."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from .config import (
    ARTIFACTS_DIR,
    REPORTS_DIR,
    SPLITS_DIR,
)
from .data import (
    condition_means,
    dense_x,
    get_gene_symbols,
    load_dataset,
)
from .datasets import get_dataset_spec
from .decoder import (
    build_training_instances,
    reconstruct_with_decoder,
    save_decoder,
    stage1_only_prediction,
    train_decoder,
)
from .generate import load_split, prepare_manifest
from .metrics import (
    aggregate_metrics,
    compute_deg_lists,
    evaluate_condition_pair,
)
from .prompts import save_json


def deterministic_rng_seed(*parts: str) -> int:
    raw = "|".join(parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % (2**32)


def synthetic_cells_from_mean(
    mean_expr: np.ndarray,
    cell_count: int,
    control_std: np.ndarray,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    safe_std = np.nan_to_num(control_std, nan=0.0, posinf=0.0, neginf=0.0)
    return rng.normal(
        loc=np.asarray(mean_expr, dtype=np.float64)[None, :],
        scale=safe_std[None, :],
        size=(cell_count, mean_expr.shape[0]),
    ).astype(np.float32)


def subsample_rows(x: np.ndarray, max_rows: int, seed: int) -> np.ndarray:
    if x.shape[0] <= max_rows:
        return x
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(x.shape[0], size=max_rows, replace=False))
    return x[idx]


def method_predictions(
    method: str,
    artifact_dir: Path,
    split: dict[str, Any],
    adata: ad.AnnData,
    gene_symbols: list[str],
    ctrl_mean: np.ndarray,
    baseline_expr: np.ndarray,
    decoder_train_genes: list[str],
    decoder_model: Any | None,
) -> dict[str, np.ndarray]:
    test_genes = list(split["test"])
    if method == "control":
        return {g: ctrl_mean.copy() for g in test_genes}
    if method in ("mean_shift_prompt_prior",):
        return {g: baseline_expr.copy() for g in test_genes}
    if method == "train_mean":
        train_means = condition_means(adata, list(split["train"]))
        avg = np.mean(np.stack([train_means[g] for g in split["train"]], axis=0), axis=0)
        return {g: avg.copy() for g in test_genes}
    if method in ("stage1_only", "cellgemma_decoder"):
        out: dict[str, np.ndarray] = {}
        for g in test_genes:
            path = artifact_dir / "generations" / "full" / f"{g}.json"
            if not path.exists():
                raise FileNotFoundError(f"missing full generation for test gene {g}: {path}")
            rec = json.loads(path.read_text(encoding="utf-8"))
            up = [str(x).upper() for x in rec.get("parsed_up", [])]
            down = [str(x).upper() for x in rec.get("parsed_down", [])]
            if method == "stage1_only":
                pred, _ = stage1_only_prediction(up, down, gene_symbols, baseline_expr)
            else:
                if decoder_model is None:
                    raise RuntimeError("decoder model missing")
                pred, _ = reconstruct_with_decoder(
                    decoder_model, up, down, gene_symbols, baseline_expr
                )
            out[g] = np.maximum(0.0, pred) if method == "stage1_only" else pred
        return out
    raise ValueError(f"unknown method: {method}")


def build_result_h5ad(
    adata: ad.AnnData,
    test_genes: list[str],
    imputed_by_gene: dict[str, np.ndarray],
    control_std: np.ndarray,
    out_path: Path,
) -> None:
    labels = adata.obs["perturbation"].astype(str).to_numpy()
    x_dense = dense_x(adata)
    var_df = pd.DataFrame(adata.var)
    ctrl_cells = x_dense[np.flatnonzero(labels == "control")].copy()
    obs_ctrl = pd.DataFrame(
        {
            "perturbation": ["control"] * ctrl_cells.shape[0],
            "Expcategory": ["control"] * ctrl_cells.shape[0],
        },
        index=[f"ctrl_{i}" for i in range(ctrl_cells.shape[0])],
    )
    parts = [ad.AnnData(X=ctrl_cells, obs=obs_ctrl, var=var_df.copy())]
    for gene in test_genes:
        idx = np.flatnonzero(labels == gene)
        truth = x_dense[idx].copy()
        n_cells = truth.shape[0]
        seed = deterministic_rng_seed("result_h5ad", gene)
        pred_cells = synthetic_cells_from_mean(
            imputed_by_gene[gene], n_cells, control_std, seed
        ).astype(np.float32)
        obs_stim = pd.DataFrame(
            {"perturbation": [gene] * n_cells, "Expcategory": ["stimulated"] * n_cells},
            index=[f"{gene}_stim_{i}" for i in range(n_cells)],
        )
        obs_imp = pd.DataFrame(
            {"perturbation": [gene] * n_cells, "Expcategory": ["imputed"] * n_cells},
            index=[f"{gene}_imp_{i}" for i in range(n_cells)],
        )
        parts.append(ad.AnnData(X=truth, obs=obs_stim, var=var_df.copy()))
        parts.append(ad.AnnData(X=pred_cells, obs=obs_imp, var=var_df.copy()))
    combined = ad.concat(parts, join="inner")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.write_h5ad(out_path)


def evaluate_method(
    method: str,
    predictions: dict[str, np.ndarray],
    adata: ad.AnnData,
    split: dict[str, Any],
    deg_lists: dict[str, dict[int, list[int]]],
    control_std: np.ndarray,
    dist_max_cells_100: int = 2000,
    dist_max_cells_5000: int = 150,
    wasserstein_max_cells: int = 300,
) -> dict[str, Any]:
    labels = adata.obs["perturbation"].astype(str).to_numpy()
    x_dense = dense_x(adata)
    ctrl_idx = np.flatnonzero(labels == "control")
    x_ctrl = x_dense[ctrl_idx]
    control_mean_all = x_ctrl.mean(axis=0, dtype=np.float64)
    per_condition: list[dict[str, Any]] = []
    aggregates: dict[str, Any] = {}
    for num_deg in (100, 5000):
        metrics_list = []
        max_cells = dist_max_cells_100 if num_deg == 100 else dist_max_cells_5000
        for gene in split["test"]:
            truth_idx = np.flatnonzero(labels == gene)
            truth = x_dense[truth_idx]
            n_cells = truth.shape[0]
            seed = deterministic_rng_seed(method, gene)
            pred_cells = synthetic_cells_from_mean(predictions[gene], n_cells, control_std, seed)
            gene_idx = np.asarray(deg_lists[gene][num_deg], dtype=np.int64)
            truth_sub = truth[:, gene_idx]
            pred_sub = pred_cells[:, gene_idx]
            truth_dist = subsample_rows(
                truth_sub, max_cells, deterministic_rng_seed("truth", gene, str(num_deg))
            )
            pred_dist = subsample_rows(
                pred_sub, max_cells, deterministic_rng_seed("pred", method, gene, str(num_deg))
            )
            pred_was: np.ndarray | None = None
            truth_was: np.ndarray | None = None
            if num_deg == 100:
                n_was = min(pred_dist.shape[0], truth_dist.shape[0], wasserstein_max_cells)
                pred_was = subsample_rows(
                    pred_dist,
                    wasserstein_max_cells,
                    deterministic_rng_seed("predwas", method, gene),
                )[:n_was]
                truth_was = subsample_rows(
                    truth_dist, wasserstein_max_cells, deterministic_rng_seed("truthwas", gene)
                )[:n_was]
            full_pred_delta = predictions[gene] - control_mean_all
            control_sub = control_mean_all[gene_idx][None, :]
            # MSE/Pearson/symKL use full cells; E-distance and Wasserstein use capped
            # subsamples (documented adaptation; Adamson top-100 cells are already <=2000).
            m_dist = evaluate_condition_pair(
                perturbation=gene,
                imputed=pred_sub,
                stimulated=truth_sub,
                control=control_sub,
                full_predicted_delta=full_pred_delta,
                true_deg_indices_full=deg_lists[gene][num_deg],
                num_deg=num_deg,
                compute_wasserstein=num_deg == 100,
                imputed_dist=pred_dist,
                stimulated_dist=truth_dist,
                wasserstein_x=pred_was,
                wasserstein_y=truth_was,
            )
            record = asdict(m_dist)
            metrics_list.append(record)
            per_condition.append(record)
        from .metrics import PerturbationMetrics

        typed_metrics = [
            PerturbationMetrics(
                perturbation=r["perturbation"],
                num_deg=r["num_deg"],
                mse=r["mse"],
                pearson_delta=r["pearson_delta"],
                pearson_distance=r["pearson_distance"],
                edistance=r["edistance"],
                sym_kldiv=r["sym_kldiv"],
                wasserstein=r["wasserstein"],
                deg_overlap_fraction=r["deg_overlap_fraction"],
                deg_jaccard=r["deg_jaccard"],
                n_imputed=r["n_imputed"],
                n_stimulated=r["n_stimulated"],
            )
            for r in metrics_list
        ]
        aggregates[str(num_deg)] = aggregate_metrics(typed_metrics)
    return {"method": method, "per_condition": per_condition, "aggregates": aggregates}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="adamson", choices=["adamson", "papalexi", "frangieh"])
    parser.add_argument("--split", type=Path, default=None)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--decoder-train-count", type=int, default=20)
    parser.add_argument("--generation-kind", default="full")
    parser.add_argument("--write-result-h5ad", action="store_true")
    args = parser.parse_args()
    spec = get_dataset_spec(args.dataset)
    split_path = args.split or (SPLITS_DIR / f"{spec.split_id}.json")
    split = load_split(split_path)
    h5ad_path = spec.h5ad_path(args.artifacts)
    adata = load_dataset(spec, h5ad_path)
    gene_symbols = get_gene_symbols(adata)
    prep = prepare_manifest(split_path, args.artifacts, args.decoder_train_count, spec)
    artifact_dir = args.artifacts / spec.split_id
    ctrl_mean = np.load(artifact_dir / "ctrl_mean.npy")
    baseline_expr = np.load(artifact_dir / "baseline_expr.npy")
    decoder_train_genes = prep["decoder_train_genes"]
    instances = build_training_instances(
        artifact_dir,
        decoder_train_genes,
        gene_symbols,
        baseline_expr,
        adata,
        kind=args.generation_kind,
    )
    val_conditions = set(sorted(decoder_train_genes)[-max(1, len(decoder_train_genes) // 5) :])
    model, train_report = train_decoder(instances, val_conditions=val_conditions)
    save_decoder(model, train_report, artifact_dir)
    (artifact_dir / "decoder" / "training_report.json").write_text(
        json.dumps(train_report, indent=2) + "\n", encoding="utf-8"
    )
    deg_cache = artifact_dir / "deg_lists.json"
    if deg_cache.exists():
        raw_deg = json.loads(deg_cache.read_text(encoding="utf-8"))
        deg_lists: dict[str, dict[int, list[int]]] = {
            gene: {int(k): [int(i) for i in idxs] for k, idxs in by_k.items()}
            for gene, by_k in raw_deg.items()
        }
    else:
        deg_lists = compute_deg_lists(adata, split["test"], top_k=(100, 5000))
        save_json(
            deg_cache,
            {gene: {str(k): idxs for k, idxs in by_k.items()} for gene, by_k in deg_lists.items()},
        )
    ctrl_idx = np.flatnonzero(adata.obs["perturbation"].astype(str).to_numpy() == "control")
    x_ctrl = dense_x(adata)[ctrl_idx]
    control_std = np.std(x_ctrl, axis=0)
    control_std = np.nan_to_num(control_std, nan=0.0)
    methods = [
        "control",
        "mean_shift_prompt_prior",
        "train_mean",
        "stage1_only",
        "cellgemma_decoder",
    ]
    results: dict[str, Any] = {
        "split_id": spec.split_id,
        "dataset": spec.display_name,
        "dataset_key": spec.key,
        "modality": spec.modality,
        "modality_caveat": spec.modality_caveat,
        "split_sha256": split["split_sha256"],
        "evaluated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "notes": {
            "metric_source": (
                "adapted scPerturBench calPerformance_genetic.py + pertpy Distance definitions"
            ),
            "deg_list": "Welch t-test top-k vs control computed from benchmark data (eval-only)",
            "cell_synthesis": (
                "Gaussian cells with predicted mean and control std "
                "(official generateExp analogue); seeded RNG"
            ),
            "subsampling": {
                "top100_distance_max_cells": 2000,
                "top5000_distance_max_cells": 150,
                "wasserstein_max_cells": 300,
            },
            "wasserstein": (
                "adapted entropic Sinkhorn on squared Euclidean cost; "
                "demonstrates trend, not upstream OTT bit-parity"
            ),
        },
        "decoder_training": train_report,
        "methods": {},
    }
    predictions_cache: dict[str, dict[str, np.ndarray]] = {}
    for method in methods:
        print(f"evaluating {method}...", flush=True)
        preds = method_predictions(
            method,
            artifact_dir,
            split,
            adata,
            gene_symbols,
            ctrl_mean,
            baseline_expr,
            decoder_train_genes,
            model if method == "cellgemma_decoder" else None,
        )
        predictions_cache[method] = preds
        res = evaluate_method(method, preds, adata, split, deg_lists, control_std)
        results["methods"][method] = res
        print(
            method,
            json.dumps(
                {k: v.get("pearson_delta", {}).get("mean") for k, v in res["aggregates"].items()}
            ),
            flush=True,
        )
    out_dir = REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / f"scperturbench_{spec.split_id}_metrics.json", results)
    rows = []
    for method, res in results["methods"].items():
        for k, agg in res["aggregates"].items():
            row = {"method": method, "num_deg": int(k), "n_conditions": agg["n_conditions"]}
            for metric in (
                "mse",
                "pearson_delta",
                "pearson_distance",
                "edistance",
                "sym_kldiv",
                "deg_overlap_fraction",
                "deg_jaccard",
            ):
                row[f"{metric}_mean"] = agg.get(metric, {}).get("mean")
                row[f"{metric}_std"] = agg.get(metric, {}).get("std")
            row["wasserstein_mean"] = agg.get("wasserstein", {}).get("mean")
            row["wasserstein_std"] = agg.get("wasserstein", {}).get("std")
            rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / f"scperturbench_{spec.split_id}_summary.csv", index=False)
    per_rows = []
    for method, res in results["methods"].items():
        for r in res["per_condition"]:
            row = {"method": method}
            row.update(r)
            per_rows.append(row)
    pd.DataFrame(per_rows).to_csv(
        out_dir / f"scperturbench_{spec.split_id}_per_condition.csv", index=False
    )
    if args.write_result_h5ad:
        build_result_h5ad(
            adata,
            split["test"],
            predictions_cache["cellgemma_decoder"],
            control_std,
            artifact_dir / "result_cellgemma_decoder.h5ad",
        )
    print(f"wrote {out_dir / f'scperturbench_{spec.split_id}_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
