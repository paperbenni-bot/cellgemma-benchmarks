"""Compute simple train-only baselines and compare with committed scPerturBench rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import ARTIFACTS_DIR, REPORTS_DIR, SPLITS_DIR
from .data import dense_x, get_gene_symbols, load_dataset
from .datasets import get_dataset_spec
from .evaluate import evaluate_method
from .generate import load_split
from .metrics import compute_deg_lists
from .prompts import save_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="adamson", choices=["adamson", "papalexi", "frangieh"])
    parser.add_argument("--artifacts", default=str(ARTIFACTS_DIR))
    args = parser.parse_args()
    spec = get_dataset_spec(args.dataset)
    artifacts_dir = Path(args.artifacts)
    split = load_split(SPLITS_DIR / f"{spec.split_id}.json")
    artifact_dir = artifacts_dir / spec.split_id
    adata = load_dataset(spec, spec.h5ad_path(artifacts_dir))
    _ = get_gene_symbols(adata)
    ctrl_mean = np.load(artifact_dir / "ctrl_mean.npy")
    baseline_expr = np.load(artifact_dir / "baseline_expr.npy")
    labels = adata.obs["perturbation"].astype(str).to_numpy()
    x_dense = dense_x(adata)
    ctrl_idx = np.flatnonzero(labels == "control")
    control_std = np.nan_to_num(np.std(x_dense[ctrl_idx], axis=0), nan=0.0)
    deg_cache = artifact_dir / "deg_lists.json"
    if deg_cache.exists():
        raw = json.loads(deg_cache.read_text(encoding="utf-8"))
        deg_lists: dict[str, dict[int, list[int]]] = {
            g: {int(k): [int(i) for i in v] for k, v in d.items()} for g, d in raw.items()
        }
    else:
        deg_lists = compute_deg_lists(adata, split["test"], top_k=(100, 5000))
        save_json(
            deg_cache,
            {g: {str(k): v for k, v in d.items()} for g, d in deg_lists.items()},
        )
    train_means = {
        g: np.asarray(x_dense[np.flatnonzero(labels == g)], dtype=np.float64).mean(axis=0)
        for g in split["train"]
    }
    train_mean_expr = np.mean(np.stack([train_means[g] for g in split["train"]], axis=0), axis=0)
    predictions: dict[str, dict[str, np.ndarray]] = {
        "control": {g: ctrl_mean.copy() for g in split["test"]},
        "mean_shift_prompt_prior": {g: baseline_expr.copy() for g in split["test"]},
        "train_mean": {g: train_mean_expr.copy() for g in split["test"]},
    }
    results: dict[str, Any] = {}
    for method, preds in predictions.items():
        print("evaluating baseline", method, flush=True)
        res = evaluate_method(method, preds, adata, split, deg_lists, control_std)
        results[method] = res["aggregates"]
    reference_path = artifacts_dir / "reference" / "all_dataset_genetic_seed1.csv"
    reference = pd.read_csv(reference_path)
    ref = reference[
        (reference["DataSet"] == spec.reference_dataset_name) & (reference["seed"] == 1)
    ]
    comparison: dict[str, Any] = {}
    official_names = {
        "control": "baseControl",
        "train_mean": "trainMean",
        "mean_shift_prompt_prior": None,
    }
    for method in predictions:
        ref_method = official_names.get(method)
        if ref_method is None:
            continue
        for num_deg in (100, 5000):
            ours = results[method][str(num_deg)]
            comp: dict[str, Any] = {}
            for official_metric, our_metric in (
                ("mse", "mse"),
                ("pearson_distance", "pearson_delta"),
                ("edistance", "edistance"),
                ("sym_kldiv", "sym_kldiv"),
            ):
                sub = ref[
                    (ref["method"] == ref_method)
                    & (ref["metric"] == official_metric)
                    & (ref["DEG"] == num_deg)
                ]
                if sub.empty:
                    continue
                comp[official_metric] = {
                    "our_mean": ours.get(our_metric, {}).get("mean"),
                    "official_rows_mean": float(sub["performance"].mean()),
                    "n_official_rows": int(len(sub)),
                }
            if num_deg == 100:
                sub = ref[
                    (ref["method"] == ref_method)
                    & (ref["metric"] == "wasserstein")
                    & (ref["DEG"] == num_deg)
                ]
                if not sub.empty:
                    comp["wasserstein"] = {
                        "our_mean": ours.get("wasserstein", {}).get("mean"),
                        "official_rows_mean": float(sub["performance"].mean()),
                    }
            comparison[f"{method}_deg{num_deg}"] = comp
    official = sorted(ref["perturb"].unique().tolist())
    output = {
        "split_id": spec.split_id,
        "dataset": spec.display_name,
        "split_sha256": split["split_sha256"],
        "official_seed1_test_genes": official,
        "reference_rows_available": len(ref),
        "baseline_aggregates": results,
        "comparison": comparison,
        "notes": {
            "pearson_note": (
                "scPerturBench Results/all_dataset 'cor'/pearson_distance values appear to be "
                "Pearson correlation coefficients (negative values occur); our pearson_delta "
                "is correlation, our pearson_distance = 1 - correlation."
            ),
            "synthetic_draws": (
                "Our synthetic cells use seeded RNG; official generateExp was unseeded."
            ),
            "deg_lists": (
                "Our DEG lists use Welch t-test on benchmark cells; upstream used scanpy t-test."
            ),
            "transport": (
                "Our Wasserstein is adapted Sinkhorn on <=300 cells vs upstream OTT on <=2000."
            ),
        },
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json(REPORTS_DIR / f"scperturbench_{spec.split_id}_baseline_verification.json", output)
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
