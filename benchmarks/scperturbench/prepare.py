"""Preflight, split freeze, and pre-registration for the Adamson seed-1 slice."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import (
    ARTIFACTS_DIR,
    GENERATION_MAX_TOKENS_FULL,
    GENERATION_TEMPERATURE,
    GENERATION_TOP_K,
    GENERATION_TOP_P,
    KG_SENTENCES_PATH,
    MODEL_ID,
    REPORTS_DIR,
    SPLIT_ID,
    SPLITS_DIR,
)
from .data import load_adamson, load_kg_sentences, preflight, sha256_file
from .generate import DEFAULT_TRAIN_DECODER_COUNT, prepare_manifest
from .split import build_and_freeze_split


def main() -> None:
    split_manifest = build_and_freeze_split()
    split_path = SPLITS_DIR / f"{SPLIT_ID}.json"
    h5ad_path = ARTIFACTS_DIR / "adamson" / "Adamson.h5ad"
    adata = load_adamson(h5ad_path)
    kg = load_kg_sentences(KG_SENTENCES_PATH)
    target_genes = sorted(
        str(p) for p in adata.obs["perturbation"].astype(str).unique() if p != "control"
    )
    preflight_info = preflight(adata, kg, target_genes)
    prep = prepare_manifest(split_path, ARTIFACTS_DIR, DEFAULT_TRAIN_DECODER_COUNT)
    artifact_dir = ARTIFACTS_DIR / SPLIT_ID
    save_path = artifact_dir / "preflight.json"
    save_path.write_text(
        json.dumps(
            {
                "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "h5ad_path": str(h5ad_path),
                "h5ad_sha256": sha256_file(h5ad_path),
                "preflight": preflight_info,
                "split_path": str(split_path),
                "split_sha256": split_manifest["split_sha256"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    plan: dict[str, Any] = {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "preregistration": "frozen before Stage-1 generation",
        "split_id": SPLIT_ID,
        "split_path": str(split_path.relative_to(Path(__file__).resolve().parents[2])),
        "split_sha256": split_manifest["split_sha256"],
        "dataset_sha256": sha256_file(h5ad_path),
        "model": MODEL_ID,
        "stage1_settings": {
            "temperature": GENERATION_TEMPERATURE,
            "top_p": GENERATION_TOP_P,
            "top_k": GENERATION_TOP_K,
            "max_new_tokens_full": GENERATION_MAX_TOKENS_FULL,
            "draws_per_condition_first_slice": 1,
            "stop": ["<turn|>", "<eos>"],
            "bifrost_url": "http://127.0.0.1:8081/v1/completions",
        },
        "targets": {
            "test_perturbations": split_manifest["test"],
            "decoder_train_perturbations": prep["decoder_train_genes"],
            "decoder_train_selection": (
                "first 20 alphabetically from GEARS seed-1 train split (deterministic)"
            ),
            "n_decoder_train_conditions": len(prep["decoder_train_genes"]),
        },
        "leakage_controls": {
            "split_seed": 1,
            "split_type": (
                "GEARS simulation train_gene_set_size=0.8 / val 0.9 "
                "(exactly reproduced and verified against committed seed-1 results test set)"
            ),
            "mean_shift_prior": (
                "equal-weight mean of per-perturbation deltas over the 52 seed-1 train "
                "perturbations only; no shipped mean_delta_global.json"
            ),
            "decoder": (
                "freshly trained ExpressionDecoder on generated Stage-1 outputs for "
                "training perturbations only; no shipped decoder weights"
            ),
            "test_labels_used_for_fitting_or_tuning": False,
            "source_profile": (
                "Adamson control pseudobulk mean log1p expression (7,629 control cells)"
            ),
        },
        "baselines": [
            "control/no-change",
            "train-only mean-shift (prompt prior / prior exp)",
            (
                "scPerturBench committed baseline rows: trainMean, baseReg, baseMLP, "
                "linearModel, GEARS, baseControl, scGPT, ..."
            ),
        ],
        "primary_metrics": [
            "MSE (single-cell distribution metric, top-100 and top-5000 DEG subsets)",
            "Pearson delta (1 - pearson_distance)",
            "E-distance",
            "Wasserstein distance (top-100 DEG subset; adapted subsampling documented)",
            "symmetric KL (log2(x+1))",
            "Common-DEGs overlap@100 / overlap@5000",
        ],
        "also_report": [
            "Stage-1-only rank-weight residual diagnostic",
            "Stage-1 + train-only decoder",
            "per-perturbation metrics and aggregate mean",
            "prompt/token parsing diagnostics",
        ],
        "evaluator_adaptation_policy": (
            "Port/adapt scPerturBench calPerformance_genetic.py + pertpy Distance "
            "definitions; label adapted metrics if subsampling/scoring differs from "
            "upstream; verify against committed baseline rows where feasible."
        ),
        "generation_order": (
            "test perturbations then deterministic training perturbations; sequential "
            "single-slot Bifrost requests; resumable JSON checkpoints per prompt"
        ),
        "first_slice_expected_generations": len(split_manifest["test"])
        + len(prep["decoder_train_genes"]),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plan_path = SPLITS_DIR / f"{SPLIT_ID}_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "split_sha256": split_manifest["split_sha256"],
                "preflight": preflight_info,
                "plan_path": str(plan_path),
                "prompt_conditions": len(prep["prompts"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
