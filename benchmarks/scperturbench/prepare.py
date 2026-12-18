"""Preflight, split freeze, and pre-registration for a dataset slice."""

from __future__ import annotations

import argparse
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
    SPLITS_DIR,
)
from .data import load_dataset, load_kg_sentences, preflight, sha256_file
from .datasets import get_dataset_spec
from .generate import DEFAULT_TRAIN_DECODER_COUNT, prepare_manifest
from .split import build_and_freeze_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="adamson", choices=["adamson", "papalexi", "frangieh"])
    parser.add_argument("--decoder-train-count", type=int, default=DEFAULT_TRAIN_DECODER_COUNT)
    args = parser.parse_args()
    spec = get_dataset_spec(args.dataset)
    split_manifest = build_and_freeze_split(spec)
    split_path = SPLITS_DIR / f"{spec.split_id}.json"
    h5ad_path = spec.h5ad_path()
    adata = load_dataset(spec, h5ad_path)
    kg = load_kg_sentences(KG_SENTENCES_PATH)
    target_genes = sorted(
        str(p) for p in adata.obs["perturbation"].astype(str).unique() if p != "control"
    )
    preflight_info = preflight(adata, kg, target_genes)
    prep = prepare_manifest(split_path, ARTIFACTS_DIR, args.decoder_train_count, spec)
    artifact_dir = ARTIFACTS_DIR / spec.split_id
    preflight_path = artifact_dir / "preflight.json"
    preflight_path.write_text(
        json.dumps(
            {
                "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "dataset": spec.display_name,
                "dataset_key": spec.key,
                "modality": spec.modality,
                "modality_caveat": spec.modality_caveat,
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
        "dataset": spec.display_name,
        "dataset_key": spec.key,
        "modality": spec.modality,
        "modality_caveat": spec.modality_caveat,
        "extra_caveats": list(spec.extra_caveats),
        "split_id": spec.split_id,
        "split_path": str(
            (SPLITS_DIR / f"{spec.split_id}.json").relative_to(Path(__file__).resolve().parents[2])
        ),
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
            "extra_prompt_perturbations": prep["extra_prompt_genes"],
            "decoder_train_selection": (
                "first up to 20 alphabetically from GEARS seed-1 train split (deterministic); "
                "if train has fewer, include val-split perturbations only as extra non-test "
                "prompts, never in the decoder fit"
            ),
            "requested_decoder_train_count": args.decoder_train_count,
            "n_decoder_train_conditions": len(prep["decoder_train_genes"]),
            "decoder_train_shortfall": prep["prompt_manifest"]["decoder_train_shortfall"],
            "kg_missing_prompt_genes": prep["prompt_manifest"]["kg_missing_prompt_genes"],
            "kg_fallback_genes": prep["prompt_manifest"]["kg_fallback_genes"],
        },
        "leakage_controls": {
            "split_seed": 1,
            "split_type": (
                "GEARS simulation train_gene_set_size=0.8 / val 0.9 "
                "(exactly reproduced and verified against committed seed-1 results test set)"
            ),
            "mean_shift_prior": (
                "equal-weight mean of per-perturbation deltas over the seed-1 train "
                "split only; no shipped mean_delta_global.json"
            ),
            "decoder": (
                "freshly trained ExpressionDecoder on generated Stage-1 outputs for "
                "training perturbations only; no shipped decoder weights"
            ),
            "test_labels_used_for_fitting_or_tuning": False,
            "source_profile": (
                f"control pseudobulk mean log1p expression ({preflight_info['n_controls']} cells)"
            ),
        },
        "baselines": [
            "control/no-change",
            "train-only mean-shift (prompt prior)",
            "train mean expression",
            "scPerturBench committed baseline rows: trainMean, baseReg, baseMLP, "
            "linearModel, GEARS, baseControl, scGPT, ...",
        ],
        "primary_metrics": [
            "MSE (single-cell distribution metric, top-100 and top-5000 DEG subsets)",
            "Pearson delta (correlation; 1 - pearson_distance)",
            "E-distance",
            "Wasserstein distance (top-100 DEG subset; adapted subsampling documented)",
            "symmetric KL (log2(raw + 1))",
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
            "test perturbations, deterministic train perturbations, and any extra "
            "non-test prompts; sequential single-slot Bifrost requests; resumable "
            "JSON checkpoints per prompt"
        ),
        "first_slice_expected_generations": len(prep["prompts"]),
    }
    plan_path = SPLITS_DIR / f"{spec.split_id}_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "dataset": spec.display_name,
                "split_sha256": split_manifest["split_sha256"],
                "preflight": preflight_info,
                "plan_path": str(plan_path),
                "prompt_conditions": len(prep["prompts"]),
                "decoder_train_genes": prep["decoder_train_genes"],
                "extra_prompt_genes": prep["extra_prompt_genes"],
                "kg_fallback_genes": prep["prompt_manifest"]["kg_fallback_genes"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
