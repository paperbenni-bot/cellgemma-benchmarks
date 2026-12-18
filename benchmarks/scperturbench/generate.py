"""Prepare deterministic Adamson seed-1 prompts and run resumable Stage-1 generation."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .client import check_health, complete, extract_text
from .config import (
    ARTIFACTS_DIR,
    GENERATION_MAX_TOKENS_FULL,
    GENERATION_MAX_TOKENS_SMOKE,
    GENERATION_TEMPERATURE,
    GENERATION_TOP_K,
    GENERATION_TOP_P,
    KG_SENTENCES_PATH,
    MODEL_ID,
    SPLIT_ID,
    SPLITS_DIR,
)
from .data import (
    control_mean,
    get_gene_symbols,
    load_adamson,
    load_kg_sentences,
    train_mean_shift,
)
from .prompts import (
    ConditionPrompt,
    make_condition_prompt,
    parse_ranked_genes,
    save_json,
)

DEFAULT_TRAIN_DECODER_COUNT = 20


def load_split(split_path: Path) -> dict[str, Any]:
    with split_path.open(encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)
    return data


def deterministic_decoder_train_genes(train_genes: list[str], count: int) -> list[str]:
    return sorted(train_genes)[:count]


def build_baseline_arrays(
    h5ad_path: Path, train_genes: list[str]
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    adata = load_adamson(h5ad_path)
    gene_symbols = get_gene_symbols(adata)
    ctrl = control_mean(adata)
    mean_shift = train_mean_shift(adata, train_genes)
    baseline = np.maximum(0.0, ctrl + mean_shift)
    return gene_symbols, ctrl, baseline, mean_shift


def prepare_manifest(
    split_path: Path,
    artifacts_dir: Path,
    decoder_train_count: int,
) -> dict[str, Any]:
    split = load_split(split_path)
    h5ad_path = ARTIFACTS_DIR / "adamson" / "Adamson.h5ad"
    kg = load_kg_sentences(KG_SENTENCES_PATH)
    gene_symbols, ctrl, baseline, mean_shift = build_baseline_arrays(h5ad_path, split["train"])
    decoder_train_genes = deterministic_decoder_train_genes(split["train"], decoder_train_count)
    prompt_genes = sorted(set(split["test"]) | set(decoder_train_genes))
    prompts: list[ConditionPrompt] = [
        make_condition_prompt(g, gene_symbols, ctrl, baseline, kg) for g in prompt_genes
    ]
    prompt_manifest = {
        "split_id": SPLIT_ID,
        "split_sha256": split["split_sha256"],
        "n_prompt_conditions": len(prompts),
        "test_genes": split["test"],
        "decoder_train_genes": decoder_train_genes,
        "n_genes_axis": len(gene_symbols),
        "n_train_mean_shift_genes": len(split["train"]),
        "prompt_template": (
            "CellGemma model-card template "
            "(preamble -> perturbation -> Source -> Mean Global prediction -> Target)"
        ),
        "prompts": [
            {
                "target_gene": p.target_gene,
                "prompt_sha256": p.prompt_sha256,
                "wrapped_prompt_sha256": __import__("hashlib")
                .sha256(p.wrapped_prompt.encode())
                .hexdigest(),
                "prompt_chars": len(p.prompt),
                "wrapped_chars": len(p.wrapped_prompt),
                "perturbation_text_sha256": __import__("hashlib")
                .sha256(p.perturbation_text.encode())
                .hexdigest(),
                "source_sha256": p.source_sha256,
                "mean_global_sha256": p.mean_global_sha256,
            }
            for p in prompts
        ],
        "kg_missing_prompt_genes": [g for g in prompt_genes if g.upper() not in kg],
        "baseline_hashes": {
            "ctrl_mean_sha256": __import__("hashlib")
            .sha256(ctrl.astype(np.float64).tobytes())
            .hexdigest(),
            "train_mean_shift_sha256": __import__("hashlib")
            .sha256(mean_shift.astype(np.float64).tobytes())
            .hexdigest(),
            "baseline_sha256": __import__("hashlib")
            .sha256(baseline.astype(np.float64).tobytes())
            .hexdigest(),
        },
    }
    artifact_dir = artifacts_dir / SPLIT_ID
    artifact_dir.mkdir(parents=True, exist_ok=True)
    save_json(artifact_dir / "prompt_manifest.json", prompt_manifest)
    # Persist the exact baseline vectors for deterministic evaluation/decoder training.
    np.save(artifact_dir / "ctrl_mean.npy", ctrl)
    np.save(artifact_dir / "train_mean_shift.npy", mean_shift)
    np.save(artifact_dir / "baseline_expr.npy", baseline)
    (artifact_dir / "gene_symbols.json").write_text(
        json.dumps(gene_symbols) + "\n", encoding="utf-8"
    )
    return {
        "split": split,
        "gene_symbols": gene_symbols,
        "ctrl": ctrl,
        "baseline": baseline,
        "mean_shift": mean_shift,
        "prompts": prompts,
        "prompt_manifest": prompt_manifest,
        "decoder_train_genes": decoder_train_genes,
    }


def generation_path(artifact_dir: Path, target_gene: str, max_tokens: int) -> Path:
    suffix = "smoke" if max_tokens <= GENERATION_MAX_TOKENS_SMOKE else "full"
    return artifact_dir / "generations" / suffix / f"{target_gene}.json"


def run_generation(
    split_path: Path,
    artifacts_dir: Path,
    decoder_train_count: int,
    genes: list[str] | None,
    max_tokens: int,
    smoke: bool,
    resume: bool = True,
) -> dict[str, Any]:
    health = check_health()
    prep = prepare_manifest(split_path, artifacts_dir, decoder_train_count)
    split = prep["split"]
    gene_symbols = prep["gene_symbols"]
    allowed = set(gene_symbols)
    prompt_by_gene = {p.target_gene: p for p in prep["prompts"]}
    selected = genes or sorted(set(split["test"]) | set(prep["decoder_train_genes"]))
    artifact_dir = artifacts_dir / SPLIT_ID
    progress_path = artifact_dir / (
        "generation_progress_smoke.json" if smoke else "generation_progress_full.json"
    )
    progress: dict[str, Any] = {
        "split_id": SPLIT_ID,
        "split_sha256": split["split_sha256"],
        "model": MODEL_ID,
        "health": health,
        "max_tokens": max_tokens,
        "temperature": GENERATION_TEMPERATURE,
        "top_p": GENERATION_TOP_P,
        "top_k": GENERATION_TOP_K,
        "selected_genes": selected,
        "started_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "completed": {},
    }
    if progress_path.exists():
        try:
            saved = json.loads(progress_path.read_text(encoding="utf-8"))
            if (
                saved.get("split_sha256") == split["split_sha256"]
                and saved.get("max_tokens") == max_tokens
            ):
                progress["completed"] = saved.get("completed", {})
                progress["started_utc"] = saved.get("started_utc", progress["started_utc"])
        except Exception:
            pass
    save_json(progress_path, progress)
    t_all = time.monotonic()
    for index, gene in enumerate(selected, start=1):
        out_path = generation_path(artifact_dir, gene, max_tokens)
        if resume and out_path.exists():
            try:
                existing = json.loads(out_path.read_text(encoding="utf-8"))
                if (
                    existing.get("status") == "ok"
                    and existing.get("split_sha256") == split["split_sha256"]
                ):
                    if gene not in progress["completed"]:
                        progress["completed"][gene] = {
                            "file": str(out_path.relative_to(artifact_dir)),
                            "wall_seconds": existing.get("wall_seconds"),
                            "completion_tokens": existing.get("usage", {}).get("completion_tokens"),
                        }
                        save_json(progress_path, progress)
                    print(f"[{index}/{len(selected)}] {gene}: cached", flush=True)
                    continue
            except Exception:
                pass
        if gene not in prompt_by_gene:
            raise KeyError(f"no prompt prepared for {gene}")
        prompt = prompt_by_gene[gene]
        print(
            f"[{index}/{len(selected)}] {gene}: generating (max_tokens={max_tokens})...", flush=True
        )
        payload, wall = complete(
            prompt.wrapped_prompt,
            max_tokens=max_tokens,
            temperature=GENERATION_TEMPERATURE,
            top_p=GENERATION_TOP_P,
            top_k=GENERATION_TOP_K,
        )
        text = extract_text(payload)
        up, down, stats = parse_ranked_genes(text, allowed_genes=allowed)
        usage = payload.get("usage", {}) if isinstance(payload, dict) else {}
        completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        record = {
            "status": "ok",
            "dataset": "Adamson",
            "split_id": SPLIT_ID,
            "split_sha256": split["split_sha256"],
            "target_gene": gene,
            "model": MODEL_ID,
            "prompt_kind": "smoke" if smoke else "full",
            "max_tokens": max_tokens,
            "temperature": GENERATION_TEMPERATURE,
            "top_p": GENERATION_TOP_P,
            "top_k": GENERATION_TOP_K,
            "prompt_sha256": prompt.prompt_sha256,
            "wrapped_prompt_sha256": __import__("hashlib")
            .sha256(prompt.wrapped_prompt.encode())
            .hexdigest(),
            "prompt_chars": len(prompt.prompt),
            "response_text": text,
            "parsed_up": up,
            "parsed_down": down,
            "parse_stats": stats,
            "wall_seconds": round(wall, 3),
            "usage": usage,
            "tokens_per_second": (
                round(float(completion_tokens) / wall, 4)
                if completion_tokens and wall > 0
                else None
            ),
            "bifrost_request_id": payload.get("id") if isinstance(payload, dict) else None,
            "bifrost_response_meta": {
                k: v
                for k, v in payload.items()
                if k
                in ("id", "object", "created", "model", "system_fingerprint", "timings", "usage")
            }
            if isinstance(payload, dict)
            else {},
            "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        save_json(out_path, record)
        progress["completed"][gene] = {
            "file": str(out_path.relative_to(artifact_dir)),
            "wall_seconds": record["wall_seconds"],
            "completion_tokens": completion_tokens,
            "parsed_up": stats["parsed_up"],
            "parsed_down": stats["parsed_down"],
        }
        save_json(progress_path, progress)
        print(
            f"[{index}/{len(selected)}] {gene}: done wall={wall:.1f}s tokens={completion_tokens} "
            f"up={stats['parsed_up']} down={stats['parsed_down']} dup={stats['duplicates']} "
            f"unknown={stats['unknown_genes']}",
            flush=True,
        )
    progress["finished_utc"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    progress["total_wall_seconds"] = round(time.monotonic() - t_all, 3)
    save_json(progress_path, progress)
    return progress


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, default=SPLITS_DIR / f"{SPLIT_ID}.json")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--decoder-train-count", type=int, default=DEFAULT_TRAIN_DECODER_COUNT)
    parser.add_argument("--genes", nargs="*", default=None)
    parser.add_argument("--max-tokens", type=int, default=GENERATION_MAX_TOKENS_FULL)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    max_tokens = args.max_tokens
    if args.smoke and args.max_tokens == GENERATION_MAX_TOKENS_FULL:
        max_tokens = GENERATION_MAX_TOKENS_SMOKE
    progress = run_generation(
        split_path=args.split,
        artifacts_dir=args.artifacts,
        decoder_train_count=args.decoder_train_count,
        genes=args.genes,
        max_tokens=max_tokens,
        smoke=args.smoke,
        resume=not args.no_resume,
    )
    print(
        json.dumps(
            {
                "completed": len(progress["completed"]),
                "total_wall_seconds": progress.get("total_wall_seconds"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
