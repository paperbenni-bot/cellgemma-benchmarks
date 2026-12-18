"""Deterministic CellGemma prompt construction, wrapping, and token parsing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import (
    MEAN_GLOBAL_TASK_ONE_HOT,
    PREAMBLE,
    STOP_TOKENS,
)

# Bifrost/llama.cpp adds <bos> itself; same wrapper as local cellgemma-api.
TURN_WRAPPER = "<|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def prompt_wrapper(prompt: str) -> str:
    return TURN_WRAPPER.format(prompt=prompt)


def top_genes(values: np.ndarray, gene_symbols: list[str], k: int = 1000) -> str:
    order = np.argsort(values)[::-1]
    selected = [gene_symbols[i] for i in order if values[i] > 0][:k]
    return " ".join(selected)


def build_prompt(
    perturbation_text: str,
    gene_symbols: list[str],
    ctrl_expr: np.ndarray,
    baseline_expr: np.ndarray,
) -> str:
    if len(gene_symbols) != len(ctrl_expr) or len(gene_symbols) != len(baseline_expr):
        raise ValueError("gene symbols and expression vectors must have equal length")
    source = top_genes(ctrl_expr, gene_symbols)
    mean_global = top_genes(baseline_expr, gene_symbols)
    return (
        f"{PREAMBLE}\n\n"
        f"{perturbation_text}\n\n"
        f"Source: {source}\n\n"
        f"Mean Global prediction: {mean_global}\n"
        "Target: "
    )


def perturbation_text(
    target_gene: str,
    kg_sentences: dict[str, str],
    allow_symbol_fallback: bool = False,
) -> str:
    gene = target_gene.upper()
    if gene not in kg_sentences:
        if allow_symbol_fallback:
            return f"Gene knockdown: {gene}"
        raise KeyError(f"target gene {target_gene!r} missing from kg_sentences.json")
    return f"Gene knockdown: {kg_sentences[gene].strip()}"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_ranked_genes(
    text: str, allowed_genes: set[str] | None = None
) -> tuple[list[str], list[str], dict[str, int]]:
    """Parse +GENE/-GENE tokens, keeping first occurrence and dropping conflicts.

    Returns (up, down, stats). If a gene appears first as + and later as -, it is
    counted as a conflict and the first sign/rank is kept. Unknown genes (not in
    allowed_genes, when supplied) are counted and dropped.
    """
    up: list[str] = []
    down: list[str] = []
    seen: set[str] = set()
    stats = {
        "raw_tokens": 0,
        "signed_tokens": 0,
        "duplicates": 0,
        "conflicts": 0,
        "unknown_genes": 0,
        "parsed_up": 0,
        "parsed_down": 0,
    }
    for token in text.split():
        stats["raw_tokens"] += 1
        if len(token) < 2 or token[0] not in "+-":
            continue
        stats["signed_tokens"] += 1
        gene = token[1:].upper()
        if allowed_genes is not None and gene not in allowed_genes:
            stats["unknown_genes"] += 1
            continue
        if gene in seen:
            stats["duplicates"] += 1
            first_positive = gene in set(up)
            if (token[0] == "+") != first_positive:
                stats["conflicts"] += 1
            continue
        seen.add(gene)
        if token[0] == "+":
            up.append(gene)
        else:
            down.append(gene)
    stats["parsed_up"] = len(up)
    stats["parsed_down"] = len(down)
    return up, down, stats


@dataclass(frozen=True)
class ConditionPrompt:
    target_gene: str
    prompt: str
    wrapped_prompt: str
    prompt_sha256: str
    perturbation_text: str
    source_sha256: str
    mean_global_sha256: str
    used_kg_fallback: bool = False


def make_condition_prompt(
    target_gene: str,
    gene_symbols: list[str],
    ctrl_expr: np.ndarray,
    baseline_expr: np.ndarray,
    kg_sentences: dict[str, str],
    allow_symbol_fallback: bool = False,
) -> ConditionPrompt:
    ptext = perturbation_text(
        target_gene, kg_sentences, allow_symbol_fallback=allow_symbol_fallback
    )
    prompt = build_prompt(ptext, gene_symbols, ctrl_expr, baseline_expr)
    wrapped = prompt_wrapper(prompt)
    source = top_genes(ctrl_expr, gene_symbols)
    mean_global = top_genes(baseline_expr, gene_symbols)
    return ConditionPrompt(
        target_gene=target_gene,
        prompt=prompt,
        wrapped_prompt=wrapped,
        prompt_sha256=sha256_text(prompt),
        perturbation_text=ptext,
        source_sha256=sha256_text(source),
        mean_global_sha256=sha256_text(mean_global),
        used_kg_fallback=target_gene.upper() not in kg_sentences,
    )


def feature_rows_for_generated_genes(
    up: list[str],
    down: list[str],
    gene_to_idx: dict[str, int],
    baseline_expr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Build 12-dim sequence/task features + baseline values for emitted genes."""
    features: list[list[float]] = []
    control_values: list[float] = []
    indices: list[int] = []
    len_up = float(len(up))
    len_down = float(len(down))
    task_oh = list(MEAN_GLOBAL_TASK_ONE_HOT)
    for sign_val, gene_list in ((1.0, up), (0.0, down)):
        for rank, gene in enumerate(gene_list):
            idx = gene_to_idx.get(gene)
            if idx is None:
                continue
            features.append([sign_val, float(rank), len_up, len_down] + task_oh)
            control_values.append(float(baseline_expr[idx]))
            indices.append(idx)
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(control_values, dtype=np.float32),
        indices,
    )


def request_body(
    prompt: str, max_tokens: int, temperature: float, top_p: float, top_k: int
) -> dict[str, Any]:
    return {
        "model": "cellgemma/cellgemma-e4b",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stop": STOP_TOKENS,
    }


def save_json(path: Any, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
