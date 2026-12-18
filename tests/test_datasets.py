"""Tests for multi-dataset specs, splits, prompt fallbacks, and caveats."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from benchmarks.scperturbench.config import SPLITS_DIR
from benchmarks.scperturbench.datasets import ADAMSON, FRANGIEH, PAPALEXI, get_dataset_spec
from benchmarks.scperturbench.prompts import make_condition_prompt, perturbation_text


def load_split(split_id: str) -> dict[str, Any]:
    return json.loads((SPLITS_DIR / f"{split_id}.json").read_text(encoding="utf-8"))


def test_dataset_specs() -> None:
    assert get_dataset_spec("adamson") is ADAMSON
    assert get_dataset_spec("papalexi") is PAPALEXI
    assert get_dataset_spec("frangieh") is FRANGIEH
    assert PAPALEXI.modality == "CRISPR knockout"
    assert FRANGIEH.modality == "CRISPR knockout"
    assert "knockdown" in PAPALEXI.modality_caveat.lower()
    assert "IFN" in " ".join(FRANGIEH.extra_caveats)
    with pytest.raises(KeyError):
        get_dataset_spec("unknown")


@pytest.mark.parametrize(
    ("split_id", "counts", "excluded_n", "modality"),
    [
        ("papalexi_seed1", {"train": 14, "val": 2, "test": 5}, 4, "CRISPR knockout"),
        ("frangieh_seed1", {"train": 109, "val": 13, "test": 31}, 58, "CRISPR knockout"),
    ],
)
def test_papalexi_and_frangieh_frozen_splits(
    split_id: str,
    counts: dict[str, int],
    excluded_n: int,
    modality: str,
) -> None:
    split = load_split(split_id)
    assert split["counts"] == counts
    assert split["modality"] == modality
    assert split["official_seed1_test_verification"]["matches_committed_results"] is True
    assert split["test"] == split["official_seed1_test_verification"]["test_genes"]
    assert len(split["test"]) == counts["test"]
    assert len(split["preprocessing_filter"]["excluded_genes"]) == excluded_n
    assert set(split["train"]).isdisjoint(split["test"])
    assert set(split["val"]).isdisjoint(split["test"])
    assert set(split["train"]).isdisjoint(split["val"])


def test_papalexi_test_and_excluded_genes() -> None:
    split = load_split("papalexi_seed1")
    assert split["test"] == ["IFNGR1", "IRF7", "JAK2", "MYC", "NFKBIA"]
    assert split["preprocessing_filter"]["excluded_genes"] == [
        "CAV1",
        "CD86",
        "PDCD1LG2",
        "TNFRSF14",
    ]


def test_prompt_symbol_fallback_for_missing_kg() -> None:
    kg = {"IFNGR1": "IFNGR1 is a receptor."}
    assert perturbation_text("IFNGR1", kg) == "Gene knockdown: IFNGR1 is a receptor."
    with pytest.raises(KeyError):
        perturbation_text("MARCH8", kg)
    assert perturbation_text("MARCH8", kg, allow_symbol_fallback=True) == ("Gene knockdown: MARCH8")
    prompt = make_condition_prompt(
        "MARCH8",
        ["A", "B"],
        np.asarray([1.0, 0.0]),
        np.asarray([1.0, 0.0]),
        kg,
        allow_symbol_fallback=True,
    )
    assert prompt.used_kg_fallback is True
    assert "Gene knockdown: MARCH8" in prompt.prompt


def test_papalexi_and_frangieh_plans_capture_caveats() -> None:
    pap = json.loads((SPLITS_DIR / "papalexi_seed1_plan.json").read_text(encoding="utf-8"))
    assert pap["targets"]["decoder_train_shortfall"] == 4
    assert pap["targets"]["kg_fallback_genes"] == ["MARCH8"]
    assert "CRISPR knockout" in pap["modality"]
    assert len(pap["targets"]["extra_prompt_perturbations"]) == 2
    fra = json.loads((SPLITS_DIR / "frangieh_seed1_plan.json").read_text(encoding="utf-8"))
    assert fra["targets"]["decoder_train_shortfall"] == 0
    assert fra["targets"]["kg_fallback_genes"] == []
    assert len(fra["targets"]["decoder_train_perturbations"]) == 20
    assert any("IFN" in c or "Co-culture" in c for c in fra["extra_caveats"])
