"""Tests for split reproduction, prompt construction, parsing, decoder, and metrics."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.scperturbench.config import SPLITS_DIR
from benchmarks.scperturbench.decoder import (
    ExpressionDecoder,
    asymmetric_mse,
    reconstruct_with_decoder,
    stage1_only_prediction,
)
from benchmarks.scperturbench.metrics import (
    deg_overlap,
    energy_distance,
    mean_squared_distance,
    pearson_delta,
    symmetric_kl,
    wasserstein_sinkhorn,
)
from benchmarks.scperturbench.prompts import (
    build_prompt,
    feature_rows_for_generated_genes,
    parse_ranked_genes,
    perturbation_text,
    prompt_wrapper,
    top_genes,
)
from benchmarks.scperturbench.split import (
    allowed_target_genes,
    canonical_split_hash,
    gears_simulation_split,
)


def test_gears_split_partition_and_determinism() -> None:
    genes = [f"G{i:03d}" for i in range(73)]
    split = gears_simulation_split(genes, seed=1, train_gene_set_size=0.8, val_gene_set_size=0.9)
    assert len(split["train"]) == 52
    assert len(split["val"]) == 6
    assert len(split["test"]) == 15
    all_genes = split["train"] + split["val"] + split["test"]
    assert len(all_genes) == len(set(all_genes)) == 73
    assert split == gears_simulation_split(
        genes, seed=1, train_gene_set_size=0.8, val_gene_set_size=0.9
    )
    assert canonical_split_hash(split) == canonical_split_hash(split)


def test_gears_split_reproduces_committed_adamson_seed1_test() -> None:
    manifest = json.loads((SPLITS_DIR / "adamson_seed1.json").read_text())
    official = manifest["official_seed1_test_verification"]["test_genes"]
    assert manifest["official_seed1_test_verification"]["matches_committed_results"] is True
    assert manifest["test"] == official
    assert manifest["test"] == [
        "ASCC3",
        "CHERP",
        "COPB1",
        "DDOST",
        "DERL2",
        "DHDDS",
        "EIF2B3",
        "EIF2S1",
        "FARSB",
        "HSD17B12",
        "P4HB",
        "SEL1L",
        "TIMM44",
        "TMED2",
        "YIPF5",
    ]
    assert set(manifest["train"]).isdisjoint(manifest["test"])
    assert set(manifest["val"]).isdisjoint(manifest["test"])
    assert set(manifest["train"]).isdisjoint(manifest["val"])
    assert manifest["preprocessing_filter"]["excluded_genes"] == ["AMIGO3", "KCTD16", "TIMM23"]
    assert manifest["split_sha256"] == canonical_split_hash(
        {"train": manifest["train"], "val": manifest["val"], "test": manifest["test"]}
    )


def test_allowed_target_genes_filters_by_intersection(tmp_path: Path) -> None:
    gene2go_path = tmp_path / "g.pkl"
    essential_path = tmp_path / "e.pkl"
    gene2go_path.write_bytes(pickle.dumps({"A": [], "B": [], "C": []}))
    essential_path.write_bytes(pickle.dumps(np.asarray(["A", "C", "D"])))
    keep, excluded = allowed_target_genes(["A", "B", "C", "D"], gene2go_path, essential_path)
    assert keep == ["A", "C"]
    assert excluded == ["B", "D"]


def test_prompt_structure_and_determinism() -> None:
    genes = ["A", "B", "C"]
    ctrl = np.asarray([5.0, 4.0, 0.0])
    baseline = np.asarray([6.0, 3.0, 1.0])
    text = perturbation_text("a", {"A": "A is a gene."})
    assert text == "Gene knockdown: A is a gene."
    with pytest.raises(KeyError):
        perturbation_text("MISSING", {"A": "A is a gene."})
    prompt = build_prompt(text, genes, ctrl, baseline)
    assert prompt.startswith("Examine how the single-cell sample")
    assert "Gene knockdown: A is a gene." in prompt
    assert "Source: A B" in prompt
    assert "Mean Global prediction: A B C" in prompt
    assert prompt.endswith("Target: ")
    assert prompt_wrapper(prompt) == f"<|turn>user\n{prompt}<turn|>\n<|turn>model\n"
    assert build_prompt(text, genes, ctrl, baseline) == prompt


def test_top_genes_sorts_descending_and_drops_nonpositive() -> None:
    assert top_genes(np.asarray([1.0, 4.0, 0.0, 2.0]), ["A", "B", "C", "D"], k=2) == "B D"
    assert top_genes(np.asarray([0.0, 0.0]), ["A", "B"]) == ""


def test_parse_ranked_genes_dedup_conflict_unknown() -> None:
    up, down, stats = parse_ranked_genes(
        "+A -B +C -A +B +UNKNOWN junk -C", allowed_genes={"A", "B", "C"}
    )
    assert up == ["A", "C"]
    assert down == ["B"]
    assert stats["unknown_genes"] == 1
    assert stats["duplicates"] == 3
    assert stats["conflicts"] == 3


def test_feature_rows_shape_and_task_one_hot() -> None:
    baseline = np.asarray([1.0, 2.0, 3.0])
    gene_to_idx = {"A": 0, "B": 1, "C": 2}
    features, ctrl, indices = feature_rows_for_generated_genes(["A"], ["B"], gene_to_idx, baseline)
    assert features.shape == (2, 12)
    assert ctrl.tolist() == [1.0, 2.0]
    assert indices == [0, 1]
    assert features[0, 0] == 1.0 and features[1, 0] == 0.0
    assert features[0, 1] == 0.0 and features[1, 1] == 0.0
    assert features[0, 2] == 1.0 and features[0, 3] == 1.0
    assert features[0, 4:].tolist() == [0.0] * 7 + [1.0]


def test_decoder_shape_nonnegativity_and_asymmetric_loss() -> None:
    torch.manual_seed(0)
    model = ExpressionDecoder()
    features = torch.zeros((8, 12))
    ctrl = torch.ones(8) * 2.0
    out = model(features, ctrl)
    assert out.shape == (8, 1)
    assert torch.isfinite(out).all()
    assert (ctrl.view(-1, 1) + out > 0).all()
    tight = asymmetric_mse(torch.tensor([[1.0]]), torch.tensor([[0.5]]), alpha=50.0)
    under = asymmetric_mse(torch.tensor([[0.25]]), torch.tensor([[0.5]]), alpha=50.0)
    assert float(tight) > float(under)


def test_stage1_only_and_decoder_reconstruction_shapes() -> None:
    genes = ["A", "B", "C"]
    baseline = np.asarray([1.0, 2.0, 3.0])
    pred, residual = stage1_only_prediction(["A"], ["C"], genes, baseline)
    assert pred.shape == residual.shape == (3,)
    assert residual[0] == 1.0 and residual[2] == -1.0
    model = ExpressionDecoder()
    pred2, residual2 = reconstruct_with_decoder(model, ["A"], ["C"], genes, baseline)
    assert pred2.shape == residual2.shape == (3,)
    assert np.isfinite(pred2).all()


def test_metrics_known_identities() -> None:
    x = np.asarray([[0.0, 1.0], [2.0, 3.0]])
    y = x.copy()
    assert mean_squared_distance(x, y) == pytest.approx(0.0)
    assert pearson_delta(x, y, np.zeros(2)) == pytest.approx(1.0)
    assert symmetric_kl(x, y) == pytest.approx(0.0, abs=1e-9)
    assert energy_distance(x, y) == pytest.approx(0.0, abs=1e-9)
    assert wasserstein_sinkhorn(x, y) == pytest.approx(0.0, abs=1e-8)
    y_shift = x + 1.0
    assert mean_squared_distance(x, y_shift) == pytest.approx(1.0)
    a = np.asarray([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    b = np.asarray([[10.0, 10.0], [12.0, 10.0], [10.0, 13.0]])
    assert energy_distance(a, b) > 0.0


def test_deg_overlap() -> None:
    delta = np.asarray([0.0, 10.0, -5.0, 1.0])
    result = deg_overlap([1, 2], delta, k=2)
    assert result["k"] == 2.0
    assert result["overlap_fraction"] == pytest.approx(1.0)
    assert result["jaccard"] == pytest.approx(1.0)
    result2 = deg_overlap([0, 1], delta, k=2)
    assert result2["overlap_fraction"] == pytest.approx(0.5)


def test_manifest_leakage_guards() -> None:
    manifest = json.loads((SPLITS_DIR / "adamson_seed1.json").read_text())
    assert set(manifest["test"]).isdisjoint(manifest["train"])
    assert set(manifest["test"]).isdisjoint(manifest["val"])
    plan = json.loads((SPLITS_DIR / "adamson_seed1_plan.json").read_text())
    assert plan["leakage_controls"]["test_labels_used_for_fitting_or_tuning"] is False
    assert plan["targets"]["n_decoder_train_conditions"] >= 20
    assert set(plan["targets"]["decoder_train_perturbations"]).issubset(set(manifest["train"]))
    assert set(plan["targets"]["decoder_train_perturbations"]).isdisjoint(set(manifest["test"]))
