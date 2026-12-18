"""Tests for leakage guards, decoder training data, and evaluation plumbing."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch

from benchmarks.scperturbench.data import condition_mean, dense_x
from benchmarks.scperturbench.decoder import (
    TrainingInstances,
    build_training_instances,
    train_decoder,
)
from benchmarks.scperturbench.evaluate import (
    build_result_h5ad,
    deterministic_rng_seed,
    evaluate_method,
    subsample_rows,
    synthetic_cells_from_mean,
)
from benchmarks.scperturbench.generate import deterministic_decoder_train_genes
from benchmarks.scperturbench.prompts import save_json


def make_tiny_adata() -> ad.AnnData:
    rng = np.random.default_rng(0)
    x = rng.random((20, 4), dtype=np.float32)
    labels = ["control"] * 8 + ["G1"] * 4 + ["G2"] * 4 + ["G3"] * 4
    obs = pd.DataFrame({"perturbation": labels}, index=[f"c{i}" for i in range(20)])
    var = pd.DataFrame(index=["A", "B", "C", "D"])
    return ad.AnnData(X=x, obs=obs, var=var)


def test_build_training_instances_uses_only_requested_conditions(tmp_path: Path) -> None:
    adata = make_tiny_adata()
    artifact_dir = tmp_path / "artifact"
    for gene in ("G1", "G2"):
        save_json(
            artifact_dir / "generations" / "full" / f"{gene}.json",
            {"status": "ok", "parsed_up": ["A"], "parsed_down": ["C"]},
        )
    baseline = np.full(4, 0.5)
    genes = ["A", "B", "C", "D"]
    inst = build_training_instances(artifact_dir, ["G1"], genes, baseline, adata)
    assert set(inst.condition_names) == {"G1"}
    assert inst.features.shape == (2, 12)
    assert inst.control_values.tolist() == [0.5, 0.5]
    # targets must equal ground-truth perturbation residual relative to baseline
    y_g1 = condition_mean(adata, "G1")
    assert np.allclose(
        inst.targets,
        np.asarray([y_g1[0] - 0.5, y_g1[2] - 0.5], dtype=np.float32),
    )
    try:
        build_training_instances(artifact_dir, ["MISSING"], genes, baseline, adata)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("should require generation file for missing condition")


def test_decoder_train_val_conditions_are_split_inside_train_set() -> None:
    rng = np.random.default_rng(1)
    conditions = ["T1", "T2", "T3", "T4", "T5", "T6"]
    x = rng.normal(size=(600, 12)).astype(np.float32)
    ctrl = rng.random(600).astype(np.float32) + 1.0
    targets = rng.normal(scale=0.1, size=600).astype(np.float32)
    names = [conditions[i % len(conditions)] for i in range(600)]
    inst = TrainingInstances(
        features=x, control_values=ctrl, targets=targets, condition_names=names
    )
    val_conditions = {"T5", "T6"}
    _, report = train_decoder(inst, val_conditions=val_conditions, max_epochs=2)
    assert set(report["train_conditions"]) == {"T1", "T2", "T3", "T4"}
    assert set(report["val_conditions"]) == val_conditions
    assert set(report["train_conditions"]).isdisjoint(set(report["val_conditions"]))


def test_deterministic_decoder_subset_excludes_test_and_is_sorted() -> None:
    train = ["Z", "B", "A", "C"]
    assert deterministic_decoder_train_genes(train, 2) == ["A", "B"]
    assert deterministic_decoder_train_genes(train, 10) == ["A", "B", "C", "Z"]


def test_synthetic_cells_and_subsample_are_deterministic() -> None:
    mean = np.asarray([1.0, 2.0, 3.0])
    std = np.asarray([0.1, 0.2, 0.3])
    a = synthetic_cells_from_mean(mean, 5, std, 42)
    b = synthetic_cells_from_mean(mean, 5, std, 42)
    assert a.shape == (5, 3)
    assert np.array_equal(a, b)
    x = np.arange(20).reshape(10, 2)
    assert subsample_rows(x, 20, 0).shape[0] == 10
    s1 = subsample_rows(x, 4, 7)
    s2 = subsample_rows(x, 4, 7)
    assert s1.shape == (4, 2) and np.array_equal(s1, s2)


def test_evaluate_method_returns_expected_structure() -> None:
    adata = make_tiny_adata()
    split = {"test": ["G2", "G3"], "train": ["G1"]}
    deg_lists = {
        "G2": {100: [0, 1, 2, 3], 5000: [0, 1, 2, 3]},
        "G3": {100: [0, 1, 2, 3], 5000: [0, 1, 2, 3]},
    }
    x_dense = dense_x(adata)
    labels = adata.obs["perturbation"].astype(str).to_numpy()
    control_std = np.nan_to_num(np.std(x_dense[labels == "control"], axis=0), nan=0.0)
    predictions = {
        "G2": x_dense[labels == "G2"].mean(axis=0),
        "G3": x_dense[labels == "G3"].mean(axis=0),
    }
    res = evaluate_method("synthetic", predictions, adata, split, deg_lists, control_std)
    assert res["method"] == "synthetic"
    assert set(res["aggregates"]) == {"100", "5000"}
    assert res["aggregates"]["100"]["n_conditions"] == 2
    assert "pearson_delta" in res["aggregates"]["100"]
    assert len(res["per_condition"]) == 4
    assert deterministic_rng_seed("a", "b") == deterministic_rng_seed("a", "b")
    assert torch.isfinite(torch.tensor(1.0))


def test_build_result_h5ad_contract(tmp_path: Path) -> None:
    adata = make_tiny_adata()
    x_dense = dense_x(adata)
    labels = adata.obs["perturbation"].astype(str).to_numpy()
    control_std = np.nan_to_num(np.std(x_dense[labels == "control"], axis=0), nan=0.0)
    preds = {
        "G2": x_dense[labels == "G2"].mean(axis=0),
        "G3": x_dense[labels == "G3"].mean(axis=0),
    }
    out = tmp_path / "result.h5ad"
    build_result_h5ad(adata, ["G2", "G3"], preds, control_std, out)
    combined = ad.read_h5ad(out)
    assert set(combined.obs["Expcategory"]) == {"control", "stimulated", "imputed"}
    assert set(combined.obs["perturbation"]) == {"control", "G2", "G3"}
    obs_df = pd.DataFrame(combined.obs)
    counts = obs_df.groupby(["perturbation", "Expcategory"], observed=True).size().to_dict()
    assert counts[("G2", "stimulated")] == 4
    assert counts[("G2", "imputed")] == 4
    assert counts[("control", "control")] == 8
