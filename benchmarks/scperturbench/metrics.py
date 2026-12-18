"""Adapted scPerturBench genetic metrics (single-cell distributions + pseudobulk).

Metric definitions follow scPerturBench ``calPerformance_genetic.py`` and
pertpy 1.x ``Distance`` classes:
- MSE: squared distance between group means / n_genes.
- Pearson delta: 1 - Pearson r of group mean deltas vs control mean.
- E-distance: 2 * between - within_X - within_Y (mean Euclidean distances).
- Symmetric KL: average per-gene Gaussian symmetric KL (std with epsilon=1e-8).
- Wasserstein: entropic Sinkhorn OT on squared Euclidean cost (adapted; see README
  in report; official pertpy uses OTT/JAX with the same epsilon rule).
- Common DEGs@N: overlap between ground-truth top-N DEGs and predicted top-N
  genes by absolute predicted delta.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr


def welch_t_scores(x_group: np.ndarray, x_ctrl: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n1 = x_group.shape[0]
    n2 = x_ctrl.shape[0]
    mean1 = x_group.mean(axis=0, dtype=np.float64)
    mean2 = x_ctrl.mean(axis=0, dtype=np.float64)
    var1 = x_group.var(axis=0, ddof=1, dtype=np.float64)
    var2 = x_ctrl.var(axis=0, ddof=1, dtype=np.float64)
    denom = np.sqrt(np.maximum(var1 / max(n1, 1) + var2 / max(n2, 1), 0.0) + eps)
    return (mean1 - mean2) / denom


def compute_deg_lists(
    adata: Any,
    perturbations: list[str],
    top_k: tuple[int, ...] = (100, 5000),
    control_label: str = "control",
) -> dict[str, dict[int, list[int]]]:
    """Compute top-N DEG indices per perturbation vs control using Welch t-statistic."""
    from .data import dense_x

    labels = adata.obs["perturbation"].astype(str).to_numpy()
    ctrl_idx = np.flatnonzero(labels == control_label)
    x_dense = dense_x(adata)
    x_ctrl = x_dense[ctrl_idx]
    out: dict[str, dict[int, list[int]]] = {}
    n_genes = x_dense.shape[1]
    for pert in perturbations:
        idx = np.flatnonzero(labels == pert)
        if idx.size == 0:
            raise KeyError(f"missing perturbation cells: {pert}")
        scores = np.abs(welch_t_scores(x_dense[idx], x_ctrl))
        order = np.argsort(scores)[::-1]
        out[pert] = {k: order[: min(k, n_genes)].tolist() for k in top_k}
    return out


def mean_squared_distance(x: np.ndarray, y: np.ndarray) -> float:
    mean_x = x.mean(axis=0, dtype=np.float64)
    mean_y = y.mean(axis=0, dtype=np.float64)
    return float(np.sum((mean_x - mean_y) ** 2) / x.shape[1])


def pearson_delta(x: np.ndarray, y: np.ndarray, control_mean: np.ndarray) -> float:
    delta_x = x.mean(axis=0, dtype=np.float64) - control_mean
    delta_y = y.mean(axis=0, dtype=np.float64) - control_mean
    if np.allclose(delta_x, delta_x[0]) or np.allclose(delta_y, delta_y[0]):
        return 0.0
    corr = pearsonr(delta_x, delta_y)[0]
    if not np.isfinite(corr):
        return 0.0
    return float(corr)


def pearson_distance(x: np.ndarray, y: np.ndarray, control_mean: np.ndarray) -> float:
    return 1.0 - pearson_delta(x, y, control_mean)


def symmetric_kl(x: np.ndarray, y: np.ndarray, epsilon: float = 1e-8) -> float:
    """scPerturBench sym_kldiv: log2(raw Gaussian symmetric KL + 1)."""
    x_mean = x.mean(axis=0, dtype=np.float64)
    y_mean = y.mean(axis=0, dtype=np.float64)
    x_std = x.std(axis=0, dtype=np.float64) + epsilon
    y_std = y.std(axis=0, dtype=np.float64) + epsilon
    kl = np.log(y_std / x_std) + (x_std**2 + (x_mean - y_mean) ** 2) / (2 * y_std**2) - 0.5
    kl_rev = np.log(x_std / y_std) + (y_std**2 + (y_mean - x_mean) ** 2) / (2 * x_std**2) - 0.5
    raw = float(np.mean(kl + kl_rev))
    return float(np.log2(raw + 1.0))


def _mean_pairwise_euclidean(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    total = 0.0
    chunk = 256
    for start in range(0, x.shape[0], chunk):
        block = x[start : start + chunk]
        total += float(cdist(block, y, metric="euclidean").sum(dtype=np.float64))
    return total / (x.shape[0] * y.shape[0])


def energy_distance(x: np.ndarray, y: np.ndarray) -> float:
    within_x = _mean_pairwise_euclidean(x, x)
    within_y = _mean_pairwise_euclidean(y, y)
    between = _mean_pairwise_euclidean(x, y)
    return float(max(0.0, 2.0 * between - within_x - within_y))


def _sqeuclidean_std(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x_sq = (x**2).sum(axis=1)
    y_sq = (y**2).sum(axis=1)
    x_mean = x.mean(axis=0)
    y_mean = y.mean(axis=0)
    mean = x_sq.mean() + y_sq.mean() - 2.0 * x_mean @ y_mean
    width = max(1, 2**22 // max(x.shape[1], 1))
    gram_product = sum(
        np.sum((x[:, start : start + width].T @ x) * (y[:, start : start + width].T @ y))
        for start in range(0, x.shape[1], width)
    )
    mean_sq = (
        (x_sq**2).mean()
        + (y_sq**2).mean()
        + 2.0 * x_sq.mean() * y_sq.mean()
        + 4.0 * gram_product / (len(x) * len(y))
        - 4.0 * (x_sq @ x / len(x)) @ y_mean
        - 4.0 * x_mean @ (y_sq @ y / len(y))
    )
    return float(np.sqrt(max(mean_sq - mean**2, 0.0)))


def wasserstein_sinkhorn(
    x: np.ndarray,
    y: np.ndarray,
    epsilon_factor: float = 0.05,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> float:
    """Entropic Sinkhorn OT cost on squared-Euclidean cost (adapted from pertpy/OTT)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    cost = cdist(x, y, metric="sqeuclidean")
    std = _sqeuclidean_std(x, y)
    epsilon = max(float(epsilon_factor * std), 1e-8)
    n = x.shape[0]
    m = y.shape[0]
    a = np.full(n, 1.0 / n)
    b = np.full(m, 1.0 / m)
    k = np.exp(-cost / epsilon)
    k = np.maximum(k, 1e-300)
    u = np.ones(n)
    v = np.ones(m)
    for _ in range(max_iter):
        u = a / (k @ v)
        v = b / (k.T @ u)
        if np.max(np.abs(k.T @ u * v - b)) < tol:
            break
    transport = (u[:, None] * k) * v[None, :]
    return float(np.sum(transport * cost))


def deg_overlap(
    true_deg_indices: list[int],
    predicted_delta: np.ndarray,
    k: int,
) -> dict[str, float]:
    """Overlap of ground-truth top-k DEGs with top-k absolute predicted-delta genes."""
    n_genes = len(predicted_delta)
    k_eff = min(k, n_genes, len(true_deg_indices))
    if k_eff <= 0:
        return {"k": 0.0, "overlap_fraction": 0.0, "jaccard": 0.0}
    pred_top = np.argsort(np.abs(predicted_delta))[::-1][:k_eff].tolist()
    true_top = true_deg_indices[:k_eff]
    inter = len(set(true_top) & set(pred_top))
    union = len(set(true_top) | set(pred_top))
    return {
        "k": float(k_eff),
        "overlap_fraction": float(inter / k_eff),
        "jaccard": float(inter / union) if union else 0.0,
    }


@dataclass
class PerturbationMetrics:
    perturbation: str
    num_deg: int
    mse: float
    pearson_delta: float
    pearson_distance: float
    edistance: float
    sym_kldiv: float
    wasserstein: float | None
    deg_overlap_fraction: float
    deg_jaccard: float
    n_imputed: int
    n_stimulated: int


def evaluate_condition_pair(
    perturbation: str,
    imputed: np.ndarray,
    stimulated: np.ndarray,
    control: np.ndarray,
    full_predicted_delta: np.ndarray,
    true_deg_indices_full: list[int],
    num_deg: int,
    compute_wasserstein: bool = False,
    imputed_dist: np.ndarray | None = None,
    stimulated_dist: np.ndarray | None = None,
    wasserstein_x: np.ndarray | None = None,
    wasserstein_y: np.ndarray | None = None,
) -> PerturbationMetrics:
    control_mean = control.mean(axis=0, dtype=np.float64)
    mse = mean_squared_distance(imputed, stimulated)
    pd = pearson_distance(imputed, stimulated, control_mean)
    corr = 1.0 - pd
    ed = energy_distance(
        imputed if imputed_dist is None else imputed_dist,
        stimulated if stimulated_dist is None else stimulated_dist,
    )
    skl = symmetric_kl(imputed, stimulated)
    if compute_wasserstein:
        was = wasserstein_sinkhorn(
            imputed if wasserstein_x is None else wasserstein_x,
            stimulated if wasserstein_y is None else wasserstein_y,
        )
    else:
        was = None
    overlap = deg_overlap(true_deg_indices_full, full_predicted_delta, num_deg)
    return PerturbationMetrics(
        perturbation=perturbation,
        num_deg=num_deg,
        mse=float(mse),
        pearson_delta=float(corr),
        pearson_distance=float(pd),
        edistance=float(ed),
        sym_kldiv=float(skl),
        wasserstein=was,
        deg_overlap_fraction=overlap["overlap_fraction"],
        deg_jaccard=overlap["jaccard"],
        n_imputed=int(imputed.shape[0]),
        n_stimulated=int(stimulated.shape[0]),
    )


def aggregate_metrics(metrics: list[PerturbationMetrics]) -> dict[str, Any]:
    if not metrics:
        raise ValueError("empty metrics")
    keys = [
        "mse",
        "pearson_delta",
        "pearson_distance",
        "edistance",
        "sym_kldiv",
        "deg_overlap_fraction",
        "deg_jaccard",
    ]
    out: dict[str, Any] = {"n_conditions": len(metrics)}
    for key in keys:
        vals = [getattr(m, key) for m in metrics]
        out[key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "median": float(np.median(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    was_vals = [m.wasserstein for m in metrics if m.wasserstein is not None]
    if was_vals:
        out["wasserstein"] = {
            "mean": float(np.mean(was_vals)),
            "std": float(np.std(was_vals, ddof=1)) if len(was_vals) > 1 else 0.0,
            "median": float(np.median(was_vals)),
            "min": float(np.min(was_vals)),
            "max": float(np.max(was_vals)),
        }
    return out
