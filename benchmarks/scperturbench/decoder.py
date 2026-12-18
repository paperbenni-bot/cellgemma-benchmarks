"""Fresh train-only ExpressionDecoder and Stage-1-only readout."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .config import (
    DECODER_HIDDEN_DIMS,
    DECODER_INPUT_DIM,
    DECODER_MAX_EXP_ARG,
    DECODER_OVERPREDICTION_ALPHA,
    SPLIT_ID,
)
from .data import condition_mean
from .prompts import feature_rows_for_generated_genes


class ExpressionDecoder(nn.Module):
    """CellGemma-style MLP decoder with bounded exponential non-negativity."""

    def __init__(
        self,
        input_dim: int = DECODER_INPUT_DIM,
        hidden_dims: tuple[int, ...] = DECODER_HIDDEN_DIMS,
        max_exp_arg: float = DECODER_MAX_EXP_ARG,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        d = input_dim + 1
        for hidden in hidden_dims:
            layers.extend([nn.Linear(d, hidden), nn.ReLU()])
            d = hidden
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, torch.tensor(eps), torch.tensor(-eps))
        ctrl_safe = torch.clamp(ctrl_safe, min=eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def asymmetric_mse(pred: torch.Tensor, target: torch.Tensor, alpha: float) -> torch.Tensor:
    diff2 = (pred - target) ** 2
    weights = torch.where(pred.abs() > target.abs(), torch.tensor(alpha), torch.tensor(1.0))
    return (weights * diff2).mean()


@dataclass
class TrainingInstances:
    features: np.ndarray
    control_values: np.ndarray
    targets: np.ndarray
    condition_names: list[str]


def load_generation_file(
    artifact_dir: Path, target_gene: str, kind: str = "full"
) -> dict[str, Any]:
    path = artifact_dir / "generations" / kind / f"{target_gene}.json"
    if not path.exists():
        raise FileNotFoundError(f"missing generation checkpoint: {path}")
    with path.open(encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)
    if data.get("status") != "ok":
        raise ValueError(f"generation checkpoint not ok: {path}")
    return data


def build_training_instances(
    artifact_dir: Path,
    train_conditions: list[str],
    gene_symbols: list[str],
    baseline_expr: np.ndarray,
    adata: Any,
    kind: str = "full",
) -> TrainingInstances:
    gene_to_idx = {g: i for i, g in enumerate(gene_symbols)}
    feature_rows: list[np.ndarray] = []
    control_rows: list[np.ndarray] = []
    target_rows: list[np.ndarray] = []
    condition_rows: list[str] = []
    for gene in train_conditions:
        record = load_generation_file(artifact_dir, gene, kind=kind)
        up = [str(x).upper() for x in record.get("parsed_up", [])]
        down = [str(x).upper() for x in record.get("parsed_down", [])]
        features, ctrl_vals, indices = feature_rows_for_generated_genes(
            up, down, gene_to_idx, baseline_expr
        )
        if features.shape[0] == 0:
            continue
        y_expr = condition_mean(adata, gene)
        target = y_expr[np.asarray(indices)] - baseline_expr[np.asarray(indices)]
        feature_rows.append(features)
        control_rows.append(ctrl_vals)
        target_rows.append(target.astype(np.float32))
        condition_rows.extend([gene] * len(indices))
    if not feature_rows:
        raise ValueError("no generated training instances available")
    return TrainingInstances(
        features=np.concatenate(feature_rows, axis=0).astype(np.float32),
        control_values=np.concatenate(control_rows, axis=0).astype(np.float32),
        targets=np.concatenate(target_rows, axis=0).astype(np.float32),
        condition_names=condition_rows,
    )


def train_decoder(
    instances: TrainingInstances,
    val_conditions: set[str] | None = None,
    max_epochs: int = 300,
    patience: int = 40,
    lr: float = 1e-3,
    batch_size: int = 4096,
    seed: int = 0,
    alpha: float = DECODER_OVERPREDICTION_ALPHA,
) -> tuple[ExpressionDecoder, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    condition_array = np.asarray(instances.condition_names)
    if val_conditions:
        val_mask = np.isin(condition_array, sorted(val_conditions))
    else:
        val_mask = np.zeros(len(condition_array), dtype=bool)
    if not val_mask.any():
        val_mask = np.zeros(len(condition_array), dtype=bool)
        val_mask[
            rng.choice(
                len(condition_array), size=max(1, int(0.1 * len(condition_array))), replace=False
            )
        ] = True
    train_mask = ~val_mask
    x_train = torch.tensor(instances.features[train_mask], dtype=torch.float32)
    c_train = torch.tensor(instances.control_values[train_mask], dtype=torch.float32)
    y_train = torch.tensor(instances.targets[train_mask], dtype=torch.float32)
    x_val = torch.tensor(instances.features[val_mask], dtype=torch.float32)
    c_val = torch.tensor(instances.control_values[val_mask], dtype=torch.float32)
    y_val = torch.tensor(instances.targets[val_mask], dtype=torch.float32)
    model = ExpressionDecoder()
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    best_val = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    n_train = x_train.shape[0]
    history: list[dict[str, float]] = []
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n_train)
        total_loss = 0.0
        batches = 0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            if idx.numel() < 2:
                continue
            pred = model(x_train[idx], c_train[idx])
            loss = asymmetric_mse(pred, y_train[idx].view(-1, 1), alpha)
            optim.zero_grad()
            loss.backward()
            optim.step()
            total_loss += float(loss.item())
            batches += 1
        model.eval()
        with torch.no_grad():
            val_pred = model(x_val, c_val)
            val_loss = float(asymmetric_mse(val_pred, y_val.view(-1, 1), alpha).item())
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": total_loss / max(batches, 1),
                "val_loss": val_loss,
            }
        )
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    report = {
        "n_instances_total": int(len(instances.targets)),
        "n_instances_train": int(x_train.shape[0]),
        "n_instances_val": int(x_val.shape[0]),
        "train_conditions": sorted(set(condition_array[train_mask].tolist())),
        "val_conditions": sorted(set(condition_array[val_mask].tolist())),
        "best_val_asymmetric_mse": best_val,
        "epochs_run": len(history),
        "final_history": history[-5:],
        "alpha": alpha,
        "architecture": {"input_dim": DECODER_INPUT_DIM, "hidden_dims": list(DECODER_HIDDEN_DIMS)},
    }
    return model, report


def save_decoder(model: ExpressionDecoder, report: dict[str, Any], artifact_dir: Path) -> None:
    out_dir = artifact_dir / "decoder"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    config = {
        "input_dim": DECODER_INPUT_DIM,
        "hidden_dims": list(DECODER_HIDDEN_DIMS),
        "max_exp_arg": DECODER_MAX_EXP_ARG,
        "overprediction_alpha": DECODER_OVERPREDICTION_ALPHA,
        "trained_split_id": SPLIT_ID,
        "training_report": report,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def load_decoder(artifact_dir: Path) -> ExpressionDecoder:
    model = ExpressionDecoder()
    model.load_state_dict(
        torch.load(artifact_dir / "decoder" / "model.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    return model


def reconstruct_with_decoder(
    model: ExpressionDecoder,
    up: list[str],
    down: list[str],
    gene_symbols: list[str],
    baseline_expr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    gene_to_idx = {g: i for i, g in enumerate(gene_symbols)}
    features, ctrl_vals, indices = feature_rows_for_generated_genes(
        up, down, gene_to_idx, baseline_expr
    )
    residual = np.zeros(len(gene_symbols), dtype=np.float64)
    if features.shape[0] > 0:
        with torch.no_grad():
            pred = (
                model(
                    torch.tensor(features, dtype=torch.float32),
                    torch.tensor(ctrl_vals, dtype=torch.float32),
                )
                .detach()
                .cpu()
                .numpy()
                .reshape(-1)
            )
        residual[np.asarray(indices)] = pred.astype(np.float64)
    predicted_expr = baseline_expr + residual
    return predicted_expr, residual


def stage1_only_prediction(
    up: list[str],
    down: list[str],
    gene_symbols: list[str],
    baseline_expr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    gene_to_idx = {g: i for i, g in enumerate(gene_symbols)}
    residual = np.zeros(len(gene_symbols), dtype=np.float64)
    for sign, genes in ((1.0, up), (-1.0, down)):
        for rank, gene in enumerate(genes):
            idx = gene_to_idx.get(gene)
            if idx is None:
                continue
            residual[idx] = sign / math.sqrt(rank + 1.0)
    predicted_expr = baseline_expr + residual
    return predicted_expr, residual
