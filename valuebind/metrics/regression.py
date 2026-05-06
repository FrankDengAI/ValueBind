"""
Lightweight metric functions on torch tensors (batch-level reductions).

Kept dependency-free beyond torch so they can be reused in tests, baselines,
and offline CSV evaluation without importing the full model stack.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean absolute error over all elements."""
    return (pred - target).abs().mean()


def rmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Root mean squared error over all elements."""
    return torch.sqrt(F.mse_loss(pred, target))


def mape(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Mean absolute percentage error (fraction, not percent)."""
    return ((pred - target).abs() / (target.abs() + eps)).mean()


def relative_error_percent(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Average |pred-target| / |target| in percent points (0-100 scale)."""
    return 100.0 * mape(pred, target, eps=eps)


def acc_within_relative(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.10,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Fraction of samples where |pred-target| / |target| <= threshold.

    pred/target are 1-D tensors of length B.
    """
    if pred.ndim != 1 or target.ndim != 1:
        raise ValueError("acc_within_relative expects 1-D tensors of shape (B,)")
    rel = (pred - target).abs() / (target.abs() + eps)
    return (rel <= threshold).float().mean()


def huber_loss_scalar(
    pred: torch.Tensor,
    target: torch.Tensor,
    delta: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Scalar Huber loss with explicit reduction."""
    return F.smooth_l1_loss(pred, target, beta=delta, reduction=reduction)  # type: ignore[arg-type]


def summarize_batch(
    pred: torch.Tensor,
    target: torch.Tensor,
    rel_threshold: float = 0.10,
) -> dict[str, float]:
    """Return a dict of floats for logging one validation batch."""
    pred1 = pred.view(-1)
    tgt1 = target.view(-1)
    return {
        "mae": float(mae(pred1, tgt1).item()),
        "rmse": float(rmse(pred1, tgt1).item()),
        "rel_err_pct": float(relative_error_percent(pred1, tgt1).item()),
        f"acc_at_{int(rel_threshold * 100)}pct": float(
            acc_within_relative(pred1, tgt1, threshold=rel_threshold).item()
        ),
    }


def moving_average(values: list[float], window: int) -> list[float]:
    """Simple causal moving average for plotting learning curves without extra deps."""
    if window <= 0:
        raise ValueError("window must be positive")
    out: list[float] = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        chunk = values[start : i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def safe_div(num: torch.Tensor, den: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Elementwise num / (den + eps) with broadcast rules of torch."""
    return num / (den + eps)
