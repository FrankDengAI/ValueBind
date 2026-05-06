"""
Total Loss for ValueBind combining all loss components.

Per the paper (Equation 8):
    L = L_Huber + lambda_1 * L_CE + lambda_2 * L_VFCL + lambda_3 * L_conf

where loss weights (lambda_1, lambda_2, lambda_3) = (0.5, 0.1, 0.05) are determined
via validation grid search.

Components:
    - L_Huber: Huber regression loss for price prediction
    - L_CE: Cross-entropy classification loss for overall grade
    - L_VFCL: Value-Factor Calibration Loss for factor-wise supervision
    - L_conf: Conflict regularization loss encouraging cross-modal coherence
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict, Tuple, Optional


@dataclass
class TotalLossConfig:
    regression_loss_type: str = "huber"
    lambda_regression: float = 1.0
    lambda_grade: float = 0.5
    lambda_vfcl: float = 0.1
    lambda_conflict: float = 0.05
    huber_delta: float = 1.0
    use_gradient_penalty: bool = False
    gradient_penalty_weight: float = 1.0


class HuberLoss(nn.Module):
    """
    Huber loss for robust regression.

    Per the paper: Huber regression balances robustness to outliers
    with sensitivity to small errors for price prediction.
    """

    def __init__(self, delta: float = 1.0):
        super().__init__()
        self.delta = delta

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.huber_loss(
            predictions.squeeze(-1) if predictions.dim() > 1 else predictions,
            targets,
            delta=self.delta
        )


class MSELoss(nn.Module):
    """Mean Squared Error loss for price regression."""

    def __init__(self):
        super().__init__()

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(
            predictions.squeeze(-1) if predictions.dim() > 1 else predictions,
            targets
        )


class RMSELoss(nn.Module):
    """Root Mean Squared Error loss for price regression."""

    def __init__(self):
        super().__init__()

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(F.mse_loss(
            predictions.squeeze(-1) if predictions.dim() > 1 else predictions,
            targets
        ))


class CrossEntropyClassificationLoss(nn.Module):
    """
    Cross-entropy loss for overall grade classification.

    Per the paper: Softmax classification head produces overall grade.
    """

    def __init__(self, class_weights: Optional[torch.Tensor] = None):
        super().__init__()
        if class_weights is not None:
            self.loss_fn = nn.CrossEntropyLoss(weight=class_weights)
        else:
            self.loss_fn = nn.CrossEntropyLoss()

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        return self.loss_fn(predictions, targets)


class ConflictRegularizationLoss(nn.Module):
    """
    Conflict regularization loss for cross-modal coherence.

    Per the paper: L_conf = (1/N) * sum_i sum_m delta_i^(m)
    encourages cross-modal coherence by penalizing high conflict scores.

    The conflict score delta^(m) = ReLU(||z^(m) - z_centroid||_2 - theta)
    detects outlier modalities that violate distributional alignment.
    """

    def __init__(self):
        super().__init__()

    def forward(self, conflict_scores: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute conflict regularization loss.

        Args:
            conflict_scores: Dict mapping modality name to conflict tensor

        Returns:
            Average conflict score across modalities
        """
        total_conflict = 0.0
        num_modalities = 0

        for modality, scores in conflict_scores.items():
            if scores is not None:
                total_conflict += scores.mean()
                num_modalities += 1

        if num_modalities > 0:
            return total_conflict / num_modalities
        return torch.tensor(0.0, requires_grad=True)


class GradientPenalty(nn.Module):
    """
    Gradient penalty for Wasserstein-style training stability.

    Optional regularization to enforce Lipschitz continuity.
    """

    def __init__(self, penalty_weight: float = 1.0):
        super().__init__()
        self.penalty_weight = penalty_weight

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        gradients = torch.autograd.grad(
            outputs=predictions,
            inputs=targets,
            grad_outputs=torch.ones_like(predictions),
            create_graph=True,
            retain_graph=True
        )[0]

        gradients = gradients.view(targets.size(0), -1)
        gradient_norm = torch.sqrt((gradients ** 2).sum(dim=1) + 1e-12)
        penalty = (gradient_norm - 1.0) ** 2

        return self.penalty_weight * penalty.mean()


class TotalLoss(nn.Module):
    """
    Total loss combining all ValueBind loss components.

    Per the paper (Equation 8):
        L = L_Huber + lambda_1 * L_CE + lambda_2 * L_VFCL + lambda_3 * L_conf

    with (lambda_1, lambda_2, lambda_3) = (0.5, 0.1, 0.05).
    """

    def __init__(self, config: Optional[TotalLossConfig] = None):
        super().__init__()

        if config is None:
            config = TotalLossConfig()

        self.config = config

        if config.regression_loss_type == "huber":
            self.regression_loss = HuberLoss(delta=config.huber_delta)
        elif config.regression_loss_type == "mse":
            self.regression_loss = MSELoss()
        elif config.regression_loss_type == "rmse":
            self.regression_loss = RMSELoss()
        else:
            self.regression_loss = HuberLoss(delta=config.huber_delta)

        self.ce_loss = CrossEntropyClassificationLoss()
        self.conflict_loss = ConflictRegularizationLoss()

        if config.use_gradient_penalty:
            self.gradient_penalty = GradientPenalty(
                penalty_weight=config.gradient_penalty_weight
            )
        else:
            self.gradient_penalty = None

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        grade_logits: Optional[torch.Tensor] = None,
        grade_targets: Optional[torch.Tensor] = None,
        conflict_scores: Optional[Dict[str, torch.Tensor]] = None,
        vfcl_loss_value: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute total loss for ValueBind.

        Args:
            predictions: Price predictions (B,) or (B, 1)
            targets: Ground-truth prices (B,)
            grade_logits: Grade classification logits (B, num_grades)
            grade_targets: Ground-truth grade labels (B,)
            conflict_scores: Dict of conflict scores per modality
            vfcl_loss_value: Pre-computed VFCL loss value

        Returns:
            Tuple of (total_loss, loss_components_dict)
        """
        loss_components = {}

        price_loss = self.regression_loss(predictions, targets)
        loss_components["regression"] = price_loss.item()

        total_loss = self.config.lambda_regression * price_loss

        if grade_logits is not None and grade_targets is not None:
            ce_loss = self.ce_loss(grade_logits, grade_targets)
            loss_components["grade_classification"] = ce_loss.item()
            total_loss = total_loss + self.config.lambda_grade * ce_loss

        if vfcl_loss_value is not None:
            loss_components["vfcl"] = vfcl_loss_value.item()
            total_loss = total_loss + self.config.lambda_vfcl * vfcl_loss_value

        if conflict_scores is not None:
            conf_loss = self.conflict_loss(conflict_scores)
            loss_components["conflict_regularization"] = conf_loss.item()
            total_loss = total_loss + self.config.lambda_conflict * conf_loss

        if self.gradient_penalty is not None:
            gp_loss = self.gradient_penalty(predictions, targets)
            loss_components["gradient_penalty"] = gp_loss.item()
            total_loss = total_loss + gp_loss

        loss_components["total"] = total_loss.item()

        return total_loss, loss_components


def create_total_loss(config: Optional[TotalLossConfig] = None) -> TotalLoss:
    """
    Factory function to create TotalLoss module.

    Args:
        config: Optional TotalLossConfig. Uses default if None.

    Returns:
        Configured TotalLoss module
    """
    if config is None:
        config = TotalLossConfig()
    return TotalLoss(config)


def get_default_loss_weights() -> Dict[str, float]:
    """
    Get default loss weights as specified in the paper.

    Returns:
        Dict mapping loss name to weight value
    """
    return {
        "lambda_regression": 1.0,
        "lambda_grade": 0.5,
        "lambda_vfcl": 0.1,
        "lambda_conflict": 0.05
    }
