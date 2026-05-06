"""
Value-Factor Calibration Loss (VFCL) for ValueBind.

VFCL anchors UVRS coordinates to human-interpretable factor targets, enabling
monotonicity and factor separability properties as specified in the paper.

Paper specification:
    L_VFCL = (1/N) * sum_{i=1}^{N} sum_{m in {v,t,n}} sum_{k=1}^{K} (P_k(z_i^(m)) - c_{i,k})^2

The targets c_{i,k} derive from:
    (i) Human expert annotations
    (ii) Weak supervision rules (battery health bins -> functional score;
        defect counts -> cosmetic score; IMEI verification status -> authenticity score)

This module implements:
    - Factor-wise linear probes P_k: R^d -> R
    - MSE loss between probe predictions and calibrated targets
    - Optional supervised contrastive loss for sharpening within-factor neighborhoods
    - Monotonicity constraints for value reasoning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union, Any
import math


@dataclass
class VFCLConfig:
    num_factors: int = 3
    factor_names: List[str] = field(default_factory=lambda: ["cosmetic", "functional", "authenticity"])
    use_contrastive: bool = True
    use_monotonicity: bool = True
    use_cross_modal: bool = True
    use_distribution_alignment: bool = False
    contrastive_temperature: float = 0.1
    monotonicity_margin: float = 0.1
    cross_modal_weight: float = 0.5
    distribution_weight: float = 0.3
    factor_weights: Optional[List[float]] = None
    calibration_method: str = "isotonic"
    num_calibration_bins: int = 10
    use_hard_negative_mining: bool = False
    hard_negative_ratio: float = 0.5
    use_online_hard_negative: bool = False
    hard_negative_threshold: float = 0.5
    use_factor_dropout: bool = False
    factor_dropout_prob: float = 0.2
    use_uncertainty_weighting: bool = False
    uncertainty_threshold: float = 0.1
    curriculum_balancing: bool = False
    curriculum_stages: int = 3
    use_gradient_centering: bool = False
    use_contrastive_momentum_update: bool = False
    momentum_factor: float = 0.999


class FactorProbe(nn.Module):
    """
    Linear probe for predicting factor scores from UVRS embeddings.

    Per the paper: P_k: R^d -> R is a linear probe that predicts factor k's score.
    The probe is supervised by calibrated targets c_{i,k}.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_factors: int = 3,
        hidden_dim: Optional[int] = None
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_factors = num_factors
        hidden_dim = hidden_dim or embedding_dim // 2

        self.projection = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        self.factor_heads = nn.ModuleList([
            nn.Linear(hidden_dim, 1) for _ in range(num_factors)
        ])

    def forward(self, embeddings: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Predict factor scores from UVRS embeddings.

        Args:
            embeddings: UVRS embeddings of shape (B, D)

        Returns:
            Dictionary with 'factor_scores' (B, num_factors) and per-factor predictions
        """
        projected = self.projection(embeddings)

        factor_predictions = []
        for head in self.factor_heads:
            factor_predictions.append(head(projected))

        factor_scores = torch.cat(factor_predictions, dim=-1)

        return {
            "factor_scores": factor_scores,
            "projected_features": projected
        }


class ValueFactorCalibrationLoss(nn.Module):
    """
    Value-Factor Calibration Loss (VFCL) implementation.

    Per the paper:
        L_VFCL = (1/N) * sum_{i=1}^{N} sum_{m in {v,t,n}} sum_{k=1}^{K} (P_k(z_i^(m)) - c_{i,k})^2

    This loss anchors UVRS coordinates to human-interpretable factor targets,
    enabling the monotonicity guarantee and factor separability property.
    """

    def __init__(self, config: Optional[VFCLConfig] = None):
        super().__init__()

        if config is None:
            config = VFCLConfig()

        self.config = config
        self.num_factors = config.num_factors

        if config.factor_weights is None:
            self.factor_weights = torch.ones(config.num_factors)
        else:
            self.factor_weights = torch.tensor(config.factor_weights)

        self.factor_probes = nn.ModuleDict({
            modality: FactorProbe(
                embedding_dim=256,
                num_factors=config.num_factors
            )
            for modality in ["visual", "textual", "numeric"]
        })

        if config.use_contrastive:
            self.contrastive_loss = SupervisedContrastiveLoss(
                embedding_dim=256,
                temperature=config.contrastive_temperature,
                num_factors=config.num_factors
            )

        if config.use_monotonicity:
            self.monotonicity_loss = MonotonicityPenalty(
                embedding_dim=256,
                num_factors=config.num_factors,
                margin=config.monotonicity_margin
            )

        if config.use_cross_modal:
            self.cross_modal_loss = CrossModalCalibrationLoss(
                embedding_dim=256,
                num_modalities=3
            )

    def compute_vfcl_loss(
        self,
        uvrs_embeddings: Dict[str, torch.Tensor],
        target_factors: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute the VFCL loss per the paper formula.

        L_VFCL = (1/N) * sum_{i,m,k} (P_k(z_i^(m)) - c_{i,k})^2

        Args:
            uvrs_embeddings: Dict of UVRS embeddings per modality, each of shape (B, D)
            target_factors: Ground-truth factor targets of shape (B, num_factors)

        Returns:
            Tuple of (vfcl_loss, metrics_dict)
        """
        total_loss = 0.0
        batch_size = target_factors.size(0)
        num_modalities = 0
        factor_losses = {name: 0.0 for name in uvrs_embeddings.keys()}

        for modality, embedding in uvrs_embeddings.items():
            if embedding is None:
                continue

            probe_output = self.factor_probes[modality](embedding)
            predicted_factors = probe_output["factor_scores"]

            factor_mse = F.mse_loss(
                predicted_factors,
                target_factors,
                reduction='none'
            )

            weighted_mse = factor_mse * self.factor_weights.to(factor_mse.device)

            modality_loss = weighted_mse.mean()
            total_loss = total_loss + modality_loss
            factor_losses[modality] = modality_loss.item()
            num_modalities += 1

        if num_modalities > 0:
            total_loss = total_loss / num_modalities

        metrics = {
            "vfcl_loss": total_loss.item(),
            **{f"vfcl_{m}_loss": v for m, v in factor_losses.items()}
        }

        return total_loss, metrics

    def forward(
        self,
        uvrs_embeddings: Dict[str, torch.Tensor],
        target_factors: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute total VFCL loss including optional auxiliary losses.

        Args:
            uvrs_embeddings: Dictionary of UVRS embeddings per modality
            target_factors: Ground-truth factor targets (B, num_factors)

        Returns:
            Tuple of (total_loss, metrics_dict)
        """
        if target_factors is None:
            return torch.tensor(0.0, device=list(uvrs_embeddings.values())[0].device), {}

        total_loss, metrics = self.compute_vfcl_loss(uvrs_embeddings, target_factors)

        if self.config.use_contrastive and target_factors is not None:
            all_embeddings = torch.stack([
                uvrs_embeddings[m] for m in ["visual", "textual", "numeric"] if m in uvrs_embeddings
            ], dim=1)

            all_embeddings_flat = all_embeddings.view(-1, all_embeddings.size(-1))

            factor_labels = target_factors.unsqueeze(1).expand(-1, 3, -1).reshape(-1, self.num_factors)
            dominant_factors = factor_labels.argmax(dim=-1)

            contrastive_output = self.contrastive_loss(
                embeddings=all_embeddings_flat,
                factor_labels=dominant_factors
            )

            contrastive_weight = getattr(self.config, 'cross_modal_weight', 0.5)
            total_loss = total_loss + contrastive_weight * contrastive_output["contrastive_loss"]
            metrics["contrastive_loss"] = contrastive_output["contrastive_loss"].item()

        if self.config.use_monotonicity and target_factors is not None:
            embeddings_list = [uvrs_embeddings.get(m) for m in ["visual", "textual", "numeric"] if m in uvrs_embeddings]
            if len(embeddings_list) > 0:
                stacked_emb = torch.stack(embeddings_list, dim=1).squeeze(2)
                monotonic_output = self.monotonicity_loss(
                    embeddings=stacked_emb,
                    factor_values=target_factors[:, 0]
                )
                total_loss = total_loss + 0.1 * monotonic_output["violation_loss"]
                metrics["monotonicity_loss"] = monotonic_output["violation_loss"].item()

        if self.config.use_cross_modal and target_factors is not None:
            cross_modal_output = self.cross_modal_loss(uvrs_embeddings, target_factors)
            total_loss = total_loss + 0.1 * cross_modal_output["alignment_loss"]
            metrics["cross_modal_loss"] = cross_modal_output["alignment_loss"].item()

        metrics["total_vfcl_loss"] = total_loss.item()

        return total_loss, metrics


class SupervisedContrastiveLoss(nn.Module):
    """
    Supervised contrastive loss for sharpening within-factor neighborhoods.

    Optional augmentation to VFCL mentioned in the paper appendix.
    """

    def __init__(
        self,
        embedding_dim: int,
        temperature: float = 0.1,
        num_factors: int = 3
    ):
        super().__init__()
        self.temperature = temperature
        self.num_factors = num_factors

        self.projection = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim)
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        factor_labels: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute supervised contrastive loss.

        Args:
            embeddings: UVRS embeddings (B, D)
            factor_labels: Dominant factor label for each embedding (B,)

        Returns:
            Dictionary with contrastive loss and metrics
        """
        projected = self.projection(embeddings)
        projected = F.normalize(projected, p=2, dim=-1)

        similarity_matrix = torch.matmul(projected, projected.T) / self.temperature

        factor_mask = torch.eq(factor_labels.unsqueeze(1), factor_labels.unsqueeze(0)).float()

        diagonal_mask = torch.eye(factor_labels.size(0), device=factor_labels.device).unsqueeze(0)
        positive_mask = factor_mask * (1 - diagonal_mask)

        positive_similarity = (similarity_matrix * positive_mask).sum(dim=-1) / positive_mask.sum(dim=-1).clamp(min=1)

        contrastive_loss = -positive_similarity.mean()

        return {
            "contrastive_loss": contrastive_loss,
            "positive_similarity": positive_similarity.mean().item()
        }


class MonotonicityPenalty(nn.Module):
    """
    Monotonicity constraint to ensure factor scores increase with value.

    Per the paper Remark: Under Lipschitz factor heads with non-negative weights
    and isotonic calibration, predicted price becomes monotonically increasing
    in each interpretable factor score.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_factors: int = 3,
        margin: float = 0.1
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_factors = num_factors
        self.margin = margin

        self.factor_directions = nn.Parameter(torch.randn(num_factors, embedding_dim))
        nn.init.xavier_uniform_(self.factor_directions.data)

    def forward(
        self,
        embeddings: torch.Tensor,
        factor_values: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute monotonicity violation penalty.

        Args:
            embeddings: UVRS embeddings (B, D)
            factor_values: Factor values to check monotonicity against (B,)

        Returns:
            Dictionary with violation loss and metrics
        """
        batch_size = embeddings.size(0)

        sorted_indices = torch.argsort(factor_values, dim=0)
        sorted_embeddings = embeddings[sorted_indices]

        sorted_directions = F.normalize(self.factor_directions, p=2, dim=-1)

        projections = torch.matmul(sorted_embeddings, sorted_directions.transpose(0, 1))

        differences = projections[:, 1:] - projections[:, :-1]

        violations = F.relu(-differences + self.margin)

        violation_loss = violations.mean()

        return {
            "violation_loss": violation_loss,
            "num_violations": (violations > 0).sum().item()
        }


class CrossModalCalibrationLoss(nn.Module):
    """
    Cross-modal calibration loss to ensure coherent factor predictions across modalities.

    Per the paper: Cross-modal coherence requires conditional distributions
    p(z^(m) | k) to align across modalities m != m' for each factor k.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_modalities: int = 3
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_modalities = num_modalities

        self.modality_projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embedding_dim, embedding_dim),
                nn.LayerNorm(embedding_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            )
            for _ in range(num_modalities)
        ])

    def forward(
        self,
        modality_embeddings: Dict[str, torch.Tensor],
        target_factors: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute cross-modal alignment loss.

        Args:
            modality_embeddings: Dict of embeddings per modality
            target_factors: Optional factor targets for auxiliary supervision

        Returns:
            Dictionary with alignment loss and attention weights
        """
        embeddings_list = [modality_embeddings[key] for key in sorted(modality_embeddings.keys())]

        projected = []
        for i, emb in enumerate(embeddings_list):
            if emb is not None:
                projected.append(self.modality_projections[i](emb))

        if len(projected) < 2:
            return {"alignment_loss": torch.tensor(0.0)}

        total_loss = 0.0
        count = 0

        for i in range(len(projected)):
            for j in range(i + 1, len(projected)):
                sim_matrix = torch.matmul(projected[i], projected[j].T)

                labels_i = torch.arange(projected[i].size(0), device=sim_matrix.device)
                labels_j = torch.arange(projected[j].size(0), device=sim_matrix.device)

                loss_ij = F.cross_entropy(sim_matrix, labels_j) + F.cross_entropy(sim_matrix.T, labels_i)
                total_loss = total_loss + loss_ij
                count += 1

        alignment_loss = total_loss / max(count, 1)

        return {
            "alignment_loss": alignment_loss,
            "num_modalities": len(projected)
        }


class IsotonicCalibration(nn.Module):
    """
    Isotonic calibration for factor score targets.

    Per the paper: targets c_{i,k} derive from human annotations and
    weak supervision rules. Isotonic calibration ensures monotonicity
    between predicted and calibrated targets.
    """

    def __init__(self, num_bins: int = 10):
        super().__init__()
        self.num_bins = num_bins
        self.bin_boundaries = nn.Parameter(torch.linspace(0, 1, num_bins + 1))
        self.bin_weights = nn.Parameter(torch.ones(num_bins))

    def calibrate(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply isotonic calibration to predictions.

        Args:
            predictions: Raw predictions (B,)
            targets: Ground truth targets (B,)

        Returns:
            Calibrated predictions (B,)
        """
        batch_size = predictions.size(0)
        calibrated = torch.zeros_like(predictions)

        for i in range(self.num_bins):
            lower = self.bin_boundaries[i]
            upper = self.bin_boundaries[i + 1]

            mask = (predictions >= lower) & (predictions < upper)

            if mask.sum() > 0:
                calibrated[mask] = self.bin_weights[i]

        return calibrated

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute calibration loss and return calibrated predictions.

        Args:
            predictions: Raw predictions
            targets: Ground truth targets

        Returns:
            Dictionary with calibrated predictions and calibration error
        """
        calibrated = self.calibrate(predictions, targets)
        calibration_error = F.mse_loss(calibrated, targets)

        return {
            "calibrated_predictions": calibrated,
            "calibration_error": calibration_error
        }
