"""
Cross-Modal Reasoning Fusion (CMRF) Module for ValueBind.

This module implements the fusion mechanism as specified in the paper:
- Confidence estimation: conf = sigmoid(w_m^T * z^(m) + b_m)
- Multi-head cross-attention with 8 heads
- Centroid-based conflict gate: centroid = (1/3) * sum of z^(m)
- Conflict score: delta^(m) = ReLU(||z^(m) - centroid||_2 - theta)
- Gated attention: alpha_tilde^(m) proportional to conf * exp(-lambda_delta * delta^(m))

Per the paper:
    L_conf = (1/N) * sum_i sum_m delta_i^(m)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, List, Union, Any
import math


@dataclass
class CMRFConfig:
    num_heads: int = 8
    attention_dropout: float = 0.1
    conflict_threshold: float = 0.5
    conflict_lambda: float = 0.1
    use_confidence_gating: bool = True
    use_conflict_detection: bool = True
    use_graph_reasoning: bool = False
    use_hierarchical_fusion: bool = True
    use_modality_embedding: bool = True
    use_adaptive_fusion: bool = True
    fusion_temperature: float = 1.0
    modality_embedding_dim: int = 64
    num_fusion_layers: int = 2
    use_route_attention: bool = True
    route_network_depth: int = 3
    use_knowledge_distillation: bool = False
    distillation_alpha: float = 0.5
    use_contrastive_alignment: bool = False
    contrastive_temperature: float = 0.1
    use_cross_attention_dropout: bool = True
    use_residual_fusion: bool = True
    use_gate_fusion: bool = True
    gate_type: str = "sigmoid"
    use_dynamic_fusion: bool = False


class ModalityEmbedding(nn.Module):
    """Learnable modality embeddings for positional encoding."""

    def __init__(self, num_modalities: int = 3, embedding_dim: int = 64):
        super().__init__()
        self.embeddings = nn.Parameter(torch.randn(num_modalities, embedding_dim) * 0.02)

    def forward(self) -> torch.Tensor:
        return self.embeddings


class PaperCentroidConflictGate(nn.Module):
    """
    Centroid-Based Conflict Gate as specified in the paper.

    Per the paper:
        centroid = (1/3) * sum_{m in {v,t,n}} z^(m)
        delta^(m) = ReLU(||z^(m) - centroid||_2 - theta)

    This is a simpler implementation than the default CentroidBasedConflictGate,
    matching the paper exactly.
    """

    def __init__(self, embedding_dim: int, threshold: float = 0.5):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.threshold = threshold

    def forward(
        self,
        embeddings: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        modalities = list(embeddings.keys())
        stacked = torch.stack([embeddings[m] for m in modalities], dim=1)

        centroid = stacked.mean(dim=1)

        conflict_scores = {}
        for modality in modalities:
            distance = torch.norm(embeddings[modality] - centroid, p=2, dim=-1)
            conflict_score = F.relu(distance - self.threshold)
            conflict_scores[modality] = conflict_score

        return conflict_scores, centroid


class ConfidenceEstimator(nn.Module):
    """
    Per-modality confidence estimation.

    Per the paper: conf^(m) = sigmoid(w_m^T * z^(m) + b_m)
    """

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.confidence_weight = nn.Linear(embedding_dim, 1, bias=True)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        raw_confidence = self.confidence_weight(embedding)
        confidence = torch.sigmoid(raw_confidence)
        return confidence


class MultiHeadCrossAttention(nn.Module):
    """
    Multi-head cross-attention as specified in the paper.

    Per the paper: 8-head attention operates over the three modality embeddings.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        assert embedding_dim % num_heads == 0

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(embedding_dim, embedding_dim)
        self.k_proj = nn.Linear(embedding_dim, embedding_dim)
        self.v_proj = nn.Linear(embedding_dim, embedding_dim)
        self.out_proj = nn.Linear(embedding_dim, embedding_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = query.size(0)

        q = self.q_proj(query).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).contiguous().view(batch_size, -1, self.embedding_dim)
        out = self.out_proj(out)

        return out, attn


class CrossModalReasoningFusion(nn.Module):
    """
    Cross-Modal Reasoning Fusion (CMRF) as specified in the paper.

    Per the paper:
    1. Confidence estimation: conf^(m) = sigmoid(w_m^T * z^(m) + b_m)
    2. Multi-head cross-attention (8 heads) over modality embeddings
    3. Centroid-based conflict gate detecting unreliable modalities
    4. Gated attention: alpha_tilde^(m) proportional to conf * exp(-lambda_delta * delta)

    The fused representation z_fuse is then passed to the hierarchical decoder.
    """

    def __init__(self, config: Optional[CMRFConfig] = None, embedding_dim: int = 256):
        super().__init__()

        if config is None:
            config = CMRFConfig()

        self.config = config
        self.embedding_dim = embedding_dim

        if config.use_confidence_gating:
            self.confidence_estimators = nn.ModuleDict({
                modality: ConfidenceEstimator(embedding_dim)
                for modality in ["visual", "textual", "numeric"]
            })

        if config.use_conflict_detection:
            self.conflict_gate = PaperCentroidConflictGate(
                embedding_dim=embedding_dim,
                threshold=config.conflict_threshold
            )

        self.cross_attention = MultiHeadCrossAttention(
            embedding_dim=embedding_dim,
            num_heads=config.num_heads,
            dropout=config.attention_dropout
        )

        if config.use_modality_embedding:
            self.modality_embedding = ModalityEmbedding(
                num_modalities=3,
                embedding_dim=config.modality_embedding_dim
            )
            self.modality_proj = nn.Linear(config.modality_embedding_dim, embedding_dim)

        self.fusion_layer_norm = nn.LayerNorm(embedding_dim)

        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.GELU(),
            nn.Dropout(config.attention_dropout),
            nn.Linear(embedding_dim * 4, embedding_dim),
            nn.Dropout(config.attention_dropout)
        )

        self.ffn_norm = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        uvrs_embeddings: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Forward pass through CMRF implementing gated cross-modal fusion.

        Per the paper:
            conf^(m) = sigmoid(w_m^T * z^(m) + b_m)
            delta^(m) = ReLU(||z^(m) - centroid||_2 - theta)
            alpha_tilde^(m) = conf^(m) * exp(-lambda_delta * delta^(m)) / sum
            z_fuse = sum_m alpha_tilde^(m) * z_tilde^(m)

        Args:
            uvrs_embeddings: Dict mapping modality name to UVRS embedding tensor

        Returns:
            Tuple of (fused_features, confidences, conflict_scores)
        """
        modalities = list(uvrs_embeddings.keys())
        stacked = torch.stack([uvrs_embeddings[m] for m in modalities], dim=1)

        confidences = {}
        if self.config.use_confidence_gating:
            for modality in modalities:
                conf = self.confidence_estimators[modality](uvrs_embeddings[modality])
                confidences[modality] = conf.squeeze(-1)

        conflict_scores = {}
        centroid = None
        if self.config.use_conflict_detection:
            conflict_scores, centroid = self.conflict_gate(uvrs_embeddings)

        attended, _ = self.cross_attention(stacked, stacked, stacked)

        if self.config.use_confidence_gating and self.config.use_conflict_detection and confidences and conflict_scores:
            gate_weights = []
            for modality in modalities:
                conf = confidences[modality]
                delta = conflict_scores.get(modality, torch.zeros_like(conf))
                weight = conf * torch.exp(-self.config.conflict_lambda * delta)
                gate_weights.append(weight)

            gate_weights_stacked = torch.stack(gate_weights, dim=-1)
            normalized_weights = F.softmax(gate_weights_stacked, dim=-1)

            attended_weighted = attended * normalized_weights.unsqueeze(-1)
            fused = attended_weighted.sum(dim=1)
        else:
            fused = attended.mean(dim=1)

            if centroid is not None:
                fused = fused + self.config.conflict_lambda * centroid

        fused = self.fusion_layer_norm(fused)

        ffn_out = self.ffn(fused)
        fused = fused + ffn_out
        fused = self.ffn_norm(fused)

        return fused, confidences, conflict_scores


class FusionBlock(nn.Module):
    """
    Single fusion block with self-attention and feed-forward network.
    """

    def __init__(self, embedding_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()

        self.self_attention = MultiHeadCrossAttention(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout
        )

        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim * 4, embedding_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attended, _ = self.self_attention(x, x, x)
        x = self.norm1(x + attended)

        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        return x


def create_cmrf(config: Optional[CMRFConfig] = None, embedding_dim: int = 256) -> CrossModalReasoningFusion:
    """Factory function to create CMRF module."""
    if config is None:
        config = CMRFConfig()
    return CrossModalReasoningFusion(config, embedding_dim)
