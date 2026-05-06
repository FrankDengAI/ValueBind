"""
UVRS (Unified Value Reasoning Space) projection layer for ValueBind.

This module implements the value-oriented projections that map modality-specific
features into the Unified Value Reasoning Space (UVRS).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class UVRSProjectionConfig:
    embedding_dim: int = 256
    num_factors: int = 3
    factor_names: List[str] = None
    mlp_hidden_dim: int = 512
    dropout: float = 0.1
    # Optional fields kept for API compatibility with training entrypoints / defaults.
    use_layer_norm: bool = True
    factor_probe_dim: int = 64

    def __post_init__(self):
        if self.factor_names is None:
            self.factor_names = ["cosmetic", "functional", "authenticity"]


class UVRSProjection(nn.Module):
    def __init__(self, config: UVRSProjectionConfig):
        super().__init__()
        self.config = config
        self.num_factors = config.num_factors

        self.visual_projection = self._build_projection_branch()
        self.textual_projection = self._build_projection_branch()
        self.numeric_projection = self._build_projection_branch()

        self.factor_probes = nn.ModuleList([
            nn.Linear(config.embedding_dim, 1) for _ in range(config.num_factors)
        ])

        self.factor_layer_norm = nn.LayerNorm(config.embedding_dim)

    def _build_projection_branch(self) -> nn.Module:
        """
        Build projection branch with GELU activation.

        Per the paper: z^(m) = LayerNorm(W_2 * GELU(W_1 * h + b_1) + b_2)
        """
        return nn.Sequential(
            nn.Linear(self.config.embedding_dim, self.config.mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.mlp_hidden_dim, self.config.embedding_dim),
            nn.LayerNorm(self.config.embedding_dim)
        )

    def project(
        self,
        features: torch.Tensor,
        modality: str
    ) -> torch.Tensor:
        if modality == "visual":
            projected = self.visual_projection(features)
        elif modality == "textual":
            projected = self.textual_projection(features)
        elif modality == "numeric":
            projected = self.numeric_projection(features)
        else:
            raise ValueError(f"Unknown modality: {modality}")

        return self.factor_layer_norm(projected)

    def compute_factor_scores(
        self,
        uvrs_embeddings: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        factor_scores = {}

        for factor_idx, probe in enumerate(self.factor_probes):
            scores = []
            for modality in ["visual", "textual", "numeric"]:
                if modality in uvrs_embeddings:
                    emb = uvrs_embeddings[modality]
                    score = probe(emb)
                    scores.append(score)

            if scores:
                factor_scores[self.config.factor_names[factor_idx]] = torch.stack(scores).mean(dim=0)

        return factor_scores

    def forward(
        self,
        visual_features: Optional[torch.Tensor] = None,
        textual_features: Optional[torch.Tensor] = None,
        numeric_features: Optional[torch.Tensor] = None
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        uvrs_embeddings = {}

        if visual_features is not None:
            uvrs_embeddings["visual"] = self.project(visual_features, "visual")

        if textual_features is not None:
            uvrs_embeddings["textual"] = self.project(textual_features, "textual")

        if numeric_features is not None:
            uvrs_embeddings["numeric"] = self.project(numeric_features, "numeric")

        factor_scores = self.compute_factor_scores(uvrs_embeddings)

        return uvrs_embeddings, factor_scores


def create_uvrs_projection(config: UVRSProjectionConfig = None) -> UVRSProjection:
    if config is None:
        config = UVRSProjectionConfig()
    return UVRSProjection(config)
