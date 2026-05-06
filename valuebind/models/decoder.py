"""
Hierarchical Decoder for ValueBind.

This module implements comprehensive hierarchical decoding with:
1. Factor score computation via interpretable probes
2. Component routing matrix for physical device components
3. Price regression head with uncertainty estimation
4. Grade classification head with confidence calibration
5. Attention-based factor decomposition
6. Multi-task learning with task-specific heads
7. Hierarchical reasoning mechanisms
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union, Any
import math


@dataclass
class DecoderConfig:
    num_components: int = 5
    component_names: List[str] = field(default_factory=lambda: ["screen", "battery", "body", "camera", "ports"])
    num_factors: int = 3
    factor_names: List[str] = field(default_factory=lambda: ["cosmetic", "functional", "authenticity"])
    use_hierarchical_routing: bool = True
    routing_sparsity: float = 0.3
    num_grades: int = 5
    use_attention_routing: bool = True
    use_uncertainty_estimation: bool = True
    use_factor_decomposition: bool = True
    use_hierarchical_reasoning: bool = True
    use_multi_scale_reasoning: bool = False
    use_residual_connection: bool = True
    use_task_specific_layers: bool = True
    attention_heads: int = 4
    use_grade_calibration: bool = True
    use_price_log_transform: bool = True


@dataclass
class ComponentConfig:
    name: str
    embedding_dim: int = 256
    prediction_type: str = "regression"
    weight: float = 1.0


class AttentionRouter(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_factors: int,
        num_heads: int = 4,
        temperature: float = 1.0
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_factors = num_factors
        self.num_heads = num_heads
        self.temperature = temperature

        self.query_projection = nn.Linear(embedding_dim, embedding_dim)
        self.key_projection = nn.Linear(embedding_dim, embedding_dim)
        self.value_projection = nn.Linear(embedding_dim, embedding_dim)

        self.factor_attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True
        )

        self.router_weights = nn.Parameter(torch.ones(num_factors, num_factors) / num_factors)

    def forward(
        self,
        embeddings: torch.Tensor,
        factor_indices: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = embeddings.size(0)

        q = self.query_projection(embeddings).unsqueeze(1)
        k = self.key_projection(embeddings).unsqueeze(1)
        v = self.value_projection(embeddings).unsqueeze(1)

        attended, attention_weights = self.factor_attention(q, k, v)

        router_probs = F.softmax(self.router_weights, dim=-1)

        if factor_indices is not None:
            factor_mask = F.one_hot(factor_indices, num_classes=self.num_factors).float()
            router_probs = router_probs * factor_mask.unsqueeze(-1)
            router_probs = router_probs / router_probs.sum(dim=-1, keepdim=True)

        routed_embeddings = torch.matmul(
            router_probs.unsqueeze(1),
            attended.expand(-1, self.num_factors, -1)
        ).squeeze(1)

        return routed_embeddings, attention_weights


class FactorDecomposition(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_factors: int,
        factor_names: List[str],
        use_orthogonal: bool = True
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_factors = num_factors
        self.factor_names = factor_names
        self.use_orthogonal = use_orthogonal

        self.factor_directions = nn.Parameter(torch.randn(num_factors, embedding_dim))
        nn.init.orthogonal_(self.factor_directions)

        self.factor_scales = nn.Parameter(torch.ones(num_factors))

        self.factor_biases = nn.Parameter(torch.zeros(num_factors))

        self.factor_interaction = nn.Bilinear(
            embedding_dim, embedding_dim, num_factors * num_factors
        )

    def compute_factor_scores(
        self,
        embeddings: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        normalized_directions = F.normalize(self.factor_directions, p=2, dim=-1)

        projections = torch.matmul(
            embeddings,
            normalized_directions.transpose(-2, -1)
        )

        scaled_projections = projections * self.factor_scales.unsqueeze(0) + self.factor_biases.unsqueeze(0)

        factor_scores = torch.sigmoid(scaled_projections)

        factor_dict = {}
        for i, name in enumerate(self.factor_names):
            factor_dict[name] = factor_scores[:, i]

        return factor_scores, factor_dict

    def compute_factor_interactions(
        self,
        embeddings: torch.Tensor
    ) -> torch.Tensor:
        batch_size = embeddings.size(0)

        embeddings_expanded_i = embeddings.unsqueeze(1).expand(-1, self.num_factors, -1)
        embeddings_expanded_j = embeddings.unsqueeze(2).expand(-1, self.num_factors, -1)

        interaction_logits = self.factor_interaction(
            embeddings_expanded_i.reshape(-1, self.embedding_dim),
            embeddings_expanded_j.reshape(-1, self.embedding_dim)
        )

        interaction_matrix = interaction_logits.reshape(batch_size, self.num_factors, self.num_factors)

        return interaction_matrix

    def forward(
        self,
        embeddings: torch.Tensor
    ) -> Dict[str, Union[torch.Tensor, Dict]]:
        factor_scores, factor_dict = self.compute_factor_scores(embeddings)

        interactions = self.compute_factor_interactions(embeddings)

        return {
            "factor_scores": factor_scores,
            "factor_dict": factor_dict,
            "interactions": interactions,
            "factor_directions": F.normalize(self.factor_directions, p=2, dim=-1)
        }


class ComponentGradePredictor(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        component_config: ComponentConfig
    ):
        super().__init__()
        self.component_config = component_config

        self.grade_predictor = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embedding_dim // 2, embedding_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embedding_dim // 4, 1)
        )

        self.condition_predictor = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embedding_dim // 2, 3)
        )

    def forward(
        self,
        embeddings: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        grade_score = self.grade_predictor(embeddings).squeeze(-1)
        grade_prob = torch.sigmoid(grade_score)

        condition_logits = self.condition_predictor(embeddings)
        condition_prob = F.softmax(condition_logits, dim=-1)

        return {
            "grade_score": grade_score,
            "grade_prob": grade_prob,
            "condition_logits": condition_logits,
            "condition_prob": condition_prob
        }


class HierarchicalReasoningBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads

        self.self_attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim * 4, embedding_dim),
            nn.Dropout(dropout)
        )

        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.norm3 = nn.LayerNorm(embedding_dim)

        self.gate = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.Sigmoid()
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        context: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        residual = embeddings

        attended, _ = self.self_attention(embeddings, embeddings, embeddings)
        embeddings = self.norm1(residual + attended)

        if context is not None:
            residual = embeddings
            cross_attended, _ = self.cross_attention(embeddings, context, context)
            embeddings = self.norm2(residual + cross_attended)

        residual = embeddings
        fed_forward = self.feed_forward(embeddings)

        gate_values = self.gate(torch.cat([residual, fed_forward], dim=-1))
        embeddings = residual + gate_values * fed_forward

        embeddings = self.norm3(embeddings)

        return embeddings


class PriceHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        use_log_transform: bool = True,
        use_uncertainty: bool = True
    ):
        super().__init__()
        self.use_log_transform = use_log_transform
        self.use_uncertainty = use_uncertainty

        self.price_regressor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1)
        )

        if use_uncertainty:
            self.uncertainty_estimator = nn.Sequential(
                nn.Linear(input_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim // 2, 1),
                nn.Softplus()
            )

        self.price_normalizer = nn.Parameter(torch.tensor(100.0))

    def forward(
        self,
        embeddings: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        price_logit = self.price_regressor(embeddings).squeeze(-1)

        if self.use_log_transform:
            price = torch.exp(price_logit) * self.price_normalizer
        else:
            price = price_logit * self.price_normalizer

        output = {"price": price}

        if self.use_uncertainty:
            uncertainty = self.uncertainty_estimator(embeddings).squeeze(-1)
            output["uncertainty"] = uncertainty

        return output


class GradeHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_grades: int = 5,
        hidden_dim: int = 256,
        use_calibration: bool = True
    ):
        super().__init__()
        self.num_grades = num_grades
        self.use_calibration = use_calibration

        self.grade_classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, num_grades)
        )

        if use_calibration:
            self.temperature = nn.Parameter(torch.ones(1))

            self.calibration_bias = nn.Parameter(torch.zeros(num_grades))

    def forward(
        self,
        embeddings: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        logits = self.grade_classifier(embeddings)

        if self.use_calibration:
            scaled_logits = (logits + self.calibration_bias) / self.temperature
        else:
            scaled_logits = logits

        grade_probs = F.softmax(scaled_logits, dim=-1)
        predicted_grades = torch.argmax(grade_probs, dim=-1)

        return {
            "logits": logits,
            "grade_probs": grade_probs,
            "predicted_grades": predicted_grades
        }


class HierarchicalDecoder(nn.Module):
    def __init__(
        self,
        config: Optional[DecoderConfig] = None,
        embedding_dim: int = 256,
        num_factors: int = 3
    ):
        super().__init__()

        if config is None:
            config = DecoderConfig()

        self.config = config
        self.num_factors = num_factors
        self.embedding_dim = embedding_dim

        self.factor_names = config.factor_names

        self.factor_probes = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embedding_dim, embedding_dim // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(embedding_dim // 2, 1)
            )
            for _ in range(num_factors)
        ])

        if config.use_attention_routing:
            self.attention_router = AttentionRouter(
                embedding_dim=embedding_dim,
                num_factors=num_factors,
                num_heads=config.attention_heads
            )
        else:
            self.attention_router = None

        if config.use_factor_decomposition:
            self.factor_decomposition = FactorDecomposition(
                embedding_dim=embedding_dim,
                num_factors=num_factors,
                factor_names=config.factor_names
            )
        else:
            self.factor_decomposition = None

        self.component_configs = nn.ModuleList([
            ComponentConfig(name=name)
            for name in config.component_names
        ])

        self.component_predictors = nn.ModuleDict({
            config.name: ComponentGradePredictor(embedding_dim, config)
            for config in self.component_configs
        })

        if config.use_hierarchical_routing:
            self.routing_matrix = self._build_sparse_routing_matrix(
                num_factors, config.num_components, config.routing_sparsity
            )
        else:
            self.routing_matrix = torch.ones(num_factors, config.num_components) / config.num_components

        if config.use_hierarchical_reasoning:
            self.reasoning_blocks = nn.ModuleList([
                HierarchicalReasoningBlock(
                    embedding_dim=embedding_dim,
                    num_heads=config.attention_heads
                )
                for _ in range(2)
            ])
        else:
            self.reasoning_blocks = None

        if config.use_multi_scale_reasoning:
            self.scale_pooling = nn.ModuleList([
                nn.AdaptiveAvgPool1d(scale) for scale in [1, 2, 4]
            ])

        combined_dim = embedding_dim + config.num_components + num_factors

        self.price_head = PriceHead(
            input_dim=combined_dim,
            hidden_dim=embedding_dim,
            use_log_transform=config.use_price_log_transform,
            use_uncertainty=config.use_uncertainty_estimation
        )

        self.grade_head = GradeHead(
            input_dim=combined_dim,
            num_grades=config.num_grades,
            hidden_dim=embedding_dim,
            use_calibration=config.use_grade_calibration
        )

        if config.use_residual_connection:
            self.residual_projection = nn.Linear(embedding_dim, combined_dim)

    def _build_sparse_routing_matrix(
        self,
        num_factors: int,
        num_components: int,
        sparsity: float
    ) -> torch.Tensor:
        routing = torch.zeros(num_factors, num_components)

        for i in range(num_factors):
            num_active = max(1, int(num_components * (1 - sparsity)))
            active_indices = torch.randperm(num_components)[:num_active]
            routing[i, active_indices] = 1.0 / num_active

        return routing

    def compute_factor_scores(
        self,
        fused_embedding: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute factor scores using linear probes.

        Per the paper: s_k = w_k^T * z_fuse + b_k for factor scoring.

        Args:
            fused_embedding: Fused UVRS embedding (B, D)

        Returns:
            Dictionary with factor_scores and factor_probs
        """
        factor_scores = {}
        factor_probs = {}

        for idx, probe in enumerate(self.factor_probes):
            score = probe(fused_embedding).squeeze(-1)
            prob = torch.sigmoid(score)
            factor_scores[self.factor_names[idx]] = score
            factor_probs[self.factor_names[idx]] = prob

        if self.factor_decomposition is not None:
            decomposition_result = self.factor_decomposition(fused_embedding)
            for name, prob in decomposition_result["factor_dict"].items():
                factor_probs[name] = prob
            return {
                "factor_scores": factor_scores,
                "factor_probs": factor_probs,
                "decomposition": decomposition_result
            }

        return {
            "factor_scores": factor_scores,
            "factor_probs": factor_probs
        }

    def compute_component_grades(
        self,
        fused_embedding: torch.Tensor
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        component_outputs = {}

        for component_name, predictor in self.component_predictors.items():
            component_outputs[component_name] = predictor(fused_embedding)

        return component_outputs

    def compute_hierarchical_reasoning(
        self,
        embeddings: torch.Tensor
    ) -> torch.Tensor:
        if self.reasoning_blocks is None:
            return embeddings

        reasoned = embeddings
        for block in self.reasoning_blocks:
            reasoned = block(reasoned)

        return reasoned

    def forward(
        self,
        fused_embedding: torch.Tensor,
        factor_indices: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        factor_result = self.compute_factor_scores(fused_embedding)
        factor_probs = factor_result["factor_probs"]

        component_grades = self.compute_component_grades(fused_embedding)

        routed_embedding = fused_embedding
        if self.attention_router is not None:
            routed_embedding, attention_weights = self.attention_router(
                fused_embedding, factor_indices
            )

        reasoned_embedding = self.compute_hierarchical_reasoning(routed_embedding)

        factor_tensor = torch.stack([
            factor_probs[name] for name in self.factor_names
        ], dim=-1)

        component_tensor = torch.stack([
            component_grades[name]["grade_prob"] for name in self.config.component_names
        ], dim=-1)

        combined_embedding = torch.cat([
            reasoned_embedding,
            factor_tensor,
            component_tensor
        ], dim=-1)

        if self.config.use_residual_connection:
            residual = self.residual_projection(fused_embedding)
            combined_embedding = combined_embedding + 0.1 * residual

        price_output = self.price_head(combined_embedding)
        grade_output = self.grade_head(combined_embedding)

        output = {
            "factor_scores": factor_result["factor_scores"],
            "factor_probs": factor_probs,
            "component_grades": component_grades,
            "price": price_output["price"],
            "grade_probs": grade_output["grade_probs"],
            "predicted_grade": grade_output["predicted_grades"]
        }

        if "uncertainty" in price_output:
            output["price_uncertainty"] = price_output["uncertainty"]

        if factor_result.get("decomposition") is not None:
            output["factor_interactions"] = factor_result["decomposition"]["interactions"]

        if self.attention_router is not None:
            output["routing_weights"] = attention_weights

        return output


class MultiTaskDecoder(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_tasks: int = 4,
        task_names: List[str] = None
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_tasks = num_tasks

        if task_names is None:
            task_names = ["price", "grade", "factors", "components"]

        self.task_names = task_names

        self.task_specific_projects = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(embedding_dim, embedding_dim // 2),
                nn.LayerNorm(embedding_dim // 2),
                nn.ReLU(),
                nn.Dropout(0.1)
            )
            for name in task_names
        })

        self.task_heads = nn.ModuleDict({
            "price": PriceHead(embedding_dim // 2, embedding_dim // 2),
            "grade": GradeHead(embedding_dim // 2, num_grades=5),
            "factors": nn.Linear(embedding_dim // 2, 3),
            "components": nn.Linear(embedding_dim // 2, 5)
        })

        self.task_importance = nn.Parameter(torch.ones(num_tasks))

    def forward(
        self,
        embeddings: torch.Tensor,
        task_mask: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        if task_mask is None:
            task_mask = self.task_names

        outputs = {}

        for task_name in task_mask:
            if task_name in self.task_specific_projects:
                projected = self.task_specific_projects[task_name](embeddings)

                if task_name in self.task_heads:
                    if task_name == "price":
                        outputs[task_name] = self.task_heads[task_name](projected)
                    elif task_name == "grade":
                        outputs[task_name] = self.task_heads[task_name](projected)
                    else:
                        outputs[task_name] = self.task_heads[task_name](projected)

        task_weights = F.softmax(self.task_importance, dim=0)
        outputs["task_weights"] = task_weights

        return outputs


def create_decoder(
    config: Optional[DecoderConfig] = None,
    embedding_dim: int = 256,
    num_factors: int = 3
) -> HierarchicalDecoder:
    if config is None:
        config = DecoderConfig()
    return HierarchicalDecoder(config, embedding_dim, num_factors)
