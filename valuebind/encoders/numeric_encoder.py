"""
Numeric Encoder Module for ValueBind.

This module implements comprehensive numeric feature encoding capabilities including:
- Multiple feature extraction architectures (MLP, ResNet-style, Transformer)
- Feature normalization and missing value handling
- Feature interaction modeling
- Attention-based feature weighting
- Cross-feature correlation learning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple, Union, Any
import math


DEVICE_NUMERIC_FEATURES = [
    "battery_health",
    "screen_size",
    "storage_capacity",
    "ram_size",
    "release_year",
    "days_since_release",
    "original_price",
    "current_price",
    "usage_hours",
    "charge_cycles",
    "max_brightness",
    "battery_capacity",
    "weight",
    "thickness",
    "cpu_cores",
    "gpu_cores",
    "camera_megapixels",
    "num_sim_slots",
    "has_nfc",
    "has_fingerprint",
    "water_resistance_rating",
    "screen_refresh_rate"
]


FEATURE_CATEGORIES = {
    "battery": ["battery_health", "charge_cycles", "battery_capacity", "max_brightness"],
    "display": ["screen_size", "max_brightness", "screen_refresh_rate"],
    "performance": ["cpu_cores", "gpu_cores", "ram_size", "usage_hours"],
    "storage": ["storage_capacity"],
    "physical": ["weight", "thickness", "water_resistance_rating"],
    "camera": ["camera_megapixels"],
    "connectivity": ["has_nfc", "has_fingerprint", "num_sim_slots"],
    "market": ["release_year", "days_since_release", "original_price", "current_price"]
}


@dataclass
class NumericEncoderConfig:
    input_dim: int = 22
    hidden_dims: List[int] = field(default_factory=lambda: [256, 512, 256])
    embedding_dim: int = 256
    use_batch_norm: bool = True
    use_layer_norm: bool = False
    use_instance_norm: bool = False
    dropout: float = 0.1
    dropout_type: str = "standard"
    activation: str = "relu"
    use_residual: bool = True
    use_skip_connections: bool = True
    attention_mechanism: str = "none"
    attention_heads: int = 4
    attention_dropout: float = 0.1
    use_feature_interaction: bool = True
    interaction_type: str = "cross"
    use_feature_attention: bool = True
    feature_attention_dim: int = 64
    use_value_encoding: bool = True
    value_encoding_dim: int = 32
    normalization_type: str = "standard"
    use_robust_norm: bool = False
    use_quantile_transform: bool = False
    use_log_transform: bool = True
    use_polynomial_features: bool = False
    polynomial_degree: int = 2
    use_quantization: bool = False
    num_quantiles: int = 100
    missing_value_strategy: str = "mean"
    missing_value_indicator: bool = True
    gradient_checkpointing: bool = False


@dataclass
class FeatureConfig:
    feature_names: List[str] = field(default_factory=lambda: DEVICE_NUMERIC_FEATURES)
    feature_categories: Dict[str, List[str]] = field(default_factory=lambda: FEATURE_CATEGORIES)
    feature_bounds: Optional[Dict[str, Tuple[float, float]]] = None
    feature_transforms: Optional[Dict[str, str]] = None
    importance_weights: Optional[Dict[str, float]] = None


class FeatureBounds:
    def __init__(self, bounds: Optional[Dict[str, Tuple[float, float]]] = None):
        self.bounds = bounds or self._get_default_bounds()
        self.feature_min = {}
        self.feature_max = {}
        for name, (min_val, max_val) in self.bounds.items():
            self.feature_min[name] = min_val
            self.feature_max[name] = max_val

    def _get_default_bounds(self) -> Dict[str, Tuple[float, float]]:
        return {
            "battery_health": (0.0, 100.0),
            "screen_size": (3.0, 10.0),
            "storage_capacity": (1, 1024),
            "ram_size": (1, 32),
            "release_year": (2010, 2026),
            "days_since_release": (0, 5000),
            "original_price": (50, 2000),
            "current_price": (10, 1500),
            "usage_hours": (0, 50000),
            "charge_cycles": (0, 2000),
            "max_brightness": (200, 2000),
            "battery_capacity": (1500, 6000),
            "weight": (100, 300),
            "thickness": (5, 15),
            "cpu_cores": (2, 16),
            "gpu_cores": (2, 64),
            "camera_megapixels": (5, 200),
            "num_sim_slots": (1, 3),
            "has_nfc": (0, 1),
            "has_fingerprint": (0, 1),
            "water_resistance_rating": (0, 9),
            "screen_refresh_rate": (30, 240)
        }

    def normalize(self, features: torch.Tensor, feature_names: List[str]) -> torch.Tensor:
        normalized = features.clone()
        for i, name in enumerate(feature_names):
            if name in self.feature_min and name in self.feature_max:
                min_val = self.feature_min[name]
                max_val = self.feature_max[name]
                if max_val > min_val:
                    normalized[:, i] = (features[:, i] - min_val) / (max_val - min_val)
        return normalized

    def denormalize(self, normalized: torch.Tensor, feature_names: List[str]) -> torch.Tensor:
        denormalized = normalized.clone()
        for i, name in enumerate(feature_names):
            if name in self.feature_min and name in self.feature_max:
                min_val = self.feature_min[name]
                max_val = self.feature_max[name]
                denormalized[:, i] = normalized[:, i] * (max_val - min_val) + min_val
        return denormalized


class QuantileTransformer:
    def __init__(self, num_quantiles: int = 100):
        self.num_quantiles = num_quantiles
        self.quantile_boundaries = {}
        self.fitted = False

    def fit(self, features: torch.Tensor):
        self.fitted = True

    def transform(self, features: torch.Tensor) -> torch.Tensor:
        if not self.fitted:
            return features
        return features

    def inverse_transform(self, transformed: torch.Tensor) -> torch.Tensor:
        if not self.fitted:
            return transformed
        return transformed


class MissingValueHandler(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        strategy: str = "mean",
        use_indicator: bool = True
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.strategy = strategy
        self.use_indicator = use_indicator

        self.missing_indicator = nn.Linear(input_dim, input_dim)

        if strategy == "neural":
            self.imputation_net = nn.Sequential(
                nn.Linear(input_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, input_dim)
            )
        elif strategy == "learned":
            self.feature_means = nn.Parameter(torch.zeros(input_dim))
            self.feature_stds = nn.Parameter(torch.ones(input_dim))

    def forward(
        self,
        features: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if mask is None:
            return features, torch.ones_like(features[:, 0], dtype=torch.bool)

        missing_indicator = mask.bool()

        if self.strategy == "zero":
            imputed = features.masked_fill(missing_indicator, 0.0)

        elif self.strategy == "mean":
            means = features.masked_fill(mask.bool(), float('nan')).nanmean(dim=0)
            means = means.nan_to_num(0.0)
            imputed = features.clone()
            imputed = imputed.masked_fill(mask.bool(), 0.0)
            for i in range(self.input_dim):
                imputed[:, i] = imputed[:, i] + means[i] * mask[:, i].float()

        elif self.strategy == "median":
            medians = features.masked_fill(mask.bool(), float('nan')).nanmedian(dim=0)[0]
            medians = medians.nan_to_num(0.0)
            imputed = features.clone()
            imputed = imputed.masked_fill(mask.bool(), 0.0)
            for i in range(self.input_dim):
                imputed[:, i] = imputed[:, i] + medians[i] * mask[:, i].float()

        elif self.strategy == "neural":
            missing_features = features.masked_fill(mask.bool(), 0.0)
            mask_expanded = mask.float().unsqueeze(-1).expand_as(features)
            missing_indicator_feat = missing_features * mask_expanded
            combined = torch.cat([missing_indicator_feat, mask_expanded], dim=-1)
            imputed = self.imputation_net(combined)
            imputed = features + imputed * mask.float().unsqueeze(-1)

        elif self.strategy == "learned":
            imputed = features.clone()
            mean_values = self.feature_means.unsqueeze(0).expand(features.size(0), -1)
            imputed = imputed + mean_values * mask.float()

        else:
            imputed = features

        if self.use_indicator:
            indicator_weights = torch.sigmoid(self.missing_indicator(mask.float()))
            imputed = imputed * (1 - indicator_weights) + features * indicator_weights

        return imputed, missing_indicator


class FeatureAttention(nn.Module):
    def __init__(
        self,
        input_dim: int,
        attention_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.input_dim = input_dim
        self.attention_dim = attention_dim
        self.num_heads = num_heads

        self.query = nn.Linear(input_dim, attention_dim * num_heads)
        self.key = nn.Linear(input_dim, attention_dim * num_heads)
        self.value = nn.Linear(input_dim, attention_dim * num_heads)

        self.out_proj = nn.Linear(attention_dim * num_heads, input_dim)

        self.dropout = nn.Dropout(dropout)
        self.scale = (attention_dim * num_heads) ** -0.5

        self.attention_weights = None

    def forward(
        self,
        features: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_features, _ = features.shape

        q = self.query(features)
        k = self.key(features)
        v = self.value(features)

        q = q.view(batch_size, num_features, self.num_heads, self.attention_dim).transpose(1, 2)
        k = k.view(batch_size, num_features, self.num_heads, self.attention_dim).transpose(1, 2)
        v = v.view(batch_size, num_features, self.num_heads, self.attention_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if mask is not None:
            mask_expanded = mask.unsqueeze(1).unsqueeze(2).expand(batch_size, self.num_heads, num_features, num_features)
            scores = scores.masked_fill(mask_expanded == 0, float('-inf'))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        self.attention_weights = attn_weights

        context = torch.matmul(attn_weights, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, num_features, -1)
        output = self.out_proj(context)

        return output, attn_weights


class FeatureInteractionModule(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        interaction_type: str = "cross"
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.interaction_type = interaction_type

        if interaction_type == "cross":
            self.cross_net = CrossNetwork(input_dim, hidden_dim)
        elif interaction_type == "product":
            self.product_net = nn.Sequential(
                nn.Linear(input_dim * input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, input_dim)
            )
        elif interaction_type == "dot":
            self.dot_proj = nn.Linear(input_dim, hidden_dim)

        self.gate = nn.Sequential(
            nn.Linear(input_dim * 2, input_dim),
            nn.Sigmoid()
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if self.interaction_type == "cross":
            interacted = self.cross_net(features)

        elif self.interaction_type == "product":
            batch_size, num_features, feature_dim = features.shape
            outer_product = torch.matmul(features, features.transpose(1, 2))
            outer_product = outer_product.view(batch_size, -1)
            interacted = self.product_net(outer_product)
            interacted = interacted.unsqueeze(1).expand(-1, num_features, -1)

        elif self.interaction_type == "dot":
            features_flat = features.view(features.size(0), -1)
            interacted = self.dot_proj(features_flat)
            interacted = interacted.unsqueeze(1).expand(-1, features.size(1), -1)

        else:
            interacted = features

        gate_values = self.gate(torch.cat([features, interacted], dim=-1))
        output = features * gate_values + interacted * (1 - gate_values)

        return output


class CrossNetwork(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int = 3):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList([
            nn.Linear(input_dim, hidden_dim) for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_features, feature_dim = x.shape
        x_flat = x.view(batch_size, -1)

        for layer in self.layers:
            x_interact = layer(x_flat)
            x_interact = F.relu(x_interact)
            x_flat = x_flat + x_interact

        output = self.output_proj(x_flat)
        output = output.view(batch_size, num_features, -1)

        return output


class MLPBlock(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        dropout: float = 0.1,
        activation: str = "relu",
        use_batch_norm: bool = True,
        use_residual: bool = False
    ):
        super().__init__()

        self.fc = nn.Linear(input_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim) if use_batch_norm else nn.Identity()
        self.activation = self._get_activation(activation)
        self.dropout = nn.Dropout(dropout)
        self.output_fc = nn.Linear(hidden_dim, output_dim)

        self.use_residual = use_residual and input_dim == output_dim
        if use_residual and input_dim != output_dim:
            self.residual_proj = nn.Linear(input_dim, output_dim)
        else:
            self.residual_proj = None

    def _get_activation(self, activation: str) -> nn.Module:
        activations = {
            "relu": nn.ReLU(inplace=True),
            "leaky_relu": nn.LeakyReLU(0.2, inplace=True),
            "prelu": nn.PReLU(),
            "gelu": nn.GELU(),
            "elu": nn.ELU(inplace=True),
            "selu": nn.SELU(inplace=True),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
            "swish": nn.SiLU(inplace=True)
        }
        return activations.get(activation, nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.fc(x)
        if out.dim() == 3:
            out = out.transpose(1, 2)
            out = self.bn(out)
            out = out.transpose(1, 2)
        else:
            out = self.bn(out)

        out = self.activation(out)
        out = self.dropout(out)
        out = self.output_fc(out)

        if self.use_residual:
            if self.residual_proj is not None:
                identity = self.residual_proj(identity)
            out = out + identity

        return out


class ResidualBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
        expansion_factor: float = 4.0
    ):
        super().__init__()

        hidden_dim = hidden_dim or int(dim * expansion_factor)

        self.fc1 = nn.Linear(dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)

        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

        if dim != hidden_dim:
            self.residual_proj = nn.Linear(dim, hidden_dim)
        else:
            self.residual_proj = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.fc1(x)
        out = out.transpose(1, 2) if out.dim() == 3 else out
        out = self.bn1(out)
        out = out.transpose(1, 2) if out.dim() == 2 else out
        out = self.activation(out)
        out = self.dropout(out)

        out = self.fc2(out)
        out = out.transpose(1, 2) if out.dim() == 3 else out
        out = self.bn2(out)
        out = out.transpose(1, 2) if out.dim() == 2 else out
        out = self.dropout(out)

        if self.residual_proj is not None:
            if identity.dim() == 3:
                identity = identity.transpose(1, 2)
                identity = self.residual_proj(identity)
                identity = identity.transpose(1, 2)
            else:
                identity = self.residual_proj(identity)

        out = out + identity
        out = self.activation(out)

        return out


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        embedding_dim: int,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, embedding_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_proj = nn.Linear(embedding_dim, embedding_dim)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.transformer(x, src_key_padding_mask=mask)
        x = self.output_proj(x)
        return x


class NumericEncoder(nn.Module):
    def __init__(self, config: Optional[NumericEncoderConfig] = None):
        super().__init__()

        if config is None:
            config = NumericEncoderConfig()

        self.config = config
        self.input_dim = config.input_dim
        self.embedding_dim = config.embedding_dim

        self.feature_config = FeatureConfig()
        self.feature_bounds = FeatureBounds(self.feature_config.feature_bounds)

        self.missing_value_handler = MissingValueHandler(
            input_dim=config.input_dim,
            hidden_dim=config.feature_attention_dim,
            strategy=config.missing_value_strategy,
            use_indicator=config.missing_value_indicator
        )

        if config.use_quantile_transform:
            self.quantile_transformer = QuantileTransformer(num_quantiles=config.num_quantiles)

        if config.use_log_transform:
            self.log_transform_indices = self._identify_log_transform_features()

        self.input_normalization = self._build_normalization_layers()

        if config.attention_mechanism != "none":
            self.feature_attention = FeatureAttention(
                input_dim=config.hidden_dims[0] if config.hidden_dims else config.input_dim,
                attention_dim=config.feature_attention_dim,
                num_heads=config.attention_heads,
                dropout=config.attention_dropout
            )

        self.feature_extractor = self._build_feature_extractor()

        if config.use_feature_interaction:
            self.interaction_module = FeatureInteractionModule(
                input_dim=config.hidden_dims[-1] if config.hidden_dims else config.embedding_dim,
                hidden_dim=config.feature_attention_dim,
                interaction_type=config.interaction_type
            )

        self.embedding_projection = self._build_embedding_projection()

        if config.use_feature_attention:
            self.category_attention = self._build_category_attention()

        self.output_normalization = nn.LayerNorm(config.embedding_dim)

        self.dropout = nn.Dropout(config.dropout)

    def _identify_log_transform_features(self) -> List[int]:
        log_transform_candidates = [
            "usage_hours",
            "charge_cycles",
            "days_since_release",
            "storage_capacity",
            "original_price",
            "current_price"
        ]

        indices = []
        for i, name in enumerate(self.feature_config.feature_names):
            if name in log_transform_candidates:
                indices.append(i)
        return indices

    def _build_normalization_layers(self) -> nn.ModuleDict:
        norm_layers = nn.ModuleDict()

        if self.config.use_batch_norm:
            norm_layers["batch_norm"] = nn.ModuleList([
                nn.BatchNorm1d(dim) for dim in [self.input_dim] + self.config.hidden_dims
            ])

        if self.config.use_layer_norm:
            norm_layers["layer_norm"] = nn.ModuleList([
                nn.LayerNorm(dim) for dim in [self.input_dim] + self.config.hidden_dims
            ])

        if self.config.use_instance_norm:
            norm_layers["instance_norm"] = nn.ModuleList([
                nn.InstanceNorm1d(dim) for dim in [self.input_dim] + self.config.hidden_dims
            ])

        return norm_layers

    def _build_feature_extractor(self) -> nn.Module:
        layers = []

        in_dim = self.input_dim
        for i, hidden_dim in enumerate(self.config.hidden_dims):
            use_residual = self.config.use_residual and i > 0

            block = ResidualBlock(
                dim=in_dim if i == 0 else self.config.hidden_dims[i-1],
                hidden_dim=hidden_dim,
                dropout=self.config.dropout,
                expansion_factor=2.0
            )
            layers.append(block)

            in_dim = hidden_dim

        return nn.ModuleList(layers)

    def _build_embedding_projection(self) -> nn.Module:
        return nn.Sequential(
            nn.Linear(self.config.hidden_dims[-1], self.embedding_dim * 2),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.embedding_dim * 2, self.embedding_dim),
            nn.LayerNorm(self.embedding_dim)
        )

    def _build_category_attention(self) -> nn.Module:
        return nn.ModuleDict({
            category: nn.Sequential(
                nn.Linear(self.embedding_dim, self.config.feature_attention_dim),
                nn.Tanh(),
                nn.Linear(self.config.feature_attention_dim, 1)
            )
            for category in self.feature_config.feature_categories.keys()
        })

    def _apply_input_transforms(
        self,
        features: torch.Tensor
    ) -> torch.Tensor:
        if self.config.use_log_transform and self.log_transform_indices:
            for idx in self.log_transform_indices:
                if idx < features.size(-1):
                    features[:, idx] = torch.log1p(features[:, idx].clamp(min=0))

        if self.config.use_polynomial_features:
            pass

        return features

    def _normalize_features(
        self,
        features: torch.Tensor,
        layer: nn.Module,
        layer_idx: int
    ) -> torch.Tensor:
        if isinstance(layer, nn.BatchNorm1d):
            if features.dim() == 3:
                features = features.transpose(1, 2)
                features = layer(features)
                features = features.transpose(1, 2)
            else:
                features = layer(features)
        elif isinstance(layer, nn.LayerNorm):
            features = layer(features)
        elif isinstance(layer, nn.InstanceNorm1d):
            if features.dim() == 3:
                features = features.transpose(1, 2)
                features = layer(features)
                features = features.transpose(1, 2)
            else:
                features = layer(features)
        return features

    def _pool_features(
        self,
        features: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).float()
            features = features * mask_expanded
            count = mask_expanded.sum(dim=1).clamp(min=1)
            pooled = features.sum(dim=1) / count

            missing_mask = (mask.sum(dim=1) == 0).float()
            pooled = pooled * (1 - missing_mask.unsqueeze(-1))
        else:
            pooled = features.mean(dim=1)

        return pooled

    def forward(
        self,
        numeric_features: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_category_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        if numeric_features.size(-1) != self.input_dim:
            raise ValueError(
                f"Expected input dimension {self.input_dim}, "
                f"got {numeric_features.size(-1)}"
            )

        batch_size = numeric_features.size(0)

        transformed = self._apply_input_transforms(numeric_features)

        imputed, missing_indicator = self.missing_value_handler(transformed, mask)

        if "batch_norm" in self.input_normalization and self.config.use_batch_norm:
            imputed = self._normalize_features(imputed, self.input_normalization["batch_norm"][0], 0)

        x = imputed

        for i, block in enumerate(self.feature_extractor):
            x = block(x)

            if "batch_norm" in self.input_normalization and self.config.use_batch_norm and i < len(self.config.hidden_dims):
                x = self._normalize_features(x, self.input_normalization["batch_norm"][i+1], i+1)

        if self.config.use_feature_interaction:
            if x.dim() == 2:
                x = x.unsqueeze(1)
            x = self.interaction_module(x)

        if self.config.attention_mechanism != "none":
            if x.dim() == 2:
                x = x.unsqueeze(1)
            attended, attn_weights = self.feature_attention(x, mask)
            x = x + attended

        pooled = self._pool_features(x, mask)

        embedded = self.embedding_projection(pooled)

        embedded = self.output_normalization(embedded)
        embedded = self.dropout(embedded)

        output = {
            "features": embedded,
            "pooled_features": pooled,
            "raw_features": x.squeeze(1) if x.dim() == 3 and x.size(1) == 1 else x,
            "missing_indicator": missing_indicator
        }

        if self.config.attention_mechanism != "none":
            output["attention_weights"] = attn_weights

        if return_category_features:
            category_features = self._extract_category_features(embedded)
            output["category_features"] = category_features

        return output

    def _extract_category_features(
        self,
        features: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        category_features = {}

        for category, attention_layer in self.category_attention.items():
            attn_scores = attention_layer(features)
            category_features[category] = {
                "score": attn_scores,
                "weighted": features * attn_scores
            }

        return category_features


class DeepNumericEncoder(NumericEncoder):
    def __init__(self, config: Optional[NumericEncoderConfig] = None):
        if config is not None:
            config.attention_mechanism = "multi_head"
            config.use_feature_interaction = True
            config.interaction_type = "cross"
        super().__init__(config)

        self.transformer_encoder = TransformerEncoder(
            input_dim=self.config.hidden_dims[-1],
            embedding_dim=self.embedding_dim,
            num_heads=self.config.attention_heads,
            num_layers=2,
            dropout=self.config.dropout
        )

    def forward(
        self,
        numeric_features: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_category_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        base_output = super().forward(numeric_features, mask, return_category_features)

        if base_output["raw_features"].dim() == 2:
            raw_features = base_output["raw_features"].unsqueeze(1)
        else:
            raw_features = base_output["raw_features"]

        transformed = self.transformer_encoder(raw_features, mask)

        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).float()
            transformed = transformed * mask_expanded
            count = mask_expanded.sum(dim=1).clamp(min=1)
            pooled = transformed.sum(dim=1) / count
        else:
            pooled = transformed.mean(dim=1)

        embedded = self.embedding_projection(pooled)
        embedded = self.output_normalization(embedded)

        base_output["features"] = embedded
        base_output["transformer_features"] = pooled
        base_output["raw_features"] = transformed.squeeze(1) if transformed.size(1) == 1 else transformed

        return base_output


class CategoricalNumericEncoder(NumericEncoder):
    def __init__(self, config: Optional[NumericEncoderConfig] = None):
        super().__init__(config)

        self.category_extractors = nn.ModuleDict()
        for category, feature_names in self.feature_config.feature_categories.items():
            category_dim = len(feature_names)
            self.category_extractors[category] = nn.Sequential(
                nn.Linear(category_dim, category_dim * 2),
                nn.ReLU(),
                nn.Dropout(self.config.dropout),
                nn.Linear(category_dim * 2, self.config.hidden_dims[0] if self.config.hidden_dims else self.embedding_dim)
            )

        self.category_fusion = nn.Sequential(
            nn.Linear(len(self.feature_config.feature_categories) * (self.config.hidden_dims[0] if self.config.hidden_dims else self.embedding_dim), self.embedding_dim),
            nn.LayerNorm(self.embedding_dim),
            nn.ReLU(),
            nn.Dropout(self.config.dropout)
        )

    def _extract_by_category(
        self,
        features: torch.Tensor,
        feature_names: List[str]
    ) -> Dict[str, torch.Tensor]:
        category_tensors = {}

        for category, cat_features in self.feature_config.feature_categories.items():
            indices = [feature_names.index(f) for f in cat_features if f in feature_names]
            if indices:
                category_tensors[category] = features[:, indices]

        return category_tensors

    def forward(
        self,
        numeric_features: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_category_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        if numeric_features.size(-1) != self.input_dim:
            raise ValueError(
                f"Expected input dimension {self.input_dim}, "
                f"got {numeric_features.size(-1)}"
            )

        category_tensors = self._extract_by_category(numeric_features, self.feature_config.feature_names)

        category_encoded = {}
        for category, tensor in category_tensors.items():
            if tensor.size(-1) > 0:
                category_encoded[category] = self.category_extractors[category](tensor)

        if mask is not None:
            category_masks = {}
            for category, cat_features in self.feature_config.feature_categories.items():
                indices = [self.feature_config.feature_names.index(f) for f in cat_features if f in self.feature_config.feature_names]
                if indices:
                    category_masks[category] = mask[:, indices]

        all_category_features = torch.stack(list(category_encoded.values()), dim=1)
        fused = all_category_features.view(all_category_features.size(0), -1)
        fused = self.category_fusion(fused)

        output = {
            "features": fused,
            "category_encoded": category_encoded,
            "raw_features": numeric_features
        }

        return output


class ContrastiveNumericEncoder(NumericEncoder):
    def __init__(self, config: Optional[NumericEncoderConfig] = None):
        super().__init__(config)

        self.contrastive_temperature = 0.1
        self.contrastive_proj = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.ReLU(),
            nn.Linear(self.embedding_dim, self.embedding_dim)
        )

    def forward_contrastive(
        self,
        numeric_features: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        base_output = self.forward(numeric_features, mask)

        proj_features = self.contrastive_proj(base_output["features"])
        proj_features = F.normalize(proj_features, p=2, dim=-1)

        base_output["contrastive_features"] = proj_features

        if labels is not None:
            loss = self._contrastive_loss(proj_features, labels)
            base_output["contrastive_loss"] = loss

        return base_output

    def _contrastive_loss(
        self,
        features: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        batch_size = features.size(0)

        features = F.normalize(features, p=2, dim=-1)
        similarity_matrix = torch.matmul(features, features.T) / self.contrastive_temperature

        mask = torch.eq(labels.unsqueeze(1), labels.unsqueeze(0)).float()
        mask = mask.fill_diagonal_(0)

        pos_mask = mask
        neg_mask = 1 - mask

        pos_loss = (similarity_matrix * pos_mask).sum(dim=1) / pos_mask.sum(dim=1).clamp(min=1)
        neg_loss = (similarity_matrix * neg_mask).sum(dim=1) / neg_mask.sum(dim=1).clamp(min=1)

        loss = -(pos_loss - neg_loss).mean()

        return loss


def create_numeric_encoder(
    config: Optional[NumericEncoderConfig] = None,
    encoder_type: str = "standard"
) -> NumericEncoder:
    if config is None:
        config = NumericEncoderConfig()

    if encoder_type == "standard":
        return NumericEncoder(config)
    elif encoder_type == "deep":
        return DeepNumericEncoder(config)
    elif encoder_type == "categorical":
        return CategoricalNumericEncoder(config)
    elif encoder_type == "contrastive":
        return ContrastiveNumericEncoder(config)
    else:
        return NumericEncoder(config)


def get_default_numeric_encoder() -> NumericEncoder:
    config = NumericEncoderConfig(
        input_dim=22,
        hidden_dims=[256, 512, 256],
        embedding_dim=256,
        use_batch_norm=True,
        dropout=0.1,
        attention_mechanism="multi_head",
        use_feature_interaction=True
    )
    return NumericEncoder(config)
