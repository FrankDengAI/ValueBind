"""
Additional Model Architectures and Variants for ValueBind.

This module implements:
1. Lightweight models for mobile deployment
2. Heavy models for maximum accuracy
3. Ensemble models combining multiple architectures
4. Attention mechanisms and variants
5. Graph-based models for modality interaction
6. Residual connections and skip connections
7. Feature pyramid networks
8. Multi-scale processing blocks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import math


class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        use_batch_norm: bool = True,
        dropout: float = 0.0
    ):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=not use_batch_norm)
        self.bn1 = nn.BatchNorm2d(out_channels) if use_batch_norm else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=not use_batch_norm)
        self.bn2 = nn.BatchNorm2d(out_channels) if use_batch_norm else nn.Identity()

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=not use_batch_norm),
                nn.BatchNorm2d(out_channels) if use_batch_norm else nn.Identity()
            )

        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += self.shortcut(residual)
        out = F.relu(out)

        return out


class BottleBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        bottleneck_channels: int,
        out_channels: int,
        num_layers: int = 3,
        stride: int = 1,
        use_batch_norm: bool = True
    ):
        super().__init__()

        self.layers = nn.ModuleList()

        self.layers.append(self._make_layer(
            in_channels, bottleneck_channels, 1, stride, use_batch_norm
        ))

        for _ in range(num_layers - 2):
            self.layers.append(self._make_layer(
                bottleneck_channels, bottleneck_channels, 1, 1, use_batch_norm
            ))

        self.layers.append(self._make_layer(
            bottleneck_channels, out_channels, 1, 1, use_batch_norm
        ))

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=not use_batch_norm),
                nn.BatchNorm2d(out_channels) if use_batch_norm else nn.Identity()
            )

    def _make_layer(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        use_batch_norm: bool
    ) -> nn.Module:
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, bias=not use_batch_norm),
            nn.BatchNorm2d(out_channels) if use_batch_norm else nn.Identity(),
            nn.ReLU(inplace=True)
        ]
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)

        for layer in self.layers:
            x = layer(x)

        return x + residual


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()

        self.squeeze = nn.AdaptiveAvgPool2d(1)

        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, _, _ = x.size()

        y = self.squeeze(x).view(batch, channels)
        y = self.excitation(y).view(batch, channels, 1, 1)

        return x * y.expand_as(x)


class MultiScaleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, scales: List[int] = None):
        super().__init__()

        if scales is None:
            scales = [1, 2, 3, 6]

        self.scale_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels // len(scales), 1),
                nn.BatchNorm2d(out_channels // len(scales)),
                nn.ReLU(inplace=True)
            )
            for _ in scales
        ])

        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale_outputs = []

        for scale_conv in self.scale_convs:
            scale_outputs.append(scale_conv(x))

        out = torch.cat(scale_outputs, dim=1)
        out = self.fusion(out)

        return out


class FeaturePyramidNetwork(nn.Module):
    def __init__(
        self,
        in_channels_list: List[int],
        out_channels: int,
        num_levels: int = 4
    ):
        super().__init__()

        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, 1)
            for in_channels in in_channels_list
        ])

        self.output_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
            for _ in range(num_levels)
        ])

        self.num_levels = num_levels

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        laterals = [lateral_conv(feat) for lateral_conv, feat in zip(self.lateral_convs, features)]

        outputs = [laterals[-1]]

        for i in range(len(laterals) - 2, -1, -1):
            upsampled = F.interpolate(outputs[0], size=laterals[i].shape[-2:], mode='nearest')
            lateral = laterals[i]

            if upsampled.shape[-2:] != lateral.shape[-2:]:
                upsampled = F.interpolate(upsampled, size=lateral.shape[-2:], mode='bilinear', align_corners=False)

            added = upsampled + lateral
            outputs.insert(0, self.output_convs[i](added))

        return outputs


class AttentionGate(nn.Module):
    def __init__(self, gate_channels: int, skip_channels: int, inter_channels: int = None):
        super().__init__()

        if inter_channels is None:
            inter_channels = gate_channels // 2

        self.W_gate = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, 1, bias=False),
            nn.BatchNorm2d(inter_channels)
        )

        self.W_skip = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, 1, bias=False),
            nn.BatchNorm2d(inter_channels)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        gate_conv = self.W_gate(gate)
        skip_conv = self.W_skip(skip)

        if gate_conv.shape[-2:] != skip_conv.shape[-2:]:
            gate_conv = F.interpolate(gate_conv, size=skip_conv.shape[-2:], mode='bilinear', align_corners=False)

        psi = self.relu(gate_conv + skip_conv)
        psi = self.psi(psi)

        return skip * psi


class CrossAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        dropout: float = 0.0,
        bias: bool = True
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = query.size(0)

        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        q = q.view(batch_size, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.view(batch_size, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(batch_size, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if attn_mask is not None:
            attn = attn.masked_fill(attn_mask == 0, float('-inf'))

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)

        out = out.permute(0, 2, 1, 3).contiguous().view(batch_size, -1, self.embed_dim)

        out = self.out_proj(out)

        return out, attn


class GraphConvolutionLayer(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        dropout: float = 0.0
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)

        self.dropout = nn.Dropout(dropout)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, features: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        support = torch.matmul(features, self.weight)
        output = torch.matmul(adj, support)

        if self.bias is not None:
            output = output + self.bias

        return self.dropout(output)


class GraphAttentionLayer(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_heads: int = 1,
        dropout: float = 0.0,
        alpha: float = 0.2
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.head_dim = out_features // num_heads

        assert self.head_dim * num_heads == out_features, "out_features must be divisible by num_heads"

        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.a = nn.Parameter(torch.FloatTensor(2 * out_features, 1))

        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(alpha)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.xavier_uniform_(self.a)

    def forward(self, features: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        batch_size = features.size(0)

        h = torch.matmul(features, self.weight).view(batch_size, -1, self.num_heads, self.head_dim)
        h = h.transpose(1, 2)

        a_input = torch.cat([
            h.repeat(1, 1, 1, 2).view(batch_size, self.num_heads, -1, 2 * self.head_dim),
            h.repeat(1, 1, 2, 1)
        ], dim=-1)

        e = self.leaky_relu(torch.matmul(a_input, self.a).squeeze(-1))

        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=-1)
        attention = self.dropout(attention)

        h_prime = torch.matmul(attention, h)

        return h_prime.transpose(1, 2).contiguous().view(batch_size, -1, self.out_features)


class LightweightValueBind(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 128,
        num_factors: int = 3,
        dropout: float = 0.2
    ):
        super().__init__()

        self.embedding_dim = embedding_dim

        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 128, stride=2),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

        self.text_encoder = nn.Sequential(
            nn.Embedding(30000, embedding_dim),
            nn.LSTM(embedding_dim, embedding_dim, num_layers=1, batch_first=True, bidirectional=True),
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

        self.numeric_encoder = nn.Sequential(
            nn.Linear(22, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

        self.fusion = nn.Sequential(
            nn.Linear(embedding_dim * 3, embedding_dim * 2),
            nn.LayerNorm(embedding_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(inplace=True)
        )

        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim // 2, 1)
        )

        self.factor_head = nn.Linear(embedding_dim, num_factors)

        self.grade_head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(embedding_dim // 2, 5)
        )

    def forward(
        self,
        images: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        numeric_features: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        embeddings = []

        if images is not None:
            image_emb = self.image_encoder(images)
            embeddings.append(image_emb)

        if input_ids is not None and attention_mask is not None:
            text_emb, _ = self.text_encoder(input_ids)
            text_emb = text_emb.mean(dim=1)
            embeddings.append(text_emb)

        if numeric_features is not None:
            numeric_emb = self.numeric_encoder(numeric_features)
            embeddings.append(numeric_emb)

        if len(embeddings) == 0:
            raise ValueError("At least one modality must be provided")

        combined = torch.cat(embeddings, dim=-1)
        fused = self.fusion(combined)

        price = self.decoder(fused).squeeze(-1)
        factor_scores = self.factor_head(fused)
        grade_logits = self.grade_head(fused)

        return {
            'price': price,
            'factor_scores': factor_scores,
            'grade_logits': grade_logits,
            'embedding': fused
        }


class HeavyValueBind(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 512,
        num_factors: int = 3,
        num_layers: int = 4,
        dropout: float = 0.3
    ):
        super().__init__()

        self.embedding_dim = embedding_dim

        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),

            BottleBlock(64, 64, 256, num_layers=3, stride=1),
            BottleBlock(256, 128, 512, num_layers=4, stride=2),
            BottleBlock(512, 256, 1024, num_layers=6, stride=2),
            BottleBlock(1024, 512, embedding_dim, num_layers=3, stride=2),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

        self.text_encoder = nn.Sequential(
            nn.Embedding(50000, embedding_dim),
            nn.LSTM(embedding_dim, embedding_dim, num_layers=2, batch_first=True,
                   bidirectional=True, dropout=dropout),
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

        self.numeric_encoder = nn.Sequential(
            nn.Linear(22, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

        self.cross_attention = CrossAttention(embedding_dim, num_heads=8, dropout=dropout)

        self.fusion = nn.Sequential(
            nn.Linear(embedding_dim * 3, embedding_dim * 2),
            nn.LayerNorm(embedding_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

        for _ in range(num_layers):
            self.fusion.add_module('residual_attention', CrossAttention(embedding_dim, num_heads=8))

        self.price_decoder = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.LayerNorm(embedding_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim // 2, embedding_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(embedding_dim // 4, 1)
        )

        self.factor_head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.LayerNorm(embedding_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(embedding_dim // 2, num_factors)
        )

        self.grade_head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.LayerNorm(embedding_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim // 2, 5)
        )

    def forward(
        self,
        images: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        numeric_features: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        embeddings = []

        if images is not None:
            image_emb = self.image_encoder(images)
            embeddings.append(image_emb)

        if input_ids is not None and attention_mask is not None:
            text_emb, _ = self.text_encoder(input_ids)
            text_emb = text_emb.mean(dim=1)
            embeddings.append(text_emb)

        if numeric_features is not None:
            numeric_emb = self.numeric_encoder(numeric_features)
            embeddings.append(numeric_emb)

        if len(embeddings) == 0:
            raise ValueError("At least one modality must be provided")

        if len(embeddings) >= 2:
            fused_emb = []
            for i, emb in enumerate(embeddings):
                if i == 0:
                    fused_emb.append(emb)
                else:
                    attended, _ = self.cross_attention(emb, embeddings[0], embeddings[0])
                    fused_emb.append(attended)
            embeddings = fused_emb

        combined = torch.cat(embeddings, dim=-1)
        fused = self.fusion(combined)

        price = self.price_decoder(fused).squeeze(-1)
        factor_scores = self.factor_head(fused)
        grade_logits = self.grade_head(fused)

        return {
            'price': price,
            'factor_scores': factor_scores,
            'grade_logits': grade_logits,
            'embedding': fused
        }


class EnsembleValueBind(nn.Module):
    def __init__(
        self,
        models: List[nn.Module] = None,
        weights: Optional[List[float]] = None
    ):
        super().__init__()

        if models is None:
            self.models = nn.ModuleList([
                LightweightValueBind(embedding_dim=128),
                HeavyValueBind(embedding_dim=256)
            ])
        else:
            self.models = nn.ModuleList(models)

        if weights is None:
            self.weights = [1.0 / len(self.models)] * len(self.models)
        else:
            self.weights = weights

        self.weights = torch.tensor(self.weights, dtype=torch.float32)
        self.weights = self.weights / self.weights.sum()

    def forward(
        self,
        images: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        numeric_features: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        all_outputs = []

        for model in self.models:
            with torch.no_grad():
                outputs = model(
                    images=images,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    numeric_features=numeric_features
                )
            all_outputs.append(outputs)

        ensemble_outputs = {}

        price_list = [out['price'] for out in all_outputs]
        price_stack = torch.stack(price_list)
        ensemble_outputs['price'] = (price_stack * self.weights.view(1, -1)).sum(dim=-1)

        factor_list = [out['factor_scores'] for out in all_outputs]
        factor_stack = torch.stack(factor_list)
        ensemble_outputs['factor_scores'] = (factor_stack * self.weights.view(1, 1, -1)).sum(dim=-1)

        grade_list = [out['grade_logits'] for out in all_outputs]
        grade_stack = torch.stack(grade_list)
        ensemble_outputs['grade_logits'] = (grade_stack * self.weights.view(1, 1, -1)).sum(dim=-1)

        emb_list = [out['embedding'] for out in all_outputs]
        emb_stack = torch.stack(emb_list)
        ensemble_outputs['embedding'] = (emb_stack * self.weights.view(1, 1, -1)).sum(dim=-1)

        ensemble_outputs['individual_predictions'] = all_outputs

        return ensemble_outputs


class MixtureOfExperts(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_experts: int = 4,
        hidden_dim: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()

        self.num_experts = num_experts

        self.gate = nn.Sequential(
            nn.Linear(input_dim, num_experts),
            nn.Softmax(dim=-1)
        )

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim)
            )
            for _ in range(num_experts)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_weights = self.gate(x)

        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=-1)

        output = torch.matmul(expert_outputs, gate_weights.unsqueeze(-1)).squeeze(-1)

        return output


class DynamicRouting(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_routes: int = 3,
        capacity_factor: float = 1.0
    ):
        super().__init__()

        self.input_dim = input_dim
        self.num_routes = num_routes
        self.capacity_factor = capacity_factor

        self.routing_weights = nn.Parameter(torch.ones(num_routes) / num_routes)

        self.route_transforms = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, input_dim // 2),
                nn.ReLU(inplace=True),
                nn.Linear(input_dim // 2, input_dim)
            )
            for _ in range(num_routes)
        ])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        routing_probs = F.softmax(self.routing_weights, dim=-1)

        routed_outputs = []
        for i, transform in enumerate(self.route_transforms):
            capacity = int(x.size(0) * self.capacity_factor * routing_probs[i])

            transformed = transform(x)

            indices = torch.randperm(x.size(0))[:capacity]
            routed = transformed[indices]

            if routed.size(0) < capacity:
                padding = torch.zeros(capacity - routed.size(0), self.input_dim, device=x.device)
                routed = torch.cat([routed, padding], dim=0)

            routed_outputs.append(routed)

        output = torch.stack(routed_outputs, dim=0).sum(dim=0) / self.num_routes

        return output, routing_probs


def create_model_variant(
    variant: str = "standard",
    embedding_dim: int = 256,
    num_factors: int = 3,
    dropout: float = 0.2
) -> nn.Module:
    if variant == "lightweight":
        return LightweightValueBind(
            embedding_dim=embedding_dim // 2,
            num_factors=num_factors,
            dropout=dropout
        )
    elif variant == "heavy":
        return HeavyValueBind(
            embedding_dim=embedding_dim * 2,
            num_factors=num_factors,
            dropout=dropout
        )
    elif variant == "ensemble":
        return EnsembleValueBind()
    elif variant == "standard":
        from .valuebind import ValueBind
        from .valuebind import ValueBindConfig

        config = ValueBindConfig(
            embedding_dim=embedding_dim,
            num_factors=num_factors,
            dropout=dropout
        )
        return ValueBind(config)
    else:
        raise ValueError(f"Unknown variant: {variant}")
