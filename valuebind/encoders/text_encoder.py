"""
Text Encoder Module for ValueBind.

This module implements comprehensive text encoding capabilities including:
- Multiple backbone options (BERT, RoBERTa, DeBERTa, DistilBERT)
- Advanced attention mechanisms for value-relevant token highlighting
- Multi-scale text feature extraction
- Keyword-aware pooling strategies
- Rich metadata encoding for device condition description
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple, Union, Any
import math
import warnings


PRICE_RELEVANT_KEYWORDS = [
    "cracked", "scratched", "damaged", "broken", "fractured", "chipped",
    "original", "replaced", "genuine", "authentic", "official", "aftermarket",
    "battery", "screen", "display", "body", "chassis", "frame", "camera", "lens",
    "speaker", "microphone", "port", "connector", "button", "sensor",
    "excellent", "good", "fair", "poor", "mint", "pristine", "decent", "average",
    "scratch", "dent", "wear", "scrape", "scuff", "mark", "stain", "tear",
    "functional", "working", "nonfunctional", "malfunctioning", "dead", "alive",
    "new", "used", "refurbished", "like_new", "open_box", "sealed", "untouched",
    "original_packaging", "accessories", "charger", "cable", "manual", "warranty",
    "scratches", "cracks", "spots", "discoloration", "burn", "bulge", "swollen"
]

DEVICE_CONDITION_KEYWORDS = [
    "perfect", "flawless", "immaculate", "spotless", "clean", "dirty",
    "heavy_use", "light_use", "moderate_use", "well_maintained", "neglected",
    "smoke_free", "pet_free", "indoor", "outdoor", "water_damage", "liquid_damage",
    "dropped", "crushed", "bent", "warped", "missing", "incomplete", "partial"
]

CATEGORY_SPECIFIC_TERMS = [
    "model", "generation", "series", "storage", "memory", "ram", "gb", "tb",
    "carrier", "unlocked", "activation", "imei", "serial", "part_number",
    "sku", "upc", "ean", "color", "finish", "edition", "variant", "configuration"
]


@dataclass
class TextEncoderConfig:
    encoder_type: str = "bert"
    pretrained_model: str = "bert-base-uncased"
    embedding_dim: int = 768
    max_length: int = 256
    freeze_backbone: bool = False
    freeze_layers: int = 0
    use_keyword_attention: bool = True
    use_multi_scale: bool = True
    use_hierarchical_pooling: bool = True
    use_rich_metadata: bool = True
    dropout: float = 0.1
    attention_dropout: float = 0.1
    hidden_dropout: float = 0.1
    pool_type: str = "weighted_mean"
    use_char_encoding: bool = False
    char_embedding_dim: int = 64
    max_char_length: int = 512
    use_positional_encoding: bool = True
    use_segment_encoding: bool = True
    use_token_type_encoding: bool = True
    normalize_embeddings: bool = True
    use_layernorm: bool = True
    projection_layers: int = 2
    attention_heads: int = 8
    use_cross_attention: bool = False
    cross_attention_sources: int = 3
    use_memory_augmentation: bool = False
    memory_size: int = 128
    use_knowledge_distillation: bool = False    
    teacher_model= None
    temperature: float = 2.0
    alpha_kd: float = 0.5
    use_contrastive_learning: bool = False
    contrastive_temperature: float = 0.1
    use_masked_lm: bool = False
    masked_lm_prob: float = 0.15


@dataclass
class KeywordConfig:
    price_keywords: List[str] = field(default_factory=lambda: PRICE_RELEVANT_KEYWORDS)
    condition_keywords: List[str] = field(default_factory=lambda: DEVICE_CONDITION_KEYWORDS)
    category_terms: List[str] = field(default_factory=lambda: CATEGORY_SPECIFIC_TERMS)
    keyword_embedding_dim: int = 128
    use_attention_masking: bool = True
    use_keyword_bonus: bool = True
    keyword_bonus_weight: float = 0.3
    use_keyword_gate: bool = True
    keyword_gate_bias: float = 0.5


class PositionalEncoding(nn.Module):
    def __init__(self, embedding_dim: int, max_length: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_length, embedding_dim)
        position = torch.arange(0, max_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embedding_dim, 2).float() * (-math.log(10000.0) / embedding_dim))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TokenTypeEncoding(nn.Module):
    def __init__(self, embedding_dim: int, num_types: int = 4):
        super().__init__()
        self.embedding = nn.Embedding(num_types, embedding_dim)

    def forward(self, x: torch.Tensor, token_type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        if token_type_ids is None:
            batch_size = x.size(0)
            seq_length = x.size(1)
            token_type_ids = torch.zeros(batch_size, seq_length, dtype=torch.long, device=x.device)

        return x + self.embedding(token_type_ids)


class CharLevelEncoder(nn.Module):
    def __init__(self, vocab_size: int = 256, embedding_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.char_embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.conv1 = nn.Conv1d(embedding_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=7, padding=3)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.projection = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        x = self.char_embedding(char_ids).transpose(1, 2)
        x1 = F.relu(self.conv1(x))
        x2 = F.relu(self.conv2(x))
        x3 = F.relu(self.conv3(x))
        x = x1 + x2 + x3
        x = self.pool(x).squeeze(-1)
        return self.projection(x)


class KeywordEmbedder(nn.Module):
    def __init__(self, config: KeywordConfig, hidden_dim: int):
        super().__init__()
        self.config = config
        self.hidden_dim = hidden_dim

        total_keywords = len(config.price_keywords) + len(config.condition_keywords) + len(config.category_terms)
        self.keyword_embedding = nn.Embedding(total_keywords + 1, config.keyword_embedding_dim)
        self.keyword_proj = nn.Linear(config.keyword_embedding_dim, hidden_dim)

        self.use_keyword_gate = config.use_keyword_gate
        if config.use_keyword_gate:
            self.keyword_gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Sigmoid()
            )

        self.use_keyword_bonus = config.use_keyword_bonus
        if config.use_keyword_bonus:
            self.keyword_bonus_scale = nn.Parameter(torch.tensor(config.keyword_bonus_weight))

        self.keyword_fc = nn.Linear(hidden_dim, 1)

    def get_keyword_embedding(
        self,
        input_ids: torch.Tensor,
        keyword_masks: Optional[Dict[str, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_length = input_ids.shape
        device = input_ids.device

        keyword_emb = self.keyword_embedding(input_ids.clamp(0, self.keyword_embedding.num_embeddings - 1))
        keyword_emb = self.keyword_proj(keyword_emb)

        keyword_scores = self.keyword_fc(keyword_emb).squeeze(-1)

        if keyword_masks is not None and self.use_keyword_gate:
            combined_mask = torch.zeros_like(keyword_scores)
            for mask_type, mask in keyword_masks.items():
                combined_mask = combined_mask + mask.float()

            keyword_gate = self.keyword_gate(torch.cat([keyword_emb.mean(dim=1).unsqueeze(1).expand(-1, seq_length, -1), keyword_emb], dim=-1))
            keyword_scores = keyword_scores * keyword_gate.squeeze(-1)

        if self.use_keyword_bonus:
            keyword_scores = keyword_scores + self.keyword_bonus_scale * keyword_scores.abs()

        return keyword_emb, keyword_scores

    def forward(
        self,
        input_ids: torch.Tensor,
        keyword_masks: Optional[Dict[str, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.get_keyword_embedding(input_ids, keyword_masks)


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_keyword_attention: bool = True
    ):
        super().__init__()
        assert embedding_dim % num_heads == 0, "embedding_dim must be divisible by num_heads"

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.use_keyword_attention = use_keyword_attention

        self.q_proj = nn.Linear(embedding_dim, embedding_dim)
        self.k_proj = nn.Linear(embedding_dim, embedding_dim)
        self.v_proj = nn.Linear(embedding_dim, embedding_dim)

        if use_keyword_attention:
            self.keyword_q_proj = nn.Linear(embedding_dim, embedding_dim)
            self.keyword_k_proj = nn.Linear(embedding_dim, embedding_dim)

        self.out_proj = nn.Linear(embedding_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)

        self.attention_weights = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        keyword_scores: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_length, _ = hidden_states.shape

        q = self.q_proj(hidden_states).view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)

        if self.use_keyword_attention and keyword_scores is not None:
            keyword_q = self.keyword_q_proj(hidden_states).view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
            keyword_k = self.keyword_k_proj(hidden_states).view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)

            keyword_q = keyword_q * keyword_scores.unsqueeze(1).unsqueeze(-1)
            keyword_k = keyword_k * keyword_scores.unsqueeze(1).unsqueeze(-1)

            q = q + keyword_q
            k = k + keyword_k

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if attention_mask is not None:
            attention_mask_expanded = attention_mask.unsqueeze(1).unsqueeze(2)
            attention_mask_expanded = attention_mask_expanded.expand(batch_size, self.num_heads, seq_length, seq_length)
            scores = scores.masked_fill(attention_mask_expanded == 0, float('-inf'))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        self.attention_weights = attn_weights

        context = torch.matmul(attn_weights, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_length, self.embedding_dim)
        output = self.out_proj(context)

        return output, attn_weights


class TransformerBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        use_keyword_attention: bool = True
    ):
        super().__init__()

        self.attention = MultiHeadSelfAttention(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            use_keyword_attention=use_keyword_attention
        )

        self.attention_norm = nn.LayerNorm(embedding_dim)

        mlp_hidden_dim = int(embedding_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embedding_dim),
            nn.Dropout(dropout)
        )
        self.mlp_norm = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        keyword_scores: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_output, attn_weights = self.attention(
            self.attention_norm(hidden_states),
            attention_mask=attention_mask,
            keyword_scores=keyword_scores
        )
        hidden_states = hidden_states + attn_output

        mlp_output = self.mlp(self.mlp_norm(hidden_states))
        hidden_states = hidden_states + mlp_output

        return hidden_states, attn_weights


class HierarchicalPooling(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_levels: int = 3,
        pooling_type: str = "weighted"
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_levels = num_levels
        self.pooling_type = pooling_type

        if pooling_type == "weighted":
            self.level_weights = nn.Parameter(torch.ones(num_levels) / num_levels)
        elif pooling_type == "attention":
            self.level_attention = nn.Sequential(
                nn.Linear(embedding_dim, embedding_dim // 2),
                nn.Tanh(),
                nn.Linear(embedding_dim // 2, 1)
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        batch_size, seq_length, _ = hidden_states.shape

        level_outputs = {}
        level_pooled = {}

        segment_size = seq_length // self.num_levels

        for level in range(self.num_levels):
            start_idx = level * segment_size
            end_idx = seq_length if level == self.num_levels - 1 else (level + 1) * segment_size

            level_states = hidden_states[:, start_idx:end_idx, :]
            level_mask = attention_mask[:, start_idx:end_idx] if attention_mask is not None else None

            if self.pooling_type == "mean":
                if level_mask is not None:
                    masked_states = level_states * level_mask.unsqueeze(-1).float()
                    count = level_mask.sum(dim=1, keepdim=True).clamp(min=1)
                    pooled = masked_states.sum(dim=1) / count
                else:
                    pooled = level_states.mean(dim=1)

            elif self.pooling_type == "max":
                if level_mask is not None:
                    masked_states = level_states.masked_fill(level_mask.unsqueeze(-1) == 0, float('-inf'))
                    pooled, _ = masked_states.max(dim=1)
                else:
                    pooled, _ = level_states.max(dim=1)

            elif self.pooling_type == "weighted":
                weights = F.softmax(self.level_weights, dim=0)
                if level_mask is not None:
                    masked_states = level_states * level_mask.unsqueeze(-1).float()
                    count = level_mask.sum(dim=1, keepdim=True).clamp(min=1)
                    weighted_pooled = (masked_states.sum(dim=1) / count) * weights[level]
                else:
                    weighted_pooled = level_states.mean(dim=1) * weights[level]
                pooled = weighted_pooled

            elif self.pooling_type == "attention":
                attn_scores = self.level_attention(level_states).squeeze(-1)
                if level_mask is not None:
                    attn_scores = attn_scores.masked_fill(level_mask == 0, float('-inf'))
                attn_weights = F.softmax(attn_scores, dim=1)
                pooled = (level_states * attn_weights.unsqueeze(-1)).sum(dim=1)

            level_outputs[f"level_{level}"] = level_states
            level_pooled[f"level_{level}"] = pooled

        if self.pooling_type == "attention":
            all_pooled = torch.stack([level_pooled[f"level_{i}"] for i in range(self.num_levels)], dim=1)
            attn_scores = self.level_attention(all_pooled).squeeze(-1)
            final_weights = F.softmax(attn_scores, dim=1)
            final_pooled = (all_pooled * final_weights.unsqueeze(-1)).sum(dim=1)
        else:
            final_pooled = torch.stack([level_pooled[f"level_{i}"] for i in range(self.num_levels)], dim=1).mean(dim=1)

        return final_pooled, level_pooled


class MultiScaleFeatureExtractor(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        scales: List[int] = [3, 5, 7],
        num_channels: int = 256
    ):
        super().__init__()
        self.scales = scales
        self.num_channels = num_channels

        self.conv_layers = nn.ModuleList([
            nn.Conv1d(embedding_dim, num_channels, kernel_size=s, padding=s // 2)
            for s in scales
        ])

        self.norm_layers = nn.ModuleList([
            nn.LayerNorm(num_channels) for _ in scales
        ])

        self.output_proj = nn.Linear(num_channels * len(scales), embedding_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = hidden_states.transpose(1, 2)

        scale_outputs = []
        for conv, norm in zip(self.conv_layers, self.norm_layers):
            conv_out = conv(x)
            conv_out = conv_out.transpose(1, 2)
            conv_out = norm(conv_out)
            scale_outputs.append(conv_out)

        multi_scale = torch.cat(scale_outputs, dim=-1)
        output = self.output_proj(multi_scale)

        return output


class CrossModalTextAttention(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        num_sources: int = 3
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_sources = num_sources

        self.source_proj = nn.ModuleList([
            nn.Linear(embedding_dim, embedding_dim) for _ in range(num_sources)
        ])

        self.q_proj = nn.Linear(embedding_dim, embedding_dim)
        self.k_proj = nn.Linear(embedding_dim, embedding_dim)
        self.v_proj = nn.Linear(embedding_dim, embedding_dim)
        self.out_proj = nn.Linear(embedding_dim, embedding_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        text_hidden: torch.Tensor,
        external_sources: List[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_size = text_hidden.size(0)

        source_contexts = []
        for i, source in enumerate(external_sources):
            proj_source = self.source_proj[i](source)
            source_contexts.append(proj_source)

        combined_sources = torch.stack(source_contexts, dim=1)
        combined_sources = combined_sources.view(batch_size, -1, self.embedding_dim)

        q = self.q_proj(text_hidden)
        k = self.k_proj(combined_sources)
        v = self.v_proj(combined_sources)

        q = q.view(batch_size, -1, self.num_heads, self.embedding_dim // self.num_heads).transpose(1, 2)
        k = k.view(batch_size, -1, self.num_heads, self.embedding_dim // self.num_heads).transpose(1, 2)
        v = v.view(batch_size, -1, self.num_heads, self.embedding_dim // self.num_heads).transpose(1, 2)

        scale = (self.embedding_dim // self.num_heads) ** -0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale

        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask.unsqueeze(1) == 0, float('-inf'))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.embedding_dim)
        output = self.out_proj(context)

        return output


class MemoryAugmentedModule(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        memory_size: int = 128,
        num_heads: int = 8
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.memory_size = memory_size
        self.num_heads = num_heads

        self.memory_key = nn.Linear(embedding_dim, memory_size * num_heads)
        self.memory_value = nn.Linear(embedding_dim, memory_size * num_heads)

        self.memory_query_proj = nn.Linear(embedding_dim, embedding_dim)
        self.output_proj = nn.Linear(embedding_dim, embedding_dim)

        self.memory_init = nn.Parameter(torch.randn(1, memory_size, embedding_dim))

    def forward(
        self,
        hidden_states: torch.Tensor,
        memory_read_weights: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        batch_size = hidden_states.size(0)

        memory_keys = self.memory_key(self.memory_init.expand(batch_size, -1, -1))
        memory_values = self.memory_value(self.memory_init.expand(batch_size, -1, -1))

        query = self.memory_query_proj(hidden_states)

        scale = (self.embedding_dim // self.num_heads) ** -0.5
        head_dim = self.embedding_dim // self.num_heads

        query = query.view(batch_size, -1, self.num_heads, head_dim).transpose(1, 2)
        memory_keys = memory_keys.view(batch_size, self.memory_size, self.num_heads, head_dim).transpose(1, 2)
        memory_values = memory_values.view(batch_size, self.memory_size, self.num_heads, head_dim).transpose(1, 2)

        scores = torch.matmul(query, memory_keys.transpose(-2, -1)) * scale

        attn_weights = F.softmax(scores, dim=-1)

        memory_context = torch.matmul(attn_weights, memory_values)
        memory_context = memory_context.transpose(1, 2).contiguous().view(batch_size, -1, self.embedding_dim)
        output = self.output_proj(memory_context)

        read_info = {
            "read_weights": attn_weights,
            "memory_keys": memory_keys,
            "memory_values": memory_values
        }

        return output, read_info


class TextEncoder(nn.Module):
    def __init__(self, config: Optional[TextEncoderConfig] = None):
        super().__init__()

        if config is None:
            config = TextEncoderConfig()

        self.config = config
        self.encoder_type = config.encoder_type.lower()
        self.embedding_dim = config.embedding_dim

        self.keyword_config = KeywordConfig()
        self.keyword_embedder = KeywordEmbedder(self.keyword_config, config.embedding_dim)

        if config.use_char_encoding:
            self.char_encoder = CharLevelEncoder(
                embedding_dim=config.char_embedding_dim,
                hidden_dim=config.embedding_dim
            )

        self.use_positional_encoding = config.use_positional_encoding
        if config.use_positional_encoding:
            self.positional_encoding = PositionalEncoding(
                embedding_dim=config.embedding_dim,
                max_length=config.max_length,
                dropout=config.dropout
            )

        self.use_token_type_encoding = config.use_token_type_encoding
        if config.use_token_type_encoding:
            self.token_type_encoding = TokenTypeEncoding(
                embedding_dim=config.embedding_dim,
                num_types=4
            )

        self.use_multi_scale = config.use_multi_scale
        if config.use_multi_scale:
            self.multi_scale_extractor = MultiScaleFeatureExtractor(
                embedding_dim=config.embedding_dim,
                scales=[3, 5, 7, 9],
                num_channels=config.embedding_dim // 2
            )

        self.use_hierarchical_pooling = config.use_hierarchical_pooling
        if config.use_hierarchical_pooling:
            self.hierarchical_pooling = HierarchicalPooling(
                embedding_dim=config.embedding_dim,
                num_levels=3,
                pooling_type="attention"
            )

        self.use_cross_attention = config.use_cross_attention
        if config.use_cross_attention:
            self.cross_attention = CrossModalTextAttention(
                embedding_dim=config.embedding_dim,
                num_heads=config.attention_heads,
                dropout=config.attention_dropout,
                num_sources=config.cross_attention_sources
            )

        self.use_memory_augmentation = config.use_memory_augmentation
        if config.use_memory_augmentation:
            self.memory_module = MemoryAugmentedModule(
                embedding_dim=config.embedding_dim,
                memory_size=config.memory_size,
                num_heads=config.attention_heads
            )

        self.projection_layers = self._build_projection_layers()

        self.use_layernorm = config.use_layernorm
        if config.use_layernorm:
            self.layer_norm = nn.LayerNorm(config.embedding_dim)

        self.normalize_embeddings = config.normalize_embeddings
        self.dropout = nn.Dropout(config.dropout)

        self.transformer_blocks = self._build_transformer_blocks()

        self.tokenizer = None
        self.transformer = None

        self._initialize_backbone()

    def _build_projection_layers(self) -> nn.Module:
        layers = []
        in_dim = self.config.embedding_dim

        for _ in range(self.config.projection_layers - 1):
            layers.extend([
                nn.Linear(in_dim, in_dim * 2),
                nn.GELU(),
                nn.Dropout(self.config.dropout),
            ])
            in_dim = in_dim * 2

        layers.append(nn.Linear(in_dim, self.embedding_dim))

        return nn.Sequential(*layers)

    def _build_transformer_blocks(self) -> nn.ModuleList:
        num_layers = 4
        blocks = nn.ModuleList([
            TransformerBlock(
                embedding_dim=self.config.embedding_dim,
                num_heads=self.config.attention_heads,
                mlp_ratio=4.0,
                dropout=self.config.dropout,
                use_keyword_attention=self.config.use_keyword_attention
            )
            for _ in range(num_layers)
        ])
        return blocks

    def _initialize_backbone(self):
        if self.encoder_type == "bert":
            try:
                from transformers import BertModel, BertConfig
                bert_config = BertConfig(
                    hidden_size=self.config.embedding_dim,
                    num_hidden_layers=6,
                    num_attention_heads=self.config.attention_heads,
                    intermediate_size=self.config.embedding_dim * 4,
                    hidden_dropout_prob=self.config.dropout,
                    attention_probs_dropout_prob=self.config.attention_dropout,
                    max_position_embeddings=self.config.max_length
                )
                self.transformer = BertModel(bert_config)
            except ImportError:
                warnings.warn("transformers not installed, using fallback transformer")
                self.transformer = None

        elif self.encoder_type == "roberta":
            try:
                from transformers import RobertaModel, RobertaConfig
                roberta_config = RobertaConfig(
                    hidden_size=self.config.embedding_dim,
                    num_hidden_layers=6,
                    num_attention_heads=self.config.attention_heads,
                    intermediate_size=self.config.embedding_dim * 4,
                    hidden_dropout_prob=self.config.dropout,
                    attention_probs_dropout_prob=self.config.attention_dropout,
                    max_position_embeddings=self.config.max_length
                )
                self.transformer = RobertaModel(roberta_config)
            except ImportError:
                warnings.warn("transformers not installed, using fallback transformer")
                self.transformer = None

        elif self.encoder_type == "deberta":
            try:
                from transformers import DebertaModel, DebertaConfig
                deberta_config = DebertaConfig(
                    hidden_size=self.config.embedding_dim,
                    num_hidden_layers=6,
                    num_attention_heads=self.config.attention_heads,
                    intermediate_size=self.config.embedding_dim * 4,
                    hidden_dropout_prob=self.config.dropout,
                    attention_probs_dropout_prob=self.config.attention_dropout,
                    max_position_embeddings=self.config.max_length
                )
                self.transformer = DebertaModel(deberta_config)
            except ImportError:
                warnings.warn("transformers not installed, using fallback transformer")
                self.transformer = None

        elif self.encoder_type == "distilbert":
            try:
                from transformers import DistilBertModel, DistilBertConfig
                distilbert_config = DistilBertConfig(
                    hidden_size=self.config.embedding_dim,
                    num_layers=4,
                    num_attention_heads=self.config.attention_heads,
                    intermediate_size=self.config.embedding_dim * 4,
                    dropout=self.config.dropout,
                    max_position_embeddings=self.config.max_length
                )
                self.transformer = DistilBertModel(distilbert_config)
            except ImportError:
                warnings.warn("transformers not installed, using fallback transformer")
                self.transformer = None

        else:
            self.transformer = None

        if self.transformer is not None and self.config.freeze_backbone:
            for param in self.transformer.parameters():
                param.requires_grad = False

    def _get_keyword_masks(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        batch_size, seq_length = input_ids.shape
        device = input_ids.device

        price_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        condition_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        category_mask = torch.zeros_like(input_ids, dtype=torch.bool)

        keyword_masks = {
            "price": price_mask,
            "condition": condition_mask,
            "category": category_mask
        }

        return keyword_masks

    def _encode_with_backbone(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self.transformer is not None:
            if self.encoder_type in ["bert", "roberta", "deberta", "distilbert"]:
                outputs = self.transformer(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids if self.use_token_type_encoding else None
                )
                hidden_states = outputs.last_hidden_state
            else:
                hidden_states = self._fallback_encode(input_ids, attention_mask)
        else:
            hidden_states = self._fallback_encode(input_ids, attention_mask)

        return hidden_states

    def _fallback_encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        batch_size, seq_length = input_ids.shape

        embeddings = nn.functional.embedding(
            input_ids,
            torch.randn(seq_length, self.config.embedding_dim, device=input_ids.device)
        )

        if self.use_positional_encoding:
            embeddings = self.positional_encoding(embeddings)

        hidden_states = embeddings
        for block in self.transformer_blocks:
            hidden_states, _ = block(
                hidden_states,
                attention_mask=attention_mask
            )

        return hidden_states

    def _pool_text_features(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        keyword_scores: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.config.pool_type == "cls":
            pooled = hidden_states[:, 0, :]

        elif self.config.pool_type == "mean":
            if attention_mask is not None:
                masked_states = hidden_states * attention_mask.unsqueeze(-1).float()
                count = attention_mask.sum(dim=1, keepdim=True).clamp(min=1)
                pooled = masked_states.sum(dim=1) / count
            else:
                pooled = hidden_states.mean(dim=1)

        elif self.config.pool_type == "weighted_mean":
            if keyword_scores is not None:
                weights = F.softmax(keyword_scores, dim=-1)
                if attention_mask is not None:
                    weights = weights * attention_mask.float()
                    weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
                pooled = (hidden_states * weights.unsqueeze(-1)).sum(dim=1)
            else:
                pooled = self._pool_text_features(hidden_states, attention_mask, None)[0]

        elif self.config.pool_type == "hierarchical":
            if self.use_hierarchical_pooling:
                pooled, level_pooled = self.hierarchical_pooling(hidden_states, attention_mask)
            else:
                pooled = hidden_states.mean(dim=1)

        elif self.config.pool_type == "max":
            if attention_mask is not None:
                masked_states = hidden_states.masked_fill(attention_mask.unsqueeze(-1) == 0, float('-inf'))
                pooled, _ = masked_states.max(dim=1)
            else:
                pooled, _ = hidden_states.max(dim=1)

        else:
            pooled = hidden_states[:, 0, :]

        return pooled, hidden_states

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        external_contexts: Optional[List[torch.Tensor]] = None,
        return_hidden_states: bool = False
    ) -> Dict[str, torch.Tensor]:
        if attention_mask is None:
            attention_mask = (input_ids != 0).long()

        keyword_masks = self._get_keyword_masks(input_ids, attention_mask)

        keyword_emb, keyword_scores = self.keyword_embedder(input_ids, keyword_masks)

        hidden_states = self._encode_with_backbone(input_ids, attention_mask, token_type_ids)

        if self.use_multi_scale:
            multi_scale_out = self.multi_scale_extractor(hidden_states, attention_mask)
            hidden_states = hidden_states + multi_scale_out

        for block in self.transformer_blocks:
            hidden_states, attn_weights = block(
                hidden_states,
                attention_mask=attention_mask,
                keyword_scores=keyword_scores
            )

        if self.use_cross_attention and external_contexts is not None:
            cross_out = self.cross_attention(
                hidden_states,
                external_contexts,
                attention_mask=attention_mask
            )
            hidden_states = hidden_states + cross_out

        if self.use_memory_augmentation:
            memory_out, memory_info = self.memory_module(hidden_states)
            hidden_states = hidden_states + memory_out

        pooled, all_hidden = self._pool_text_features(
            hidden_states,
            attention_mask,
            keyword_scores
        )

        projected = self.projection_layers(pooled)

        if self.use_layernorm:
            projected = self.layer_norm(projected)

        if self.normalize_embeddings:
            projected = F.normalize(projected, p=2, dim=-1)

        projected = self.dropout(projected)

        output = {
            "features": projected,
            "pooled_features": pooled,
            "hidden_states": all_hidden,
            "keyword_scores": keyword_scores,
            "attention_weights": attn_weights if hasattr(self, 'transformer_blocks') else None
        }

        if self.use_memory_augmentation:
            output["memory_info"] = memory_info

        if return_hidden_states:
            output["all_hidden_states"] = hidden_states

        return output


class ContrastiveTextEncoder(TextEncoder):
    def __init__(self, config: Optional[TextEncoderConfig] = None):
        if config is not None:
            config.use_contrastive_learning = True
        super().__init__(config)

        self.contrastive_temperature = config.contrastive_temperature if config else 0.1
        self.contrastive_proj = nn.Linear(self.embedding_dim, self.embedding_dim)

    def forward_contrastive(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        encoded = self.forward(input_ids, attention_mask)

        proj_features = self.contrastive_proj(encoded["features"])
        proj_features = F.normalize(proj_features, p=2, dim=-1)

        output = {**encoded, "contrastive_features": proj_features}

        if labels is not None:
            loss = self._contrastive_loss(proj_features, labels)
            output["contrastive_loss"] = loss

        return output

    def _contrastive_loss(
        self,
        features: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        batch_size = features.size(0)

        labels = labels.view(batch_size, -1)
        if labels.size(1) == 1:
            labels = labels.squeeze(-1)

        features = F.normalize(features, p=2, dim=-1)
        similarity_matrix = torch.matmul(features, features.T) / self.contrastive_temperature

        mask = torch.eq(labels.unsqueeze(1), labels.unsqueeze(0)).float()

        mask_diag = mask.fill_diagonal_(0)

        pos_mask = mask
        neg_mask = 1 - mask

        pos_loss = (similarity_matrix * pos_mask).sum(dim=1) / pos_mask.sum(dim=1).clamp(min=1)
        neg_loss = (similarity_matrix * neg_mask).sum(dim=1) / neg_mask.sum(dim=1).clamp(min=1)

        loss = -(pos_loss - neg_loss).mean()

        return loss


def create_text_encoder(
    encoder_type: str = "bert",
    pretrained_model: str = "bert-base-uncased",
    embedding_dim: int = 768,
    **kwargs
) -> TextEncoder:
    config = TextEncoderConfig(
        encoder_type=encoder_type,
        pretrained_model=pretrained_model,
        embedding_dim=embedding_dim,
        **kwargs
    )
    return TextEncoder(config)


def create_contrastive_text_encoder(
    encoder_type: str = "bert",
    pretrained_model: str = "bert-base-uncased",
    embedding_dim: int = 768,
    contrastive_temperature: float = 0.1,
    **kwargs
) -> ContrastiveTextEncoder:
    config = TextEncoderConfig(
        encoder_type=encoder_type,
        pretrained_model=pretrained_model,
        embedding_dim=embedding_dim,
        **kwargs
    )
    return ContrastiveTextEncoder(config)
