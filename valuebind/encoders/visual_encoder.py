"""
Visual encoder for ValueBind using ResNet-50 with defect-aware ROI features.
Comprehensive implementation with multiple backbone options and advanced features.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from typing import Optional, Dict, List, Tuple, Any, Union, Callable
from dataclasses import dataclass
import logging

try:
    import torchvision.models as tv_models
    from torchvision.models import ResNet50_Weights, EfficientNet_B0_Weights, ViT_B_16_Weights
    from torchvision.ops import roi_align, nms
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False
    nms = None
    roi_align = None

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False

logger = logging.getLogger(__name__)


class SpatialAttention(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels // reduction, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.conv1(x)
        attn = self.relu(attn)
        attn = self.conv2(attn)
        attn = self.sigmoid(attn)
        return x * attn


class ChannelAttention(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        attn = self.sigmoid(avg_out + max_out)
        return x * attn


class CBAM(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 16, spatial_kernel_size: int = 7):
        super().__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(in_channels, reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class SEBlock(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 downsample: Optional[nn.Module] = None, use_se: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        self.se = SEBlock(out_channels) if use_se else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.se is not None:
            out = self.se(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class AttentionPool2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_channels // num_heads
        assert self.head_dim * num_heads == out_channels, "out_channels must be divisible by num_heads"

        self.q_proj = nn.Linear(in_channels, out_channels)
        self.k_proj = nn.Linear(in_channels, out_channels)
        self.v_proj = nn.Linear(in_channels, out_channels)
        self.out_proj = nn.Linear(out_channels, out_channels)

        self.scale = self.head_dim ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_flat = x.view(b, c, h * w).permute(0, 2, 1)

        q = self.q_proj(x_flat)
        k = self.k_proj(x_flat)
        v = self.v_proj(x_flat)

        q = q.view(b, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.view(b, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(b, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = (attn @ v).permute(0, 2, 1, 3).contiguous().view(b, -1, self.num_heads * self.head_dim)

        return out.mean(dim=1)


class DefectClassifier(nn.Module):
    def __init__(self, in_channels: int, num_defect_classes: int = 15, hidden_dim: int = 128):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, num_defect_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


class ROIAlignedFeatureExtractor(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, roi_pool_size: int = 7):
        super().__init__()
        self.roi_pool_size = roi_pool_size

        self.adaptive_pool = nn.AdaptiveAvgPool2d((roi_pool_size, roi_pool_size))

        self.projection = nn.Sequential(
            nn.Linear(in_channels * roi_pool_size * roi_pool_size, out_channels),
            nn.LayerNorm(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )

    def roi_align_forward(self, features: torch.Tensor, rois: torch.Tensor) -> torch.Tensor:
        if roi_align is None:
            pooled = self.adaptive_pool(features)
            b, c, h, w = pooled.shape
            return pooled.view(b, c * h * w)

        aligned = roi_align(
            features,
            rois,
            output_size=(self.roi_pool_size, self.roi_pool_size),
            spatial_scale=1.0 / 16.0,
            sampling_ratio=-1
        )

        b, n, c, h, w = aligned.shape
        aligned = aligned.view(b * n, c * h * w)

        return aligned

    def forward(self, features: torch.Tensor, rois: torch.Tensor) -> torch.Tensor:
        batch_size = features.size(0)

        if rois.size(0) == 0:
            return torch.zeros(batch_size, self.projection[0].out_features, device=features.device)

        roi_features = self.roi_align_forward(features, rois)

        projected = self.projection(roi_features)

        if projected.size(0) != batch_size:
            projected = projected.view(batch_size, -1)

        return projected


class KeywordAttentionPool(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_defect_types: int = 5):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(in_dim, in_dim // 4),
            nn.Tanh(),
            nn.Linear(in_dim // 4, 1)
        )
        self.defect_embedding = nn.Linear(num_defect_types, in_dim)
        self.output = nn.Sequential(
            nn.Linear(in_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.Dropout(0.1)
        )

    def forward(self, features: torch.Tensor, defect_scores: Optional[torch.Tensor] = None) -> torch.Tensor:
        attn_weights = self.attention(features)
        attn_weights = F.softmax(attn_weights, dim=1)

        pooled = (features * attn_weights).sum(dim=1)

        if defect_scores is not None:
            defect_emb = self.defect_embedding(defect_scores)
            combined = torch.cat([pooled, defect_emb], dim=-1)
        else:
            combined = torch.cat([pooled, pooled], dim=-1)

        return self.output(combined)


class DefectAwareROIPool(nn.Module):
    def __init__(self, feature_channels: int, roi_pool_size: int = 7, num_defect_classes: int = 15):
        super().__init__()
        self.roi_pool_size = roi_pool_size

        self.roi_extractor = ROIAlignedFeatureExtractor(feature_channels, feature_channels, roi_pool_size)

        self.defect_classifier = DefectClassifier(feature_channels, num_defect_classes)

        self.defect_attention_pool = KeywordAttentionPool(feature_channels, feature_channels, num_defect_classes)

        self.defect_enhanced_projection = nn.Sequential(
            nn.Linear(feature_channels * 2, feature_channels),
            nn.LayerNorm(feature_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )

    def forward(self, features: torch.Tensor, rois: torch.Tensor,
                defect_scores: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        roi_features = self.roi_extractor(features, rois)

        defect_logits = self.defect_classifier(roi_features)

        enhanced_features = self.defect_attention_pool(
            torch.cat([features.mean(dim=[2, 3]), roi_features], dim=-1),
            defect_scores
        )

        enhanced_features = self.defect_enhanced_projection(
            torch.cat([enhanced_features, roi_features], dim=-1)
        )

        return enhanced_features, defect_logits


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048,
                 dropout: float = 0.1, activation: str = "relu"):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = self._get_activation_fn(activation)

    def _get_activation_fn(self, activation: str):
        if activation == "relu":
            return nn.ReLU(inplace=True)
        elif activation == "gelu":
            return nn.GELU()
        elif activation == "silu":
            return nn.SiLU()
        return activation

    def forward(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None,
                src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        src2, _ = self.self_attn(src, src, src, attn_mask=src_mask,
                                  key_padding_mask=src_key_padding_mask)
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)

        return src


class VisionTransformerEncoder(nn.Module):
    def __init__(self, image_size: int = 224, patch_size: int = 16, in_channels: int = 3,
                 embed_dim: int = 768, depth: int = 12, num_heads: int = 12,
                 mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2

        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=dropout)

        self.blocks = nn.ModuleList([
            TransformerEncoderLayer(embed_dim, num_heads, int(embed_dim * mlp_ratio), dropout)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)

        x = self.patch_embed(x).flatten(2).permute(0, 2, 1)

        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        x = x + self.pos_embed
        x = self.pos_drop(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        return x[:, 0]


class EfficientNetEncoder(nn.Module):
    def __init__(self, variant: str = "efficientnet_b0", pretrained: bool = True,
                 embedding_dim: int = 512):
        super().__init__()
        if not TIMM_AVAILABLE:
            raise ImportError("timm is required for EfficientNet encoder. Install with: pip install timm")

        self.backbone = timm.create_model(variant, pretrained=pretrained, features_only=True)
        feature_channels = self.backbone.feature_info.channels()

        self.projection = nn.Sequential(
            nn.Conv2d(feature_channels[-1], embedding_dim, kernel_size=1),
            nn.AdaptiveAvgPool2d(1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.projection(features[-1]).flatten(1)


class SimpleCNNBackbone(nn.Module):
    def __init__(self, in_channels: int = 3, base_channels: int = 64, num_blocks: int = 4):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        layers = []
        current_channels = base_channels
        for i in range(num_blocks):
            out_channels = base_channels * (2 ** min(i, 3))
            stride = 2 if i > 0 else 1
            layers.append(ResidualBlock(current_channels, out_channels, stride=stride))
            current_channels = out_channels

        self.blocks = nn.Sequential(*layers)

        self.feature_dim = current_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        return x


class ResNetBackbone(nn.Module):
    def __init__(self, variant: str = "resnet50", pretrained: bool = True, use_fpn: bool = False):
        super().__init__()
        self.use_fpn = use_fpn

        if not TORCHVISION_AVAILABLE:
            raise ImportError("torchvision is required for ResNet backbone. Install with: pip install torchvision")

        if variant == "resnet50":
            weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            self.backbone = tv_models.resnet50(weights=weights)
            self.feature_dim = 2048
        else:
            raise ValueError(f"Unsupported ResNet variant: {variant}")

        self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])

        if use_fpn:
            self.fpn = FPNStructure(self.feature_dim)

    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, List[torch.Tensor]]:
        features = []
        for i, layer in enumerate(self.backbone):
            x = layer(x)
            if i in [3, 4, 5, 6]:
                features.append(x)

        if self.use_fpn:
            return self.fpn(features)

        return x


class FPNStructure(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_channels // (2 ** (3 - i)), 256, kernel_size=1)
            for i in range(4)
        ])
        self.fpn_convs = nn.ModuleList([
            nn.Conv2d(256, 256, kernel_size=3, padding=1)
            for _ in range(4)
        ])

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        laterals = [lateral_conv(features[i]) for i, lateral_conv in enumerate(self.lateral_convs)]

        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[-2:], mode='nearest'
            )

        outs = [fpn_conv(lateral) for lateral, fpn_conv in zip(laterals, self.fpn_convs)]

        return outs


class VisualEncoder(nn.Module):
    def __init__(
        self,
        encoder_type: str = "resnet50",
        pretrained: bool = True,
        embedding_dim: int = 768,
        freeze_backbone: bool = False,
        freeze_until_layer: Optional[str] = None,
        use_defect_roi: bool = True,
        roi_pool_size: int = 7,
        use_attentive_roi: bool = True,
        roi_output_dim: int = 256,
        dropout: float = 0.1,
        dropout_locations: Optional[List[str]] = None,
        use_batch_norm: bool = True,
        use_spatial_attention: bool = True,
        use_channel_attention: bool = False,
        pool_type: str = "adaptive_avg",
        use_fpn: bool = False,
        num_defect_classes: int = 15,
        use_defect_attention: bool = True,
        defect_attention_heads: int = 4,
        **kwargs
    ):
        super().__init__()

        self.config = {
            "encoder_type": encoder_type,
            "pretrained": pretrained,
            "embedding_dim": embedding_dim,
            "freeze_backbone": freeze_backbone,
            "use_defect_roi": use_defect_roi,
            "roi_pool_size": roi_pool_size,
            "use_attentive_roi": use_attentive_roi,
            "dropout": dropout,
            "pool_type": pool_type,
            "num_defect_classes": num_defect_classes,
            "use_defect_attention": use_defect_attention,
        }

        self.encoder_type = encoder_type
        self.embedding_dim = embedding_dim
        self.feature_dim = 0
        self.dropout_locations = dropout_locations or []

        self.backbone = self._build_backbone(encoder_type, pretrained, use_fpn)

        self._configure_feature_extraction(freeze_backbone, freeze_until_layer)

        self.feature_dim = self._get_feature_dim()

        self.projection = self._build_projection_branch()

        self._build_attention_mechanisms(use_spatial_attention, use_channel_attention)

        if use_defect_roi:
            self.defect_roi_pool = DefectAwareROIPool(
                feature_channels=self.feature_dim,
                roi_pool_size=roi_pool_size,
                num_defect_classes=num_defect_classes
            )

        self.dropout_layer = nn.Dropout(dropout) if dropout > 0 else None

        self.gradient_checkpointing = False

    def _build_backbone(self, encoder_type: str, pretrained: bool, use_fpn: bool):
        if encoder_type == "resnet50":
            if TORCHVISION_AVAILABLE:
                weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
                backbone = tv_models.resnet50(weights=weights)
                self.feature_dim = 2048
                return nn.Sequential(*list(backbone.children())[:-2])
            else:
                logger.warning("torchvision not available, using simple CNN backbone")
                return SimpleCNNBackbone()

        elif encoder_type == "efficientnet":
            return EfficientNetEncoder(pretrained=pretrained, embedding_dim=self.embedding_dim)

        elif encoder_type == "vit":
            return VisionTransformerEncoder(embed_dim=self.embedding_dim)

        elif encoder_type == "simple_cnn":
            return SimpleCNNBackbone()

        else:
            logger.warning(f"Unknown encoder_type: {encoder_type}, using simple CNN")
            return SimpleCNNBackbone()

    def _configure_feature_extraction(self, freeze_backbone: bool, freeze_until_layer: Optional[str]):
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        if freeze_until_layer is not None and hasattr(self.backbone, 'named_parameters'):
            freeze = True
            for name, param in self.backbone.named_parameters():
                if freeze_until_layer in name:
                    freeze = False
                if freeze:
                    param.requires_grad = False

    def _get_feature_dim(self) -> int:
        if self.encoder_type == "resnet50":
            return 2048
        elif self.encoder_type == "efficientnet":
            return 512
        elif self.encoder_type == "vit":
            return self.embedding_dim
        elif self.encoder_type == "simple_cnn":
            return 512
        return 2048

    def _build_projection_branch(self) -> nn.Module:
        return nn.Sequential(
            nn.Linear(self.feature_dim, self.embedding_dim),
            nn.LayerNorm(self.embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.config["dropout"])
        )

    def _build_attention_mechanisms(self, use_spatial: bool, use_channel: bool):
        if use_spatial:
            self.spatial_attention = SpatialAttention(self.feature_dim) if self.feature_dim < 2048 else None
        else:
            self.spatial_attention = None

        if use_channel:
            self.channel_attention = ChannelAttention(self.feature_dim) if self.feature_dim < 2048 else None
        else:
            self.channel_attention = None

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.encoder_type == "resnet50":
            x = self.backbone(x)
        elif self.encoder_type == "efficientnet":
            x = self.backbone(x)
        elif self.encoder_type == "vit":
            x = self.backbone(x)
        elif self.encoder_type == "simple_cnn":
            x = self.backbone(x)
        else:
            x = self.backbone(x)

        return x

    def apply_attention(self, features: torch.Tensor) -> torch.Tensor:
        if self.spatial_attention is not None:
            features = self.spatial_attention(features)
        if self.channel_attention is not None:
            features = self.channel_attention(features)
        return features

    def pool_features(self, features: torch.Tensor, pool_type: Optional[str] = None) -> torch.Tensor:
        pool_type = pool_type or self.config["pool_type"]

        if pool_type == "adaptive_avg":
            pooled = F.adaptive_avg_pool2d(features, output_size=1).flatten(1)
        elif pool_type == "adaptive_max":
            pooled = F.adaptive_max_pool2d(features, output_size=1).flatten(1)
        elif pool_type == "attention":
            pooled = AttentionPool2d(features.size(1), self.embedding_dim)(features).flatten(1)
        elif pool_type == "none":
            b, c, h, w = features.shape
            pooled = features.mean(dim=[2, 3])
        else:
            pooled = F.adaptive_avg_pool2d(features, output_size=1).flatten(1)

        return pooled

    def forward(
        self,
        images: torch.Tensor,
        defect_rois: Optional[torch.Tensor] = None,
        defect_scores: Optional[torch.Tensor] = None,
        return_spatial_features: bool = False,
        apply_attention: bool = True
    ) -> Dict[str, torch.Tensor]:
        features = self.extract_features(images)

        if apply_attention:
            features = self.apply_attention(features)

        pooled = self.pool_features(features)

        projected = self.projection(pooled)

        if 'features' in self.dropout_locations and self.dropout_layer:
            projected = self.dropout_layer(projected)

        defect_logits = None
        if self.config["use_defect_roi"] and defect_rois is not None:
            enhanced_features, defect_logits = self.defect_roi_pool(features, defect_rois, defect_scores)
            projected = enhanced_features

            if 'roi' in self.dropout_locations and self.dropout_layer:
                projected = self.dropout_layer(projected)

        result = {
            "features": projected,
            "raw_features": pooled,
            "spatial_features": features,
        }

        if defect_logits is not None:
            result["defect_logits"] = defect_logits

        return result

    def train(self, mode: bool = True):
        super().train(mode)
        if self.config.get("freeze_backbone", False):
            self.backbone.eval()
        return self

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    def get_embeddings(self, images: torch.Tensor, **kwargs) -> torch.Tensor:
        output = self.forward(images, **kwargs)
        return output["features"]


def create_visual_encoder(**kwargs) -> VisualEncoder:
    return VisualEncoder(**kwargs)


class ImagePreprocessor:
    def __init__(
        self,
        image_size: int = 224,
        mean: List[float] = None,
        std: List[float] = None,
        interpolation: str = "bilinear",
        use_auto_augment: bool = False,
        auto_augment_policy: str = "randaugment"
    ):
        self.image_size = image_size
        self.mean = mean or [0.485, 0.456, 0.406]
        self.std = std or [0.229, 0.224, 0.225]
        self.interpolation = interpolation
        self.use_auto_augment = use_auto_augment
        self.auto_augment_policy = auto_augment_policy

    def preprocess(self, images: torch.Tensor) -> torch.Tensor:
        if images.size(-1) != self.image_size or images.size(-2) != self.image_size:
            images = F.interpolate(
                images,
                size=(self.image_size, self.image_size),
                mode=self.interpolation,
                align_corners=False if self.interpolation == "bilinear" else None
            )

        images = images.float() / 255.0

        mean = torch.tensor(self.mean, device=images.device).view(1, 3, 1, 1)
        std = torch.tensor(self.std, device=images.device).view(1, 3, 1, 1)
        images = (images - mean) / std

        return images

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        return self.preprocess(images)
