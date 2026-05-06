"""
ValueBind: Unified Value Reasoning Space for Multi-Modal Second-Hand Device Valuation.

This is the main model class that integrates all components:
1. Modality-specific encoders (Visual: ResNet-50 with defect-aware ROI, Text: BERT with keyword attention, Numeric: 3-layer MLP)
2. UVRS projection layer: z^(m) = LayerNorm(MLP^(m)(h^(m)))
3. Cross-Modal Reasoning Fusion (CMRF) with confidence-gated attention and centroid-based conflict detection
4. Hierarchical decoder for factor scores, component grades, and price prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, Any, List
from pathlib import Path
import logging

from ..encoders.visual_encoder import VisualEncoder, VisualEncoderConfig
from ..encoders.text_encoder import TextEncoder, TextEncoderConfig
from ..encoders.numeric_encoder import NumericEncoder, NumericEncoderConfig
from ..fusion.uvrs_projection import UVRSProjection, UVRSProjectionConfig
from ..fusion.cmrf import CrossModalReasoningFusion, CMRFConfig
from ..models.decoder import HierarchicalDecoder, DecoderConfig
from ..losses.vfcl import ValueFactorCalibrationLoss, VFCLConfig
from ..losses.total_loss import TotalLoss, TotalLossConfig

logger = logging.getLogger(__name__)


@dataclass
class ValueBindConfig:
    visual_encoder: VisualEncoderConfig = field(default_factory=VisualEncoderConfig)
    text_encoder: TextEncoderConfig = field(default_factory=TextEncoderConfig)
    numeric_encoder: NumericEncoderConfig = field(default_factory=NumericEncoderConfig)
    uvrs: UVRSProjectionConfig = field(default_factory=UVRSProjectionConfig)
    cmrf: CMRFConfig = field(default_factory=CMRFConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    vfcl: VFCLConfig = field(default_factory=VFCLConfig)
    total_loss: TotalLossConfig = field(default_factory=TotalLossConfig)


class ValueBind(nn.Module):
    """
    ValueBind Model: Unified Value Reasoning Space for Multi-Modal Second-Hand Device Valuation.

    The model implements five sequential stages as described in the paper:
    1. Modality Encoding: Encoders produce feature vectors for each modality
    2. UVRS Projection: Value-oriented mappings transform features to UVRS
    3. Cross-Modal Fusion: CMRF produces fused representation with confidence weighting and conflict handling
    4. Hierarchical Decoding: Factor scores, component grades, and final price are generated

    Args:
        config: ValueBindConfig containing all model hyperparameters
    """

    def __init__(self, config: ValueBindConfig):
        super().__init__()
        self.config = config

        self.visual_encoder = VisualEncoder(config.visual_encoder)
        self.text_encoder = TextEncoder(config.text_encoder)
        self.numeric_encoder = NumericEncoder(config.numeric_encoder)

        self.uvrs_projection = UVRSProjection(config.uvrs)

        self.cmrf = CrossModalReasoningFusion(
            config=config.cmrf,
            embedding_dim=config.uvrs.embedding_dim
        )

        self.decoder = HierarchicalDecoder(
            config=config.decoder,
            embedding_dim=config.uvrs.embedding_dim,
            num_factors=config.uvrs.num_factors
        )

        self.vfcl_loss = ValueFactorCalibrationLoss(config.vfcl)
        self.total_loss_fn = TotalLoss(config.total_loss)

        self._init_weights()

    def _init_weights(self):
        """Initialize model weights using Xavier initialization for linear layers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def encode_modalities(
        self,
        images: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        numeric_features: Optional[torch.Tensor] = None,
        return_raw: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Encode all available modalities into feature vectors.

        Args:
            images: Visual input tensor of shape (B, C, H, W)
            input_ids: Text token IDs of shape (B, seq_len)
            attention_mask: Text attention mask of shape (B, seq_len)
            numeric_features: Numeric features of shape (B, num_fields)
            return_raw: Whether to return raw (pre-projection) features

        Returns:
            Dictionary with modality names as keys and features as values
        """
        encoded = {}

        if images is not None:
            visual_output = self.visual_encoder(images)
            encoded["visual"] = visual_output["features"]
            if return_raw:
                encoded["visual_raw"] = visual_output["raw_features"]

        if input_ids is not None:
            text_output = self.text_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            encoded["textual"] = text_output["features"]
            if return_raw:
                encoded["textual_raw"] = text_output["cls_features"]

        if numeric_features is not None:
            numeric_output = self.numeric_encoder(numeric_features)
            encoded["numeric"] = numeric_output["features"]
            if return_raw:
                encoded["numeric_raw"] = numeric_output["raw_features"]

        return encoded

    def project_to_uvrs(
        self,
        encoded_features: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Project encoded modality features into Unified Value Reasoning Space (UVRS).

        Per the paper: z^(m) = LayerNorm(MLP^(m)(h^(m)))

        Args:
            encoded_features: Dictionary of modality feature tensors

        Returns:
            Tuple of (UVRS embeddings dict, factor scores dict)
        """
        uvrs_embeddings, factor_scores = self.uvrs_projection(
            visual_features=encoded_features.get("visual"),
            textual_features=encoded_features.get("textual"),
            numeric_features=encoded_features.get("numeric")
        )
        return uvrs_embeddings, factor_scores

    def fuse_modalities(
        self,
        uvrs_embeddings: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Fuse modality embeddings using Cross-Modal Reasoning Fusion (CMRF).

        CMRF implements:
        - Confidence estimation: conf = sigmoid(w_m^T * z^(m) + b_m)
        - Multi-head cross-attention with 8 heads
        - Centroid-based conflict gate for detecting unreliable modalities

        Args:
            uvrs_embeddings: Dictionary of UVRS embeddings per modality

        Returns:
            Tuple of (fused_embedding, confidences, conflict_scores)
        """
        fused_embedding, confidences, conflict_scores = self.cmrf(uvrs_embeddings)
        return fused_embedding, confidences, conflict_scores

    def decode(
        self,
        fused_embedding: torch.Tensor,
        return_component_grades: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]]]:
        """
        Decode fused representation into factor scores, component grades, and price.

        Per the paper:
        - Factor scores: s_k = w_k^T * z_fuse + b_k
        - Component grades via sparse routing matrix A in {0,1}^{K x C}
        - Price via Huber regression, Grade via Softmax classification

        Args:
            fused_embedding: Fused UVRS embedding
            return_component_grades: Whether to compute component grades

        Returns:
            Tuple of (price_prediction, grade_logits, factor_scores, component_grades)
        """
        decoder_output = self.decoder(fused_embedding)

        price_prediction = decoder_output["price"]
        grade_logits = decoder_output["grade_probs"]
        factor_scores = decoder_output["factor_probs"]
        component_grades = decoder_output.get("component_grades") if return_component_grades else None

        return price_prediction, grade_logits, factor_scores, component_grades

    def forward(
        self,
        images: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        numeric_features: Optional[torch.Tensor] = None,
        target_factors: Optional[torch.Tensor] = None,
        price_targets: Optional[torch.Tensor] = None,
        grade_targets: Optional[torch.Tensor] = None,
        return_losses: bool = True,
        return_component_grades: bool = True
    ) -> Dict[str, Any]:
        """
        Forward pass through the complete ValueBind model.

        Args:
            images: Visual input tensor
            input_ids: Text token IDs
            attention_mask: Text attention mask
            numeric_features: Numeric feature tensor
            target_factors: Ground-truth factor scores for VFCL loss (shape: B x num_factors)
            price_targets: Ground-truth prices for regression (shape: B)
            grade_targets: Ground-truth grades for classification (shape: B)
            return_losses: Whether to compute and return losses
            return_component_grades: Whether to compute component grades

        Returns:
            Dictionary containing:
            - price_prediction: Predicted prices
            - grade_logits: Grade classification logits
            - factor_scores: Interpretable factor scores
            - component_grades: Per-component grades
            - confidences: Modality confidence weights
            - conflict_scores: Cross-modal conflict scores
            - uvrs_embeddings: UVRS embeddings for each modality
            - loss: Total loss (if return_losses=True)
            - loss_components: Breakdown of loss components
        """
        encoded = self.encode_modalities(
            images=images,
            input_ids=input_ids,
            attention_mask=attention_mask,
            numeric_features=numeric_features,
            return_raw=True
        )

        uvrs_embeddings, factor_scores = self.project_to_uvrs(encoded)

        fused_embedding, confidences, conflict_scores = self.fuse_modalities(uvrs_embeddings)

        price_prediction, grade_logits, decoded_factor_scores, component_grades = self.decode(
            fused_embedding,
            return_component_grades=return_component_grades
        )

        output = {
            "price_prediction": price_prediction,
            "grade_logits": grade_logits,
            "factor_scores": decoded_factor_scores,
            "component_grades": component_grades,
            "confidences": confidences,
            "conflict_scores": conflict_scores,
            "uvrs_embeddings": uvrs_embeddings
        }

        if return_losses and price_targets is not None:
            vfcl_loss_value, vfcl_metrics = self.vfcl_loss(
                uvrs_embeddings=uvrs_embeddings,
                target_factors=target_factors
            )

            total_loss, loss_components = self.total_loss_fn(
                predictions=price_prediction,
                targets=price_targets,
                grade_logits=grade_logits,
                grade_targets=grade_targets,
                conflict_scores=conflict_scores,
                vfcl_loss_value=vfcl_loss_value
            )

            output["loss"] = total_loss
            output["loss_components"] = loss_components
            output["vfcl_metrics"] = vfcl_metrics

        return output

    def predict(
        self,
        images: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        numeric_features: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        """
        Inference mode prediction without loss computation.

        Args:
            images: Visual input tensor
            input_ids: Text token IDs
            attention_mask: Text attention mask
            numeric_features: Numeric feature tensor

        Returns:
            Dictionary containing predictions and interpretability outputs
        """
        with torch.no_grad():
            output = self.forward(
                images=images,
                input_ids=input_ids,
                attention_mask=attention_mask,
                numeric_features=numeric_features,
                return_losses=False,
                return_component_grades=True
            )

        return {
            "price_prediction": output["price_prediction"],
            "factor_scores": output["factor_scores"],
            "component_grades": output["component_grades"],
            "confidences": output["confidences"],
            "grade_prediction": output["grade_logits"].argmax(dim=-1) if output["grade_logits"] is not None else None
        }

    def get_num_parameters(self, trainable_only: bool = True) -> int:
        """Count model parameters."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def get_model_size_mb(self) -> float:
        """Get model size in megabytes."""
        param_size = sum(p.numel() * p.element_size() for p in self.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in self.buffers())
        return (param_size + buffer_size) / (1024 ** 2)

    def freeze_encoders(self, freeze_visual: bool = True, freeze_text: bool = True, freeze_numeric: bool = True):
        """Freeze encoder parameters for transfer learning."""
        if freeze_visual:
            for param in self.visual_encoder.parameters():
                param.requires_grad = False

        if freeze_text:
            for param in self.text_encoder.parameters():
                param.requires_grad = False

        if freeze_numeric:
            for param in self.numeric_encoder.parameters():
                param.requires_grad = False

    def unfreeze_all(self):
        """Unfreeze all parameters."""
        for param in self.parameters():
            param.requires_grad = True


def create_valuebind(config: Optional[ValueBindConfig] = None) -> ValueBind:
    """
    Factory function to create a ValueBind model.

    Args:
        config: Optional ValueBindConfig. If None, uses default configuration.

    Returns:
        Initialized ValueBind model
    """
    if config is None:
        config = ValueBindConfig()
    return ValueBind(config)


def get_default_config() -> ValueBindConfig:
    """
    Get default ValueBind configuration matching the paper's specifications.

    Returns:
        ValueBindConfig with paper-recommended hyperparameters
    """
    return ValueBindConfig(
        visual_encoder=VisualEncoderConfig(
            encoder_type="resnet50",
            pretrained=True,
            embedding_dim=768,
            freeze_backbone=False
        ),
        text_encoder=TextEncoderConfig(
            encoder_type="bert",
            pretrained_model="bert-base-uncased",
            embedding_dim=768,
            max_length=128,
            freeze_backbone=False
        ),
        numeric_encoder=NumericEncoderConfig(
            input_dim=22,
            hidden_dims=[256, 128, 256],
            dropout=0.2
        ),
        uvrs=UVRSProjectionConfig(
            embedding_dim=256,
            num_factors=3,
            factor_names=["cosmetic", "functional", "authenticity"],
            use_layer_norm=True,
            factor_probe_dim=64
        ),
        cmrf=CMRFConfig(
            num_heads=8,
            attention_dropout=0.1,
            conflict_threshold=0.5,
            conflict_lambda=0.1,
            use_confidence_gating=True,
            use_conflict_detection=True,
            num_fusion_layers=2,
            use_modality_embedding=True,
            use_adaptive_fusion=True,
            use_hierarchical_fusion=True,
            use_graph_reasoning=False,
            fusion_temperature=1.0
        ),
        decoder=DecoderConfig(
            num_layers=3,
            hidden_dim=512,
            dropout=0.1,
            num_components=5,
            component_names=["screen", "battery", "body", "camera", "ports"]
        ),
        vfcl=VFCLConfig(
            num_factors=3,
            factor_names=["cosmetic", "functional", "authenticity"],
            use_contrastive=True,
            use_monotonicity=True,
            use_cross_modal=True,
            contrastive_temperature=0.1,
            monotonicity_margin=0.1
        ),
        total_loss=TotalLossConfig(
            regression_loss_type="huber",
            lambda_regression=1.0,
            lambda_grade=0.5,
            lambda_vfcl=0.1,
            lambda_conflict=0.05,
            huber_delta=1.0
        )
    )


def load_pretrained_checkpoint(
    checkpoint_path: str,
    device: Optional[torch.device] = None,
    strict: bool = True
) -> Tuple[ValueBind, Dict[str, Any]]:
    """
    Load a pretrained ValueBind checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        device: Target device for loading
        strict: Whether to strictly enforce key matching

    Returns:
        Tuple of (loaded model, checkpoint metadata)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected dict checkpoint, got {type(checkpoint)}")

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        config = checkpoint.get("config") or get_default_config()
        metadata = {
            "epoch": checkpoint.get("epoch", None),
            "best_metric": checkpoint.get("best_metric", None),
            "optimizer_state_dict": checkpoint.get("optimizer_state_dict", None),
        }
    else:
        tensor_values = {k: v for k, v in checkpoint.items() if isinstance(v, torch.Tensor)}
        if len(tensor_values) == len(checkpoint) and len(checkpoint) > 0:
            state_dict = checkpoint
            config = get_default_config()
            metadata = {"epoch": None, "best_metric": None, "optimizer_state_dict": None}
        else:
            raise ValueError(
                "Checkpoint must contain 'model_state_dict' or be a flat state_dict of tensors."
            )

    model = ValueBind(config)
    model.load_state_dict(state_dict, strict=strict)
    model.to(device)

    return model, metadata
