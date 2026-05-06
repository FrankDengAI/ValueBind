"""
Comprehensive configuration management system for ValueBind.
Provides dataclass-based configuration with validation, serialization, and default values.
"""

import json
import os
import copy
from dataclasses import dataclass, field, asdict, fields
from typing import List, Optional, Dict, Any, Union, TypeVar, Callable
from pathlib import Path
from enum import Enum
import logging

logger = logging.getLogger(__name__)

T = TypeVar('T')


class Modalities(Enum):
    VISUAL = "visual"
    TEXTUAL = "textual"
    NUMERIC = "numeric"
    ALL = "all"


class LossType(Enum):
    HUBER = "huber"
    MSE = "mse"
    MAE = "mae"
    SMOOTH_L1 = "smooth_l1"
    QUANTILE = "quantile"


class ActivationType(Enum):
    RELU = "relu"
    GELU = "gelu"
    SILU = "silu"
    MISH = "mish"
    TANH = "tanh"
    SIGMOID = "sigmoid"
    LEAKY_RELU = "leaky_relu"


class NormalizationType(Enum):
    BATCH_NORM = "batch_norm"
    LAYER_NORM = "layer_norm"
    INSTANCE_NORM = "instance_norm"
    GROUP_NORM = "group_norm"
    NONE = "none"


class OptimizerType(Enum):
    ADAM = "adam"
    ADAMW = "adamw"
    SGD = "sgd"
    RMSPROP = "rmsprop"
    ADAFACTOR = "adafactor"


class SchedulerType(Enum):
    COSINE = "cosine"
    LINEAR = "linear"
    STEP = "step"
    EXPONENTIAL = "exponential"
    POLYNOMIAL = "polynomial"
    REDUCE_ON_PLATEAU = "reduce_on_plateau"
    WARMUP_COSINE = "warmup_cosine"


class AttentionMechanism(Enum):
    MULTI_HEAD = "multi_head"
    CROSS_ATTENTION = "cross_attention"
    SELF_ATTENTION = "self_attention"
    Additive = "additive"
    Multiplicative = "multiplicative"


@dataclass
class VisualEncoderConfig:
    encoder_type: str = "resnet50"
    pretrained: bool = True
    pretrained_model_name: str = "resnet50"
    embedding_dim: int = 768
    freeze_backbone: bool = False
    freeze_until_layer: Optional[str] = None
    use_defect_roi: bool = True
    roi_pool_size: int = 7
    use_attentive_roi: bool = True
    roi_output_dim: int = 256
    dropout: float = 0.1
    dropout_locations: List[str] = field(default_factory=lambda: ["features", "roi"])
    use_batch_norm: bool = True
    activation: ActivationType = ActivationType.RELU
    norm_type: NormalizationType = NormalizationType.BATCH_NORM
    num_groups: int = 32
    use_spatial_attention: bool = True
    use_channel_attention: bool = False
    pool_type: str = "adaptive_avg"
    feature_extract_mode: bool = False
    output_stride: int = 32
    use_fpn: bool = False
    fpn_channels: List[int] = field(default_factory=lambda: [256, 512, 1024, 2048])
    num_mask_proposals: int = 100
    min_box_size: int = 10
    max_boxes: int = 50
    defect_classifier_hidden_dim: int = 128
    num_defect_classes: int = 15
    use_defect_attention: bool = True
    defect_attention_heads: int = 4
    roi_align_resolution: int = 14
    use_cascade_roi: bool = False
    cascade_stages: int = 3
    use_deformable_conv: bool = False
    transformer_encoded_dim: int = 512
    use_token_learner: bool = False
    num_tokens: int = 32
    augment_training: bool = True
    random_erase_prob: float = 0.0
    random_erase_mode: str = "pixel"
    color_jitter_strength: float = 0.3
    auto_augment_policy: Optional[str] = "randaugment"
    interpolation_mode: str = "bilinear"
    use_mixup: bool = False
    mixup_alpha: float = 0.2
    use_cutmix: bool = False
    cutmix_alpha: float = 1.0
    use_mosaic: bool = False
    mosaic_prob: float = 0.5
    gridmask_prob: float = 0.0
    channel_dropout_prob: float = 0.0
    use_progressive_resizing: bool = False
    initial_input_size: int = 128
    final_input_size: int = 384
    resizing_epochs: int = 10
    normalize_mean: List[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    normalize_std: List[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])

    def validate(self) -> bool:
        if self.embedding_dim <= 0:
            logger.error("embedding_dim must be positive")
            return False
        if not 0 <= self.dropout < 1:
            logger.error("dropout must be in [0, 1)")
            return False
        if self.roi_pool_size <= 0:
            logger.error("roi_pool_size must be positive")
            return False
        if self.num_defect_classes <= 0:
            logger.error("num_defect_classes must be positive")
            return False
        return True


@dataclass
class TextEncoderConfig:
    encoder_type: str = "bert"
    pretrained_model: str = "bert-base-uncased"
    embedding_dim: int = 768
    max_length: int = 256
    freeze_backbone: bool = False
    freeze_until_layer: Optional[int] = None
    use_keyword_attention: bool = True
    keyword_vocab_size: int = 100
    keyword_embedding_dim: int = 64
    dropout: float = 0.1
    attention_dropout: float = 0.1
    hidden_dropout: float = 0.1
    num_hidden_layers: int = 6
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    hidden_act: ActivationType = ActivationType.GELU
    use_pooler: bool = True
    pooler_type: str = "cls"
    use_next_sentence: bool = False
    use_segment_embeddings: bool = True
    use_position_embeddings: bool = True
    max_position_embeddings: int = 512
    use_type_embeddings: bool = True
    pad_token_id: int = 0
    unk_token_id: int = 100
    sep_token_id: int = 102
    cls_token_id: int = 101
    mask_token_id: int = 103
    vocab_size: int = 30522
    use_flash_attention: bool = False
    use_dynamic_padding: bool = True
    attention_mode: str = "full"
    gradient_checkpointing: bool = False
    use_reentrant_checkpoint: bool = True
    exportable_onnx: bool = False
    trft_int8_quantization: bool = False
    use_fast_tokenizer: bool = True
    tokenizer_backend: str = "rust"
    use_natural_language_reasoning: bool = True
    reasoning_hidden_dim: int = 256
    num_reasoning_heads: int = 8
    use_memory_attention: bool = False
    memory_size: int = 128
    keyword_extractor_type: str = "tfidf"
    num_keyword_candidates: int = 50
    price_relevant_keywords: List[str] = field(default_factory=lambda=[
        "cracked", "scratched", "damaged", "broken", "original", "replaced",
        "genuine", "authentic", "battery", "screen", "body", "camera",
        "excellent", "good", "fair", "poor", "mint", "scratch", "dent", "wear"
    ])
    keyword_attention_mechanism: AttentionMechanism = AttentionMechanism.MULTI_HEAD
    use_keyword_relative_position: bool = False
    use_adaptive_keyword_pooling: bool = True
    keyword_pooling_temperature: float = 0.1
    use_cross_attention_keyword: bool = True
    keyword_attention_temperature: float = 1.0
    augmentation_prob: float = 0.0
    synonym_replacement_prob: float = 0.0
    random_insertion_prob: float = 0.0
    random_swap_prob: float = 0.0
    random_delete_prob: float = 0.0
    use_back_translation: bool = False
    back_translation_prob: float = 0.0

    def validate(self) -> bool:
        if self.embedding_dim <= 0:
            logger.error("embedding_dim must be positive")
            return False
        if not 0 <= self.dropout < 1:
            logger.error("dropout must be in [0, 1)")
            return False
        if self.max_length <= 0:
            logger.error("max_length must be positive")
            return False
        if self.num_hidden_layers <= 0:
            logger.error("num_hidden_layers must be positive")
            return False
        return True


@dataclass
class NumericEncoderConfig:
    input_dim: int = 22
    hidden_dims: List[int] = field(default_factory=lambda: [256, 128, 256])
    embedding_dim: int = 256
    use_batch_norm: bool = True
    norm_momentum: float = 0.1
    dropout: float = 0.1
    activation: ActivationType = ActivationType.RELU
    use_residual_connections: bool = True
    pre_norm: bool = False
    post_norm: bool = True
    use_skip_connections: bool = True
    initialization_method: str = "xavier_uniform"
    bias_init: Optional[List[float]] = None
    use_gated_linear_units: bool = False
    glu_num_layers: int = 1
    use_swish: bool = False
    use_mish: bool = False
    hidden_dim_strategy: str = "progressive"
    expansion_factor: float = 4.0
    compression_ratio: float = 0.5
    use_se_blocks: bool = True
    se_reduction_ratio: int = 16
    se_activations: bool = True
    use_skip_layer_norm: bool = False
    use_weighted_skip: bool = False
    num_experts: int = 1
    use_moe: bool = False
    moe_capacity_factor: float = 1.25
    moe_noise_alpha: float = 0.1
    use_structured_dropout: bool = False
    dropout_in_mlp: float = 0.0
    use_adaptive_computation_time: bool = False
    act_limit: int = 10
    use_progressive_layer_freezing: bool = False
    freeze_until_layer: int = 0
    use_ln_in_mlp: bool = False
    ln_eps: float = 1e-5
    use_mixed_precision: bool = False
    num_numeric_fields: int = 22
    field_names: List[str] = field(default_factory=lambda=[
        "battery_health", "battery_cycles", "screen_size", "storage_capacity",
        "ram_size", "processor_speed", "camera_megapixels", "num_cameras",
        "warranty_days", "num_previous_owners", "repair_count", "original_price",
        "release_date_timestamp", "water_damage_indicator", "activation_lock_status",
        "imei_verified", "serial_verified", "零件更换计数", "外壳磨损程度",
        "屏幕坏点数量", "扬声器状态", "充电端口状态"
    ])
    missing_value_strategy: str = "mean_imputation"
    use_missing_indicator: bool = True
    missing_indicator_mode: str = "binary"
    normalization_method: str = "standardize"
    quantile_transform: bool = False
    quantile_num_bins: int = 1000
    use_power_transform: bool = False
    power_transform_method: str = "yeo-johnson"
    outlier_clipping: bool = True
    outlier_lower_quantile: float = 0.01
    outlier_upper_quantile: float = 0.99
    use_target_encoding: bool = False
    target_encoding_smoothing: float = 10.0
    use_feature_interactions: bool = True
    interaction_max_degree: int = 2
    use_polynomial_features: bool = False
    polynomial_degree: int = 2
    use_feature_selection: bool = False
    feature_selection_method: str = "mutual_info"
    num_selected_features: Optional[int] = None
    augmentation_prob: float = 0.0
    noise_std: float = 0.01
    use_conditional_random_noise: bool = False

    def validate(self) -> bool:
        if self.input_dim <= 0:
            logger.error("input_dim must be positive")
            return False
        if len(self.hidden_dims) == 0:
            logger.error("hidden_dims cannot be empty")
            return False
        if self.hidden_dims[-1] != self.embedding_dim:
            logger.warning(f"Last hidden_dim {self.hidden_dims[-1]} != embedding_dim {self.embedding_dim}")
        if not all(d > 0 for d in self.hidden_dims):
            logger.error("All hidden_dims must be positive")
            return False
        return True


@dataclass
class UVRSConfig:
    embedding_dim: int = 256
    num_factors: int = 3
    factor_names: List[str] = field(default_factory=lambda: ["cosmetic", "functional", "authenticity"])
    mlp_hidden_dim: int = 512
    num_mlp_layers: int = 2
    dropout: float = 0.1
    use_layer_norm: bool = True
    layer_norm_eps: float = 1e-5
    activation: ActivationType = ActivationType.GELU
    use_residual_projection: bool = True
    modality_projection_type: str = "shared_mlp"
    use_modality_specific_ln: bool = True
    use_gendered_modality_tokens: bool = False
    modality_token_dim: int = 64
    factor_separability_loss_weight: float = 0.1
    cross_modal_coherence_loss_weight: float = 0.1
    dropout_robustness_loss_weight: float = 0.05
    use_orthogonal_modality_projections: bool = False
    orthogonal_penalty_weight: float = 0.01
    use_factor decomposition: bool = True
    factor decomposition_reg: float = 0.01
    use_sparse_factor: bool = False
    sparsity_reg: float = 0.001
    use_factor_attention: bool = True
    factor_attention_heads: int = 4
    use_factor_gate: bool = True
    factor_gate_type: str = "sigmoid"
    use_factor_residual: bool = True
    use_adaptive_factor_weighting: bool = False
    factor_adaptation_temperature: float = 1.0
    projection_normalization: str = "l2"
    projection_init_method: str = "xavier"
    use_skip_projection: bool = True
    projection_bias: bool = True
    use_weighted_fusion: bool = False
    fusion_weights_trainable: bool = True
    initial_fusion_weights: Optional[List[float]] = None

    def validate(self) -> bool:
        if self.embedding_dim <= 0:
            logger.error("embedding_dim must be positive")
            return False
        if self.num_factors <= 0:
            logger.error("num_factors must be positive")
            return False
        if len(self.factor_names) != self.num_factors:
            logger.warning(f"factor_names length {len(self.factor_names)} != num_factors {self.num_factors}")
        if self.mlp_hidden_dim <= 0:
            logger.error("mlp_hidden_dim must be positive")
            return False
        return True


@dataclass
class CMRFConfig:
    num_heads: int = 8
    key_dim: int = 64
    value_dim: int = 64
    attention_dropout: float = 0.1
    conflict_threshold: float = 0.5
    conflict_lambda: float = 0.1
    conflict_detection_method: str = "centroid"
    use_confidence_gating: bool = True
    confidence_estimation_method: str = "learned_linear"
    confidence_temperature: float = 1.0
    use_dynamic_confidence: bool = False
    confidence_update_rate: float = 0.1
    attention_mechanism: AttentionMechanism = AttentionMechanism.MULTI_HEAD
    attention_scale: float = 1.0
    attention_temperature: float = 1.0
    use_flash_attention: bool = False
    flash_attention_threshold: int = 1024
    use_linear_attention: bool = False
    linear_attention_type: str = "performer"
    performer_kernel_type: str = "relu"
    performer_num_random_features: int = 256
    use_full_attention: bool = True
    attention_mask_type: str = "causal"
    use_relative_position_bias: bool = False
    relative_bias_num_buckets: int = 32
    relative_bias_max_distance: int = 128
    use_cross_attention: bool = True
    cross_attention_mode: str = "encoder-decoder"
    use_self_attention: bool = True
    self_attention_mode: str = "pre-LN"
    use_pre_norm: bool = True
    use_post_norm: bool = False
    layer_norm_eps: float = 1e-5
    use_gated_attention: bool = True
    gate_type: str = "sigmoid"
    use_memory_bank: bool = False
    memory_bank_size: int = 1000
    memory_bank_update_strategy: str = "ema"
    memory_bank_momentum: float = 0.99
    use_cross_modal_attention: bool = True
    cross_modal_attention_temp: float = 1.0
    use_modality_specific_keys: bool = False
    use_modality_specific_values: bool = False
    use_concatenated_qkv: bool = False
    attention_output_proj: bool = True
    output_proj_dim: Optional[int] = None
    use_linear_output_proj: bool = True
    conflict_estimation_layers: int = 2
    conflict_hidden_dim: int = 128
    use_conflict_attention: bool = False
    conflict_attention_temp: float = 1.0
    use_conflict_gate_residual: bool = True
    centroid_computation_method: str = "mean"
    use_weighted_centroid: bool = True
    centroid_weights: Optional[List[float]] = None
    distance_metric: str = "euclidean"
    useMahalanobis_distance: bool = False
    covariance_matrix_ema: float = 0.99
    use_confidence_threshold: bool = True
    confidence_threshold_value: float = 0.3
    use_adaptive_conflict_threshold: bool = False
    conflict_window_size: int = 5
    use_temporal_conflict_tracking: bool = False
    conflict_decay_rate: float = 0.95
    regularization_strength: float = 0.01

    def validate(self) -> bool:
        if self.num_heads <= 0:
            logger.error("num_heads must be positive")
            return False
        if self.key_dim <= 0 or self.value_dim <= 0:
            logger.error("key_dim and value_dim must be positive")
            return False
        if not 0 <= self.attention_dropout < 1:
            logger.error("attention_dropout must be in [0, 1)")
            return False
        if self.conflict_threshold < 0:
            logger.error("conflict_threshold must be non-negative")
            return False
        return True


@dataclass
class DecoderConfig:
    num_components: int = 5
    component_names: List[str] = field(default_factory=lambda: ["screen", "battery", "body", "camera", "ports"])
    use_hierarchical_routing: bool = True
    routing_sparsity: float = 0.3
    routing_temperature: float = 1.0
    routing_hard: bool = False
    num_grades: int = 5
    grade_names: List[str] = field(default_factory=lambda: ["critical", "poor", "fair", "good", "excellent"])
    use_factor_routing: bool = True
    factor_component_matrix: Optional[List[List[float]] = None
    use_component_interactions: bool = True
    component_interaction_dim: int = 64
    use_structured_output: bool = True
    output_constraint_type: str = "monotonic"
    use_auxiliary_losses: bool = True
    auxiliary_loss_weight: float = 0.2
    price_min: float = 0.0
    price_max: float = 5000.0
    price_clip_enabled: bool = True
    use_relative_price_output: bool = False
    price_transform: str = "log"
    use_huber_loss: bool = True
    huber_delta: float = 1.0
    use_quantile_regression: bool = False
    quantile_levels: List[float] = field(default_factory=lambda: [0.25, 0.5, 0.75])
    use_mixture_density_network: bool = False
    mdn_num_components: int = 5
    use_aleatoric_uncertainty: bool = False
    use_epistemic_uncertainty: bool = False
    mc_dropout_samples: int = 10
    use_dropout_uncertainty: bool = False
    use_deep_ensemble: bool = False
    ensemble_size: int = 5
    use_grade_auxiliary: bool = True
    grade_loss_weight: float = 0.3
    grade_temperature: float = 1.0
    use_soft_grades: bool = True
    use_hard_grades: bool = False
    use_explainability_output: bool = True
    explanation_template_type: str = "structured"
    max_explanation_length: int = 256
    use_counterfactual_explanations: bool = False
    counterfactual_threshold: float = 0.1
    decoder_type: str = "hierarchical"
    use_graph_decoder: bool = False
    graph_num_layers: int = 3
    graph_hidden_dim: int = 128
    use_sequence_decoder: bool = False
    sequence_decoder_type: str = "lstm"
    sequence_num_layers: int = 2
    use_attention_decoder: bool = False
    attention_dim: int = 256

    def validate(self) -> bool:
        if self.num_components <= 0:
            logger.error("num_components must be positive")
            return False
        if self.num_grades <= 0:
            logger.error("num_grades must be positive")
            return False
        if not 0 <= self.routing_sparsity < 1:
            logger.error("routing_sparsity must be in [0, 1)")
            return False
        return True


@dataclass
class VFCLConfig:
    num_factors: int = 3
    factor_names: List[str] = field(default_factory=lambda: ["cosmetic", "functional", "authenticity"])
    factor_embed_dim: int = 64
    use_contrastive: bool = False
    contrastive_temperature: float = 0.1
    contrastive_margin: float = 0.5
    contrastive_num_negatives: int = 16
    use_supervised_contrastive: bool = True
    contrastive_hard_negatives: bool = False
    use_intra_factor_contrastive: bool = True
    use_inter_factor_contrastive: bool = False
    factor_alignment_weight: float = 0.1
    use_factor_separability_loss: bool = True
    separability_margin: float = 1.0
    use_cross_modal_factor_alignment: bool = True
    cross_modal_alignment_weight: float = 0.1
    use_monotonicity_constraint: bool = True
    monotonicity_penalty_weight: float = 0.05
    use_factor_sparsity: bool = False
    factor_sparsity_weight: float = 0.01
    use_factor_orthogonality: bool = False
    orthogonality_weight: float = 0.01
    use_factor_calibration: bool = True
    calibration_method: str = "isotonic"
    calibration_bins: int = 10
    use_weak_supervision: bool = True
    weak_supervision_weight: float = 0.3
    use_expert_annotations: bool = True
    expert_annotation_weight: float = 0.5
    use_factor_decomposition: bool = True
    decomposition_rank: int = 16
    use_non_negative_constraints: bool = True
    use_lipschitz_constraints: bool = False
    lipschitz_constant: float = 1.0
    factor_loss_normalization: str = "batch"
    use_adaptive_weights: bool = False
    factor_loss_aggregation: str = "mean"
    use_factor_attention_weighting: bool = True
    factor_attention_temp: float = 1.0
    use_modality_specific_factors: bool = False
    factor_consistency_weight: float = 0.1

    def validate(self) -> bool:
        if self.num_factors <= 0:
            logger.error("num_factors must be positive")
            return False
        if len(self.factor_names) != self.num_factors:
            logger.warning(f"factor_names length {len(self.factor_names)} != num_factors {self.num_factors}")
        if self.contrastive_temperature <= 0:
            logger.error("contrastive_temperature must be positive")
            return False
        return True


@dataclass
class TotalLossConfig:
    lambda_huber: float = 1.0
    lambda_ce: float = 0.5
    lambda_vfcl: float = 0.1
    lambda_conf: float = 0.05
    lambda_factor: float = 0.05
    lambda_reg: float = 0.01
    huber_delta: float = 1.0
    use_adaptive_weights: bool = False
    adaptive_weight_method: str = "uncertainty"
    use_gradient_balancing: bool = False
    gradient_accumulation_steps: int = 1
    use_mixed_loss: bool = False
    loss_mixture_components: int = 3
    focal_loss_gamma: float = 2.0
    focal_loss_alpha: float = 0.25
    use_label_smoothing: bool = False
    label_smoothing_eps: float = 0.1
    use_class_weights: bool = False
    class_weights: Optional[List[float]] = None
    use_perceptual_loss: bool = False
    perceptual_loss_weight: float = 0.1
    use_contrastive_divergence_loss: bool = False
    contrastive_divergence_weight: float = 0.1
    use_energy_based_loss: bool = False
    energy_loss_weight: float = 0.1
    use_distributional_loss: bool = False
    distributional_loss_type: str = "kl_divergence"
    distributional_loss_weight: float = 0.1
    use_regularization: bool = True
    regularization_type: str = "l2"
    regularization_strength: float = 0.01
    use_spectral_regularization: bool = False
    spectral_norm_power_iterations: int = 1
    use_gradient_penalty: bool = False
    gradient_penalty_weight: float = 10.0
    gradient_penalty_center: float = 1.0
    use_consistency_loss: bool = False
    consistency_loss_weight: float = 0.1
    consistency_augmentation_types: List[str] = field(default_factory=lambda=["noise", "dropout"])
    use_orthogonality_penalty: bool = False
    orthogonality_penalty_weight: float = 0.01
    use_diversity_loss: bool = False
    diversity_loss_weight: float = 0.01
    use_exclusivity_loss: bool = False
    exclusivity_loss_weight: float = 0.01
    use_mutual_information_loss: bool = False
    mutual_info_weight: float = 0.1
    mutual_info_estimate_method: str = "noise_contrastive"

    def validate(self) -> bool:
        if self.lambda_huber < 0:
            logger.error("lambda_huber must be non-negative")
            return False
        if self.lambda_ce < 0:
            logger.error("lambda_ce must be non-negative")
            return False
        if self.lambda_vfcl < 0:
            logger.error("lambda_vfcl must be non-negative")
            return False
        if self.lambda_conf < 0:
            logger.error("lambda_conf must be non-negative")
            return False
        if self.huber_delta <= 0:
            logger.error("huber_delta must be positive")
            return False
        return True


@dataclass
class TrainingConfig:
    learning_rate: float = 3e-4
    learning_rate_min: float = 1e-6
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    gradient_clip_val: float = 1.0
    gradient_clip_type: str = "norm"
    use_gradient_accumulation: bool = False
    accumulation_steps: int = 4
    use_mixed_precision: bool = True
    mixed_precision_dtype: str = "float16"
    use_bf16: bool = False
    warmup_steps: int = 1000
    warmup_type: str = "linear"
    warmup_ratio: float = 0.1
    num_epochs: int = 50
    batch_size: int = 256
    eval_batch_size: int = 512
    num_workers: int = 4
    prefetch_factor: int = 2
    persistent_workers: bool = True
    pin_memory: bool = True
    use_data_parallel: bool = True
    ddp_backend: str = "nccl"
    find_unused_parameters: bool = False
    log_every_n_steps: int = 50
    eval_every_n_epochs: int = 1
    save_every_n_epochs: int = 5
    save_top_k: int = 3
    save_last: bool = True
    save_weights_only: bool = False
    monitor_metric: str = "val_loss"
    monitor_mode: str = "min"
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.0001
    early_stopping_mode: str = "min"
    use_ema: bool = True
    ema_decay_rate: float = 0.9999
    ema_power: float = 0.75
    ema_update_after_step: int = 0
    use_lookahead_optimizer: bool = False
    lookahead_k: int = 6
    lookahead_alpha: float = 0.5
    use_shampoo_optimizer: bool = False
    shampoo_preconditioner_size: int = 128
    use_lion_optimizer: bool = False
    scheduler_type: SchedulerType = SchedulerType.COSINE
    scheduler_warmup_type: str = "linear"
    cosine_T_max: int = 50
    cosine_eta_min: float = 1e-6
    step_lr_steps: List[int] = field(default_factory=list)
    step_lr_gamma: float = 0.1
    exponential_lr_gamma: float = 0.95
    polynomial_lr_power: float = 1.0
    plateau_lr_factor: float = 0.1
    plateau_lr_patience: int = 5
    plateau_lr_threshold: float = 0.0001
    plateau_lr_mode: str = "min"
    use_cosine_restarts: bool = False
    cosine_restarts_T_0: int = 10
    cosine_restarts_T_mult: int = 2
    use_inverse_square_root_schedule: bool = False
    use_linear_schedule_with_warmup: bool = True
    use_sqrt_decay: bool = False
    optimizer_type: OptimizerType = OptimizerType.ADAMW
    sgd_momentum: float = 0.9
    sgd_nesterov: bool = True
    rmsprop_alpha: float = 0.99
    rmsprop_momentum: float = 0.0
    rmsprop_centered: bool = False
    use_memory_efficient_optimizer: bool = False
    checkpoint_dir: str = "./checkpoints"
    experiment_name: str = "valuebind_experiment"
    seed: int = 42
    deterministic: bool = True
    benchmark: bool = False
    use_reproducibility_mode: bool = True
    training_precision: int = 32
    use_compile: bool = False
    compile_mode: str = "default"
    compile_fullgraph: bool = False
    compile_dynamic: bool = False
    use_activation_checkpointing: bool = False
    activation_checkpointing_chunks: int = 1
    use_gradient_checkpointing: bool = False
    max_grad_norm: float = 1.0
    use_progressive_training: bool = False
    progressive_training_config: Optional[Dict[str, Any]] = None
    use_knowledge_distillation: bool = False
    teacher_model_path: Optional[str] = None
    distillation_alpha: float = 0.5
    distillation_temperature: float = 2.0
    use_self_distillation: bool = False
    self_distillation_layers: List[int] = field(default_factory=list)
    use_rdrop: bool = False
    rdrop_alpha: float = 0.5
    rdrop_num_augmentations: int = 2
    use_mixup_cutmix_training: bool = False
    mixup_alpha: float = 0.2
    cutmix_alpha: float = 1.0
    cutmix_minmax: Optional[List[float]] = None
    mixup_prob: float = 0.5
    cutmix_prob: float = 0.5
    switch_prob: float = 0.5
    label_smoothing_eps: float = 0.0
    use_adversarial_training: bool = False
    adversarial_epsilon: float = 0.01
    adversarial_step_size: float = 0.01
    adversarial_num_steps: int = 1
    adversarial_loss_weight: float = 1.0
    use_fast_gradient_method: bool = True
    use_projected_gradient_descent: bool = False
    resume_from_checkpoint: Optional[str] = None
    resume_training_state_only: bool = False

    def validate(self) -> bool:
        if self.learning_rate <= 0:
            logger.error("learning_rate must be positive")
            return False
        if self.num_epochs <= 0:
            logger.error("num_epochs must be positive")
            return False
        if self.batch_size <= 0:
            logger.error("batch_size must be positive")
            return False
        if self.warmup_steps < 0:
            logger.error("warmup_steps must be non-negative")
            return False
        if self.gradient_clip_val <= 0:
            logger.error("gradient_clip_val must be positive")
            return False
        return True


@dataclass
class DataConfig:
    data_dir: str = "./data"
    train_csv: str = "train.csv"
    val_csv: str = "val.csv"
    test_csv: str = "test.csv"
    num_workers: int = 4
    prefetch_factor: int = 2
    persistent_workers: bool = True
    pin_memory: bool = True
    image_dir: str = "images"
    text_dir: str = "texts"
    annotation_dir: str = "annotations"
    cache_dir: str = ".cache"
    use_cached_data: bool = False
    cache_size_limit_gb: float = 10.0
    shuffle_train: bool = True
    drop_last_train: bool = True
    use_weighted_sampling: bool = False
    sample_weights_column: Optional[str] = None
    use_balanced_sampling: bool = False
    num_samples_per_class: Optional[int] = None
    use_stratified_sampling: bool = True
    stratification_column: str = "grade"
    train_val_split: float = 0.1
    use_data_augmentation: bool = True
    augmentation_config: Optional[Dict[str, Any]] = None
    use_transforms: bool = True
    train_transforms: Optional[List[str]] = None
    val_transforms: Optional[List[str]] = None
    test_transforms: Optional[List[str]] = None
    image_size: int = 224
    normalize_images: bool = True
    image_mean: List[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    image_std: List[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])
    use_horizontally_flip: bool = True
    horizontal_flip_prob: float = 0.5
    use_vertical_flip: bool = False
    vertical_flip_prob: float = 0.0
    use_random_rotation: bool = True
    random_rotation_degrees: float = 15.0
    use_color_jitter: bool = True
    color_jitter_brightness: float = 0.2
    color_jitter_contrast: float = 0.2
    color_jitter_saturation: float = 0.2
    color_jitter_hue: float = 0.1
    use_random_crop: bool = True
    random_crop_scale: tuple = (0.8, 1.0)
    random_crop_ratio: tuple = (0.9, 1.1)
    use_center_crop: bool = False
    center_crop_size: int = 224
    use_random_erasing: bool = False
    random_erasing_prob: float = 0.0
    random_erasing_scale: tuple = (0.02, 0.33)
    random_erasing_ratio: tuple = (0.3, 3.3)
    use_randaugment: bool = False
    randaugment_n: int = 2
    randaugment_m: int = 10
    use_augmix: bool = False
    augmix_severity: int = 3
    augmix_width: int = 3
    use_autoaugment: bool = False
    autoaugment_policy: str = "imagenet"
    use_trivial_augment: bool = False
    max_text_length: int = 256
    text_padding_strategy: str = "max_length"
    text_truncation_strategy: str = "only_second"
    text_add_special_tokens: bool = True
    text_return_attention_mask: bool = True
    text_return_token_type_ids: bool = False
    text_do_lower_case: bool = True
    text_strip_accents: bool = None
    text_return_dict: bool = True
    use_fast_tokenizer: bool = True
    numeric_normalization_method: str = "standardize"
    numeric_missing_strategy: str = "mean"
    numeric_fill_value: float = 0.0
    use_ordinal_encoding: bool = False
    ordinal_encoding_type: str = "uniform"
    use_target_encoding: bool = False
    target_encoding_smoothing: float = 10.0
    validation_split: float = 0.1
    test_split: float = 0.1
    random_seed: int = 42
    num_samples_for_profiling: int = 1000
    profiling_enabled: bool = False

    def validate(self) -> bool:
        if not os.path.exists(self.data_dir):
            logger.warning(f"data_dir {self.data_dir} does not exist")
        if self.num_workers < 0:
            logger.error("num_workers must be non-negative")
            return False
        if not 0 <= self.train_val_split < 1:
            logger.error("train_val_split must be in [0, 1)")
            return False
        return True


@dataclass
class EvaluationConfig:
    metrics: List[str] = field(default_factory=lambda: ["mae", "rmse", "mse", "mape", "r2", "acc_at_10", "acc_at_20"])
    compute_per_class_metrics: bool = True
    compute_confidence_intervals: bool = True
    confidence_level: float = 0.95
    num_bootstrap_samples: int = 1000
    use_stratifiedBootstrap: bool = True
    compute_calibration_curves: bool = True
    num_calibration_bins: int = 10
    compute_confusion_matrix: bool = True
    compute_classification_report: bool = True
    compute_regression_diagnostics: bool = True
    diagnostic_plots: List[str] = field(default_factory=lambda: ["residual", "qq", "scale_location", "cook_distance"])
    outlier_detection_method: str = "iqr"
    outlier_threshold: float = 1.5
    use_masked_metrics: bool = True
    mask_threshold: float = 0.1
    compute_modality_wise_metrics: bool = True
    compute_factor_wise_metrics: bool = True
    compute_component_wise_metrics: bool = True
    save_predictions: bool = True
    predictions_format: str = "csv"
    save_embeddings: bool = False
    embeddings_format: str = "numpy"
    save_attention_weights: bool = False
    save_confidence_scores: bool = True
    save_explanations: bool = True
    explanation_format: str = "json"
    save_error_analysis: bool = True
    error_analysis_top_k: int = 100
    use_wandb_logging: bool = False
    use_tensorboard: bool = True
    use_mlflow: bool = False
    mlflow_experiment_name: Optional[str] = None
    save_visualizations: bool = True
    visualization_types: List[str] = field(default_factory=lambda: ["scatter", "histogram", "box", "heatmap"])
    plot_format: str = "png"
    plot_dpi: int = 150
    plot_width: int = 10
    plot_height: int = 8
    num_samples_to_plot: int = 1000
    use_interactive_plots: bool = False
    generate_pdf_report: bool = False
    report_include_sections: List[str] = field(default_factory=lambda: ["summary", "metrics", "plots", "errors"])
    evaluation_batch_size: int = 512
    use_compile_eval: bool = False
    num_evaluation_runs: int = 1
    compute_uncertainty: bool = False
    mc_dropout_samples: int = 100
    use_ensemble_evaluation: bool = False
    ensemble_models: List[str] = field(default_factory=list)

    def validate(self) -> bool:
        valid_metrics = ["mae", "rmse", "mse", "mape", "r2", "acc_at_5", "acc_at_10", "acc_at_20", "median_error"]
        for metric in self.metrics:
            if metric not in valid_metrics:
                logger.warning(f"Unknown metric: {metric}")
        if self.confidence_level <= 0 or self.confidence_level >= 1:
            logger.error("confidence_level must be in (0, 1)")
            return False
        return True


@dataclass
class Config:
    experiment_name: str = "valuebind_experiment"
    project_name: str = "valuebind"
    tags: List[str] = field(default_factory=list)
    notes: str = ""
    seed: int = 42
    debug_mode: bool = False
    verbose: bool = True
    visual_encoder: VisualEncoderConfig = field(default_factory=VisualEncoderConfig)
    text_encoder: TextEncoderConfig = field(default_factory=TextEncoderConfig)
    numeric_encoder: NumericEncoderConfig = field(default_factory=NumericEncoderConfig)
    uvrs: UVRSConfig = field(default_factory=UVRSConfig)
    cmrf: CMRFConfig = field(default_factory=CMRFConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    vfcl: VFCLConfig = field(default_factory=VFCLConfig)
    total_loss: TotalLossConfig = field(default_factory=TotalLossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output_dir: str = "./outputs"
    checkpoint_dir: str = "./checkpoints"
    cache_dir: str = "./.cache"
    device: str = "cuda"
    distributed_strategy: str = "ddp"
    num_gpus: int = 1
    gpu_ids: List[int] = field(default_factory=lambda: [0])
    use_cpu: bool = False
    master_port: int = 29500
    sync_batch_norm: bool = False
    use_deepspeed: bool = False
    deepspeed_config: Optional[Dict[str, Any]] = None
    use_fairscale: bool = False
    fairscale_config: Optional[Dict[str, Any]] = None
    use_accelerate: bool = False
    accelerate_config: Optional[Dict[str, Any]] = None
    log_dir: str = "./logs"
    tensorboard_dir: str = "./logs/tensorboard"
    wandb_dir: str = "./logs/wandb"
    mlflow_dir: str = "./logs/mlflow"
    comet_dir: str = "./logs/comet"
    neptune_project: Optional[str] = None
    use_comet_ml: bool = False
    comet_api_key: Optional[str] = None
    use_neptune: bool = False
    neptune_api_token: Optional[str] = None
    model_export_dir: str = "./exports"
    export_format: str = "onnx"
    export_quantization: bool = False
    export_dynamic_quantization: bool = False
    export_fp16: bool = False
    export_int8: bool = False
    export_opset_version: int = 14
    export_validate_onnx: bool = True

    def validate(self) -> bool:
        if self.seed < 0:
            logger.error("seed must be non-negative")
            return False
        if self.num_gpus < 0:
            logger.error("num_gpus must be non-negative")
            return False
        if len(self.gpu_ids) != self.num_gpus:
            logger.warning(f"gpu_ids length {len(self.gpu_ids)} != num_gpus {self.num_gpus}")
        if not self.visual_encoder.validate():
            return False
        if not self.text_encoder.validate():
            return False
        if not self.numeric_encoder.validate():
            return False
        if not self.uvrs.validate():
            return False
        if not self.cmrf.validate():
            return False
        if not self.decoder.validate():
            return False
        if not self.vfcl.validate():
            return False
        if not self.total_loss.validate():
            return False
        if not self.training.validate():
            return False
        if not self.data.validate():
            return False
        if not self.evaluation.validate():
            return False
        return True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def save(self, path: Union[str, Path]):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            f.write(self.to_json())

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'Config':
        config = cls()
        for key, value in d.items():
            if hasattr(config, key):
                if isinstance(value, dict):
                    sub_config = getattr(config, key)
                    if hasattr(sub_config, 'from_dict'):
                        setattr(config, key, sub_config.from_dict(value))
                    else:
                        for sub_key, sub_value in value.items():
                            if hasattr(sub_config, sub_key):
                                setattr(sub_config, sub_key, sub_value)
                else:
                    setattr(config, key, value)
        return config

    @classmethod
    def load(cls, path: Union[str, Path]) -> 'Config':
        with open(path, 'r') as f:
            d = json.load(f)
        return cls.from_dict(d)

    def merge_from_args(self, args: Dict[str, Any]):
        for key, value in args.items():
            if hasattr(self, key):
                if isinstance(value, dict):
                    sub_config = getattr(self, key)
                    for sub_key, sub_value in value.items():
                        if hasattr(sub_config, sub_key):
                            setattr(sub_config, sub_key, sub_value)
                else:
                    setattr(self, key, value)

    def get_experiment_id(self) -> str:
        import hashlib
        import time
        config_str = self.to_json()
        hash_str = hashlib.md5(config_str.encode()).hexdigest()[:8]
        timestamp = int(time.time())
        return f"{self.experiment_name}_{timestamp}_{hash_str}"

    def copy(self) -> 'Config':
        return copy.deepcopy(self)


def get_default_config() -> Config:
    return Config()


def load_config(config_path: Union[str, Path]) -> Config:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    if config_path.suffix == '.yaml' or config_path.suffix == '.yml':
        import yaml
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
    elif config_path.suffix == '.json':
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
    else:
        raise ValueError(f"Unsupported config format: {config_path.suffix}")

    return Config.from_dict(config_dict)


def save_config(config: Config, save_path: Union[str, Path]):
    config.save(save_path)


def create_config_from_cli(args) -> Config:
    config = get_default_config()

    if hasattr(args, 'experiment_name') and args.experiment_name:
        config.experiment_name = args.experiment_name
    if hasattr(args, 'seed') and args.seed is not None:
        config.seed = args.seed
    if hasattr(args, 'output_dir') and args.output_dir:
        config.output_dir = args.output_dir
    if hasattr(args, 'num_epochs') and args.num_epochs:
        config.training.num_epochs = args.num_epochs
    if hasattr(args, 'batch_size') and args.batch_size:
        config.training.batch_size = args.batch_size
    if hasattr(args, 'learning_rate') and args.learning_rate:
        config.training.learning_rate = args.learning_rate
    if hasattr(args, 'device') and args.device:
        config.device = args.device

    return config
