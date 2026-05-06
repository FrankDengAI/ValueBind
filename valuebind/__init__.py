"""
ValueBind: Unified Value Reasoning Space for Multi-Modal Second-Hand Device Valuation
A comprehensive PyTorch implementation for multi-modal device valuation using value-oriented reasoning.
"""

__version__ = "1.0.0"
__author__ = "Anonymous"
__paper__ = "ValueBind: Unified Value Reasoning Space for Multi-Modal Second-Hand Device Valuation"

import os
import sys
import logging
from typing import Optional, Dict, Any, List, Union
from pathlib import Path

import torch
import torch.nn as nn

from .models.valuebind import ValueBind, ValueBindConfig
from .models.decoder import HierarchicalDecoder, DecoderConfig
from .models.model_variants import (
    LightweightValueBind,
    HeavyValueBind,
    EnsembleValueBind,
    ResidualBlock,
    CrossAttention,
    GraphAttentionLayer,
    create_model_variant
)
from .encoders.visual_encoder import VisualEncoder, VisualEncoderConfig
from .encoders.text_encoder import TextEncoder, TextEncoderConfig
from .encoders.numeric_encoder import NumericEncoder, NumericEncoderConfig
from .fusion.uvrs_projection import UVRSProjection, UVRSProjectionConfig
from .fusion.cmrf import CrossModalReasoningFusion, CMRFConfig
from .losses.vfcl import ValueFactorCalibrationLoss, VFCLConfig
from .losses.total_loss import TotalLoss, TotalLossConfig
from .data.dataset import ValueBindDataset, ValueBindDataModule
from .data.preprocessing import (
    normalize_numeric_features,
    create_weak_supervision_targets,
    augment_batch,
    prepare_batch_for_model
)
from .data.augmentation import (
    AugmentationConfig,
    ImageAugmentation,
    TextAugmentation,
    NumericAugmentation,
    MixUp,
    CutMix,
    AutoAugment,
    RandAugment,
    CrossModalAugmentation,
    AdvancedDataAugmentation
)
from .data.validation import (
    ValidationResult,
    DataSchema,
    SchemaValidator,
    StatisticalValidator,
    DataIntegrityChecker,
    BatchValidator,
    validate_dataset_integrity
)
from .training.trainer import ValueBindTrainer, TrainingConfig
from .training.advanced_training import (
    CurriculumConfig,
    CurriculumScheduler,
    CurriculumDataLoader,
    MAMLWrapper,
    MultiTaskTrainer,
    KnowledgeDistillationLoss,
    AdversarialTraining,
    ContinualLearning
)
from .evaluation.evaluator import (
    ValueBindEvaluator,
    EvaluationConfig,
    RegressionMetrics,
    ClassificationMetrics,
    FactorAnalysis,
    CalibrationAnalysis,
    evaluate_model,
    compare_models
)
from .evaluation.visualizer import (
    TrainingVisualizer,
    PredictionVisualizer,
    CalibrationVisualizer,
    EmbeddingVisualizer,
    ComprehensiveVisualizer
)
from .evaluation.benchmark import (
    BenchmarkConfig,
    BenchmarkRunner,
    SystemInfoCollector,
    MemoryProfiler,
    LatencyProfiler,
    run_standard_benchmark
)
from .evaluation.explainability import (
    GradientAnalyzer,
    AttentionAnalyzer,
    FeatureImportance,
    SHAPExplainer,
    ModalityAttributor,
    explain_prediction
)
from .export.exporter import (
    ExportConfig,
    ModelExporter,
    InferenceOptimizer,
    ModelBenchmark,
    export_model
)
from .utils.config import Config, load_config, save_config, get_default_config
from .utils.device_utils import get_device, set_seed, move_to_device
from .utils.logging_utils import setup_logger, log_metrics, create_experiment_dirs
from .utils.experiment_tracking import (
    ExperimentConfig,
    Experiment,
    ExperimentManager,
    MetricsLogger,
    CheckpointManager,
    EarlyStopping
)

PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

def get_project_info() -> Dict[str, str]:
    return {
        "name": "ValueBind",
        "version": __version__,
        "paper": __paper__,
        "description": "Multi-modal second-hand device valuation framework"
    }

def create_model(
    config: Optional[ValueBindConfig] = None,
    checkpoint_path: Optional[str] = None,
    device: Optional[torch.device] = None
) -> ValueBind:
    if config is None:
        config = ValueBindConfig()

    model = ValueBind(config)

    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

    if device is not None:
        model = model.to(device)

    return model

def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())

def get_model_size_mb(model: nn.Module) -> float:
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    size_mb = (param_size + buffer_size) / (1024 ** 2)
    return size_mb

def freeze_parameters(model: nn.Module, freeze_patterns: Optional[List[str]] = None):
    if freeze_patterns is None:
        freeze_patterns = ['backbone', 'frozen']

    for name, param in model.named_parameters():
        for pattern in freeze_patterns:
            if pattern in name:
                param.requires_grad = False
                break

def unfreeze_parameters(model: nn.Module, unfreeze_patterns: Optional[List[str]] = None):
    if unfreeze_patterns is None:
        unfreeze_patterns = []

    for param in model.parameters():
        should_unfreeze = False
        for pattern in unfreeze_patterns:
            param_name = [name for name, _ in model.named_parameters() if _ is param][0]
            if pattern in param_name:
                should_unfreeze = True
                break

        if should_unfreeze or not unfreeze_patterns:
            param.requires_grad = True

__all__ = [
    "ValueBind",
    "ValueBindConfig",
    "HierarchicalDecoder",
    "DecoderConfig",
    "LightweightValueBind",
    "HeavyValueBind",
    "EnsembleValueBind",
    "ResidualBlock",
    "CrossAttention",
    "GraphAttentionLayer",
    "create_model_variant",
    "VisualEncoder",
    "VisualEncoderConfig",
    "TextEncoder",
    "TextEncoderConfig",
    "NumericEncoder",
    "NumericEncoderConfig",
    "UVRSProjection",
    "UVRSProjectionConfig",
    "CrossModalReasoningFusion",
    "CMRFConfig",
    "ValueFactorCalibrationLoss",
    "VFCLConfig",
    "TotalLoss",
    "TotalLossConfig",
    "ValueBindDataset",
    "ValueBindDataModule",
    "AugmentationConfig",
    "ImageAugmentation",
    "TextAugmentation",
    "NumericAugmentation",
    "MixUp",
    "CutMix",
    "AutoAugment",
    "RandAugment",
    "AdvancedDataAugmentation",
    "ValidationResult",
    "DataSchema",
    "SchemaValidator",
    "StatisticalValidator",
    "DataIntegrityChecker",
    "BatchValidator",
    "validate_dataset_integrity",
    "ValueBindTrainer",
    "TrainingConfig",
    "CurriculumConfig",
    "CurriculumScheduler",
    "CurriculumDataLoader",
    "MAMLWrapper",
    "MultiTaskTrainer",
    "KnowledgeDistillationLoss",
    "AdversarialTraining",
    "ContinualLearning",
    "ValueBindEvaluator",
    "EvaluationConfig",
    "RegressionMetrics",
    "ClassificationMetrics",
    "FactorAnalysis",
    "CalibrationAnalysis",
    "evaluate_model",
    "compare_models",
    "TrainingVisualizer",
    "PredictionVisualizer",
    "CalibrationVisualizer",
    "EmbeddingVisualizer",
    "ComprehensiveVisualizer",
    "BenchmarkConfig",
    "BenchmarkRunner",
    "SystemInfoCollector",
    "MemoryProfiler",
    "LatencyProfiler",
    "run_standard_benchmark",
    "GradientAnalyzer",
    "AttentionAnalyzer",
    "FeatureImportance",
    "SHAPExplainer",
    "ModalityAttributor",
    "explain_prediction",
    "ExportConfig",
    "ModelExporter",
    "InferenceOptimizer",
    "ModelBenchmark",
    "export_model",
    "Config",
    "load_config",
    "save_config",
    "get_default_config",
    "get_device",
    "set_seed",
    "setup_logger",
    "ExperimentConfig",
    "Experiment",
    "ExperimentManager",
    "MetricsLogger",
    "CheckpointManager",
    "EarlyStopping",
    "create_model",
    "count_parameters",
    "get_model_size_mb",
    "freeze_parameters",
    "unfreeze_parameters",
    "get_project_info",
]
