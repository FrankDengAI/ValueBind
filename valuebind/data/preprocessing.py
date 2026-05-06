"""
Preprocessing utilities for ValueBind.
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
import numpy as np


def normalize_numeric_features(
    features: torch.Tensor,
    mean: Optional[torch.Tensor] = None,
    std: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if mean is None:
        mean = features.mean(dim=0, keepdim=True)
    if std is None:
        std = features.std(dim=0, keepdim=True).clamp(min=1e-8)

    normalized = (features - mean) / std
    return normalized, mean, std


def create_weak_supervision_targets(
    battery_health: float,
    defect_count: int,
    authenticity_score: float
) -> torch.Tensor:
    cosmetic_score = max(0.0, min(1.0, 1.0 - (defect_count * 0.1)))
    functional_score = max(0.0, min(1.0, battery_health))
    authenticity_score = max(0.0, min(1.0, authenticity_score))

    return torch.tensor([cosmetic_score, functional_score, authenticity_score], dtype=torch.float32)


def create_modality_mask(
    has_visual: bool = True,
    has_text: bool = True,
    has_numeric: bool = True
) -> Dict[str, bool]:
    return {
        "visual": has_visual,
        "textual": has_text,
        "numeric": has_numeric
    }


def apply_modality_dropout(
    embeddings: Dict[str, torch.Tensor],
    dropout_prob: float = 0.0
) -> Dict[str, torch.Tensor]:
    if dropout_prob <= 0:
        return embeddings

    dropped = {}
    for modality, embedding in embeddings.items():
        mask = torch.rand(embedding.size(0), device=embedding.device) > dropout_prob
        dropped_embedding = embedding.clone()
        dropped_embedding[~mask] = 0.0
        dropped[modality] = dropped_embedding

    return dropped


def compute_price_normalization_stats(
    prices: torch.Tensor,
    percentiles: List[float] = [0.01, 0.99]
) -> Dict[str, float]:
    prices_np = prices.cpu().numpy()
    stats = {
        "mean": float(np.mean(prices_np)),
        "std": float(np.std(prices_np)),
        "min": float(np.min(prices_np)),
        "max": float(np.max(prices_np)),
    }

    for p in percentiles:
        stats[f"p{int(p*100)}"] = float(np.percentile(prices_np, p * 100))

    return stats


def augment_batch(
    images: torch.Tensor,
    text_input_ids: torch.Tensor,
    numeric_features: torch.Tensor,
    augmentation_prob: float = 0.5
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if augmentation_prob > 0 and torch.rand(1).item() < augmentation_prob:
        images = augment_images(images)

    return images, text_input_ids, numeric_features


def augment_images(images: torch.Tensor) -> torch.Tensor:
    if torch.rand(1).item() < 0.5:
        images = torch.flip(images, dims=[3])

    if torch.rand(1).item() < 0.3:
        brightness_factor = 0.8 + torch.rand(1).item() * 0.4
        images = images * brightness_factor
        images = torch.clamp(images, 0, 1)

    return images


def prepare_batch_for_model(
    batch: Dict[str, Any],
    device: torch.device,
    use_mixed_precision: bool = False
) -> Dict[str, Any]:
    processed = {}

    processed['images'] = batch['images'].to(device)
    processed['input_ids'] = batch['input_ids'].to(device)
    processed['attention_mask'] = batch['attention_mask'].to(device)
    processed['numeric_features'] = batch['numeric_features'].to(device)

    if 'price_targets' in batch:
        processed['price_targets'] = batch['price_targets'].to(device)
    if 'grade_targets' in batch:
        processed['grade_targets'] = batch['grade_targets'].to(device)
    if 'factor_targets' in batch:
        processed['factor_targets'] = batch['factor_targets'].to(device)
    if 'valid_mask' in batch:
        processed['valid_mask'] = batch['valid_mask'].to(device)

    return processed
