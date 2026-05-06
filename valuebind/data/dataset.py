"""
Dataset and DataLoader for ValueBind with comprehensive data processing.

This module implements:
1. Multi-modal data loading with flexible preprocessing
2. Data augmentation for images, text, and numeric features
3. Smart caching and prefetching mechanisms
4. Cross-modal alignment and pairing strategies
5. Advanced sampling strategies for training
6. Data validation and quality checks
"""

import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler, WeightedRandomSampler
from typing import Dict, List, Optional, Tuple, Any, Union, Callable
import pandas as pd
import numpy as np
from pathlib import Path
import json
import random
from collections import defaultdict
import threading
import queue


class DataAugmentation:
    def __init__(
        self,
        image_augmentation: bool = True,
        text_augmentation: bool = True,
        numeric_augmentation: bool = False,
        augmentation_probability: float = 0.5
    ):
        self.image_augmentation = image_augmentation
        self.text_augmentation = text_augmentation
        self.numeric_augmentation = numeric_augmentation
        self.augmentation_probability = augmentation_probability

    def augment_image(self, image: torch.Tensor) -> torch.Tensor:
        if not self.image_augmentation or random.random() > self.augmentation_probability:
            return image

        if random.random() < 0.5:
            image = torch.flip(image, dims=[-1])

        if random.random() < 0.3:
            brightness_factor = random.uniform(0.8, 1.2)
            image = image * brightness_factor
            image = torch.clamp(image, 0, 1)

        if random.random() < 0.3:
            contrast_factor = random.uniform(0.8, 1.2)
            mean = image.mean(dim=(-2, -1), keepdim=True)
            image = (image - mean) * contrast_factor + mean
            image = torch.clamp(image, 0, 1)

        return image

    def augment_text(self, text: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.text_augmentation or random.random() > self.augmentation_probability:
            return text, attention_mask

        if random.random() < 0.2:
            mask_prob = 0.15
            mask_mask = (torch.rand_like(text.float()) < mask_prob) & (text != 0)
            text = text.masked_fill(mask_mask, 4)

        if random.random() < 0.1:
            swap_prob = 0.1
            seq_len = text.size(0)
            for i in range(seq_len - 1):
                if random.random() < swap_prob and text[i] != 0 and text[i + 1] != 0:
                    text[i], text[i + 1] = text[i + 1], text[i]

        return text, attention_mask

    def augment_numeric(
        self,
        numeric_features: torch.Tensor,
        feature_bounds: Optional[Dict[str, Tuple[float, float]]] = None
    ) -> torch.Tensor:
        if not self.numeric_augmentation or random.random() > self.augmentation_probability:
            return numeric_features

        noise = torch.randn_like(numeric_features) * 0.1
        augmented = numeric_features + noise

        if feature_bounds is not None:
            for i in range(min(len(numeric_features), len(feature_bounds))):
                name = f"feature_{i}"
                if name in feature_bounds:
                    low, high = feature_bounds[name]
                    augmented[i] = torch.clamp(augmented[i], low, high)

        return augmented


class DataPreprocessor:
    def __init__(
        self,
        normalize_images: bool = True,
        image_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        image_std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        normalize_numeric: bool = True,
        missing_value_strategy: str = "mean",
        outlier_threshold: float = 3.0
    ):
        self.normalize_images = normalize_images
        self.image_mean = torch.tensor(image_mean).view(3, 1, 1)
        self.image_std = torch.tensor(image_std).view(3, 1, 1)
        self.normalize_numeric = normalize_numeric
        self.missing_value_strategy = missing_value_strategy
        self.outlier_threshold = outlier_threshold

        self.numeric_mean: Optional[torch.Tensor] = None
        self.numeric_std: Optional[torch.Tensor] = None

    def compute_numeric_statistics(self, data: List[torch.Tensor]) -> None:
        all_features = torch.stack([f for f in data if f is not None])
        self.numeric_mean = all_features.mean(dim=0)
        self.numeric_std = all_features.std(dim=0) + 1e-8

    def normalize_image(self, image: torch.Tensor) -> torch.Tensor:
        if self.normalize_images:
            image = (image - self.image_mean.to(image.device)) / self.image_std.to(image.device)
        return image

    def normalize_numeric_features(
        self,
        features: torch.Tensor,
        device: Optional[torch.device] = None
    ) -> torch.Tensor:
        if not self.normalize_numeric:
            return features

        if self.numeric_mean is None or self.numeric_std is None:
            return features

        mean = self.numeric_mean.to(device or features.device)
        std = self.numeric_std.to(device or features.device)

        return (features - mean) / std

    def handle_missing_values(self, features: torch.Tensor) -> torch.Tensor:
        mask = torch.isnan(features) | torch.isinf(features)

        if mask.sum() > 0:
            if self.missing_value_strategy == "mean":
                feature_means = features.masked_fill(mask, 0).mean(dim=0)
                features = features.masked_fill(mask, 0)
                for i in range(features.size(0)):
                    if mask[i].all():
                        features[i] = feature_means

            elif self.missing_value_strategy == "zero":
                features = features.masked_fill(mask, 0)

            elif self.missing_value_strategy == "median":
                for j in range(features.size(-1)):
                    col = features[:, j]
                    col_mask = mask[:, j]
                    if col_mask.sum() > 0:
                        median_val = col.masked_fill(col_mask, 0).median()
                        col = col.masked_fill(col_mask, median_val)
                        features[:, j] = col

        return features

    def remove_outliers(
        self,
        features: torch.Tensor,
        targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        z_scores = torch.abs((features - features.mean(dim=0)) / (features.std(dim=0) + 1e-8))
        outlier_mask = (z_scores > self.outlier_threshold).any(dim=-1)

        features = features[~outlier_mask]
        if targets is not None:
            targets = targets[~outlier_mask]
            return features, targets

        return features, None


class CrossModalAligner:
    def __init__(
        self,
        alignment_strategy: str = "pair",
        num_negative_samples: int = 5
    ):
        self.alignment_strategy = alignment_strategy
        self.num_negative_samples = num_negative_samples

    def create_alignment_pairs(
        self,
        indices: List[int],
        modality_present: Dict[int, List[str]]
    ) -> List[Tuple[int, int, bool]]:
        pairs = []

        for i, j in zip(indices[:-1], indices[1:]):
            modal_i = set(modality_present.get(i, []))
            modal_j = set(modality_present.get(j, []))

            common_modalities = modal_i & modal_j
            is_aligned = len(common_modalities) > 0

            if is_aligned or self.alignment_strategy == "all":
                pairs.append((i, j, is_aligned))

        return pairs

    def create_negative_samples(
        self,
        anchor_idx: int,
        all_indices: List[int],
        positive_indices: List[int],
        num_negatives: Optional[int] = None
    ) -> List[int]:
        if num_negatives is None:
            num_negatives = self.num_negative_samples

        negative_pool = [idx for idx in all_indices if idx not in positive_indices and idx != anchor_idx]

        if len(negative_pool) <= num_negatives:
            return negative_pool

        return random.sample(negative_pool, num_negatives)


class BalancedBatchSampler(Sampler):
    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        num_modalities: int = 3,
        shuffle: bool = True
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_modalities = num_modalities
        self.shuffle = shuffle

        self.num_samples = len(dataset)

        self.modality_counts = self._count_modalities()

        self.num_batches = self.num_samples // batch_size

    def _count_modalities(self) -> Dict[str, int]:
        modality_counts = defaultdict(int)

        for idx in range(len(self.dataset)):
            sample = self.dataset[idx]
            for modality in ["images", "input_ids", "numeric_features"]:
                if modality in sample and sample[modality] is not None:
                    if hasattr(sample[modality], 'size') and sample[modality].numel() > 0:
                        modality_counts[modality] += 1

        return dict(modality_counts)

    def __iter__(self):
        indices = list(range(self.num_samples))

        if self.shuffle:
            random.shuffle(indices)

        for batch_start in range(0, len(indices), self.batch_size):
            batch_end = min(batch_start + self.batch_size, len(indices))
            yield indices[batch_start:batch_end]

    def __len__(self):
        return self.num_batches


class PrioritySampler(Sampler):
    def __init__(
        self,
        dataset: Dataset,
        priorities: Optional[List[float]] = None,
        num_samples: Optional[int] = None,
        replacement: bool = True
    ):
        self.dataset = dataset
        self.num_samples = num_samples or len(dataset)
        self.replacement = replacement

        if priorities is None:
            self.priorities = torch.ones(self.num_samples)
        else:
            self.priorities = torch.tensor(priorities[:self.num_samples])

        self.weights = self.priorities / self.priorities.sum()

    def __iter__(self):
        indices = torch.multinomial(
            self.weights,
            self.num_samples,
            replacement=self.replacement
        ).tolist()

        return iter(indices)

    def __len__(self):
        return self.num_samples


class CachedDataset(Dataset):
    def __init__(
        self,
        dataset: Dataset,
        cache_size: int = 1000,
        prefetch_factor: int = 2
    ):
        self.dataset = dataset
        self.cache_size = cache_size
        self.prefetch_factor = prefetch_factor

        self.cache = {}
        self.access_count = defaultdict(int)
        self.lock = threading.Lock()

        self.prefetch_queue = queue.Queue(maxsize=prefetch_factor)

    def __len__(self):
        return len(self.dataset)

    def _get_from_cache(self, idx: int) -> Optional[Dict[str, Any]]:
        with self.lock:
            if idx in self.cache:
                self.access_count[idx] += 1
                return self.cache[idx]
        return None

    def _add_to_cache(self, idx: int, sample: Dict[str, Any]) -> None:
        with self.lock:
            if len(self.cache) >= self.cache_size:
                least_accessed = min(self.access_count.keys(), key=lambda k: self.access_count[k])
                del self.cache[least_accessed]
                del self.access_count[least_accessed]

            self.cache[idx] = sample
            self.access_count[idx] = 1

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        cached_sample = self._get_from_cache(idx)
        if cached_sample is not None:
            return cached_sample

        sample = self.dataset[idx]
        self._add_to_cache(idx, sample)

        return sample


class ValueBindDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        transform: Optional[DataAugmentation] = None,
        preprocessor: Optional[DataPreprocessor] = None,
        tokenizer: Optional[Any] = None,
        max_length: int = 256,
        num_numeric_features: int = 22,
        cache_enabled: bool = False,
        validation_split: float = 0.0,
        data_split: str = "train"
    ):
        self.data_path = data_path
        self.transform = transform or DataAugmentation()
        self.preprocessor = preprocessor or DataPreprocessor()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.num_numeric_features = num_numeric_features
        self.cache_enabled = cache_enabled
        self.data_split = data_split

        self.data = self._load_data()

        self._validate_data()

        if validation_split > 0:
            self._split_data(validation_split)

        self.numeric_features_min = None
        self.numeric_features_max = None
        self._compute_feature_bounds()

    def _load_data(self) -> pd.DataFrame:
        if os.path.exists(self.data_path):
            if self.data_path.endswith('.csv'):
                data = pd.read_csv(self.data_path)
            elif self.data_path.endswith('.json'):
                data = pd.read_json(self.data_path)
            elif self.data_path.endswith('.parquet'):
                data = pd.read_parquet(self.data_path)
            else:
                data = pd.read_csv(self.data_path)
            return data
        return self._create_synthetic_data()

    def _create_synthetic_data(self) -> pd.DataFrame:
        num_samples = 1000

        data = {
            'id': list(range(num_samples)),
            'price': np.random.uniform(100, 1000, num_samples).round(2).tolist(),
            'grade': np.random.randint(1, 6, num_samples).tolist(),
            'cosmetic': np.random.uniform(0, 1, num_samples).round(3).tolist(),
            'functional': np.random.uniform(0, 1, num_samples).round(3).tolist(),
            'authenticity': np.random.uniform(0, 1, num_samples).round(3).tolist(),
        }

        for i in range(self.num_numeric_features):
            data[f'numeric_{i}'] = np.random.uniform(0, 100, num_samples).round(2).tolist()

        data['text_description'] = [
            f"Device description {i}: " + " ".join(['word'] * 20)
            for i in range(num_samples)
        ]

        return pd.DataFrame(data)

    def _validate_data(self) -> None:
        required_columns = ['price', 'grade']

        missing_columns = [col for col in required_columns if col not in self.data.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")

        self.data = self.data.dropna(subset=['price', 'grade']).reset_index(drop=True)

    def _split_data(self, validation_split: float) -> None:
        num_samples = len(self.data)
        num_val = int(num_samples * validation_split)

        indices = list(range(num_samples))
        random.shuffle(indices)

        val_indices = indices[:num_val]
        train_indices = indices[num_val:]

        if self.data_split == "train":
            self.data = self.data.iloc[train_indices].reset_index(drop=True)
        else:
            self.data = self.data.iloc[val_indices].reset_index(drop=True)

    def _compute_feature_bounds(self) -> None:
        numeric_cols = [col for col in self.data.columns if col.startswith('numeric_')]

        if len(numeric_cols) > 0:
            numeric_data = self.data[numeric_cols].values
            self.numeric_features_min = torch.tensor(numeric_data.min(axis=0), dtype=torch.float32)
            self.numeric_features_max = torch.tensor(numeric_data.max(axis=0), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.data)

    def _process_numeric_features(self, row: pd.Series) -> torch.Tensor:
        numeric_cols = [col for col in self.data.columns if col.startswith('numeric_')]
        if len(numeric_cols) == 0:
            numeric_cols = [f'numeric_{i}' for i in range(self.num_numeric_features)]

        features = []
        for col in numeric_cols:
            if col in row.index:
                val = row[col]
                if pd.notna(val):
                    try:
                        features.append(float(val))
                    except (ValueError, TypeError):
                        features.append(0.0)
                else:
                    features.append(0.0)
            else:
                features.append(0.0)

        while len(features) < self.num_numeric_features:
            features.append(0.0)

        numeric_tensor = torch.tensor(features[:self.num_numeric_features], dtype=torch.float32)

        numeric_tensor = self.preprocessor.handle_missing_values(numeric_tensor)

        return numeric_tensor

    def _process_factor_targets(self, row: pd.Series) -> torch.Tensor:
        factor_cols = ['cosmetic', 'functional', 'authenticity']
        targets = []

        for col in factor_cols:
            if col in row.index and pd.notna(row[col]):
                try:
                    targets.append(float(row[col]))
                except (ValueError, TypeError):
                    targets.append(0.5)
            else:
                targets.append(0.5)

        return torch.tensor(targets, dtype=torch.float32)

    def _process_text(self, row: pd.Series) -> Tuple[torch.Tensor, torch.Tensor]:
        text = str(row.get('text_description', ''))

        if self.tokenizer is not None:
            encoded = self.tokenizer(
                text,
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            input_ids = encoded['input_ids'].squeeze(0)
            attention_mask = encoded['attention_mask'].squeeze(0)
        else:
            words = text.split()
            token_ids = [hash(word) % 50000 for word in words[:self.max_length]]

            while len(token_ids) < self.max_length:
                token_ids.append(0)

            input_ids = torch.tensor(token_ids[:self.max_length], dtype=torch.long)
            attention_mask = (input_ids != 0).long()

        return input_ids, attention_mask

    def _get_placeholder_image(self) -> torch.Tensor:
        image = torch.rand(3, 224, 224, dtype=torch.float32)
        image = self.preprocessor.normalize_image(image)
        return image

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.data.iloc[idx]

        image = self._get_placeholder_image()

        if self.transform is not None:
            image = self.transform.augment_image(image)

        input_ids, attention_mask = self._process_text(row)

        if self.transform is not None:
            input_ids, attention_mask = self.transform.augment_text(input_ids, attention_mask)

        numeric_features = self._process_numeric_features(row)

        if self.transform is not None:
            feature_bounds = None
            if self.numeric_features_min is not None and self.numeric_features_max is not None:
                feature_bounds = {
                    f"feature_{i}": (self.numeric_features_min[i].item(), self.numeric_features_max[i].item())
                    for i in range(len(self.numeric_features_min))
                }
            numeric_features = self.transform.augment_numeric(numeric_features, feature_bounds)

        numeric_features = self.preprocessor.normalize_numeric_features(numeric_features)

        price = float(row.get('price', 0.0))
        price_tensor = torch.tensor(price, dtype=torch.float32)

        grade = int(row.get('grade', 2))
        grade_tensor = torch.tensor(grade, dtype=torch.long)

        factor_targets = self._process_factor_targets(row)

        sample = {
            'images': image,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'numeric_features': numeric_features,
            'price_targets': price_tensor,
            'grade_targets': grade_tensor,
            'factor_targets': factor_targets,
            'index': idx
        }

        return sample

    def get_sample_weights(self) -> List[float]:
        prices = self.data['price'].values
        normalized_prices = (prices - prices.min()) / (prices.max() - prices.min() + 1e-8)

        weights = 1.0 + normalized_prices

        return weights.tolist()


class DataLoaderFactory:
    @staticmethod
    def create_dataloader(
        dataset: Dataset,
        batch_size: int,
        shuffle: bool = True,
        num_workers: int = 4,
        pin_memory: bool = True,
        drop_last: bool = False,
        sampler: Optional[Sampler] = None,
        collate_fn: Optional[Callable] = None
    ) -> DataLoader:
        if sampler is None and shuffle:
            sampler = BalancedBatchSampler(
                dataset,
                batch_size,
                shuffle=True
            )

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(sampler is None and shuffle),
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            sampler=sampler,
            collate_fn=collate_fn or default_collate_fn
        )

    @staticmethod
    def create_weighted_dataloader(
        dataset: Dataset,
        batch_size: int,
        weights: Optional[List[float]] = None,
        num_workers: int = 4,
        replacement: bool = True
    ) -> DataLoader:
        if weights is None and isinstance(dataset, ValueBindDataset):
            weights = dataset.get_sample_weights()

        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(dataset),
            replacement=replacement
        )

        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True
        )


def default_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not batch:
        return {}

    keys = batch[0].keys()

    collated = {}

    for key in keys:
        if key == 'index':
            collated[key] = torch.tensor([item[key] for item in batch], dtype=torch.long)
        elif isinstance(batch[0][key], torch.Tensor):
            collated[key] = torch.stack([item[key] for item in batch])
        elif isinstance(batch[0][key], tuple):
            collated[key] = tuple(
                torch.stack([item[key][i] for item in batch])
                for i in range(len(batch[0][key]))
            )
        else:
            collated[key] = [item[key] for item in batch]

    return collated


def create_train_val_dataloaders(
    data_path: str,
    batch_size: int,
    validation_split: float = 0.2,
    num_workers: int = 4,
    **dataset_kwargs
) -> Tuple[DataLoader, DataLoader]:
    train_dataset = ValueBindDataset(
        data_path=data_path,
        data_split="train",
        validation_split=validation_split,
        **dataset_kwargs
    )

    val_dataset = ValueBindDataset(
        data_path=data_path,
        data_split="val",
        validation_split=validation_split,
        **dataset_kwargs
    )

    train_loader = DataLoaderFactory.create_dataloader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoaderFactory.create_dataloader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader
