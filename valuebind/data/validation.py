"""
Data Validation and Quality Assurance for ValueBind.

This module implements:
1. Data schema validation
2. Statistical quality checks
3. Outlier detection
4. Data consistency verification
5. Missing value handling
6. Data distribution analysis
7. Cross-validation utilities
8. Data pipeline testing
"""

import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Callable, Union
from dataclasses import dataclass, field
from pathlib import Path
import json
import logging
from collections import defaultdict
import scipy.stats as stats
from datetime import datetime


@dataclass
class ValidationResult:
    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    info: Dict[str, Any] = field(default_factory=dict)

    def add_error(self, error: str):
        self.errors.append(error)
        self.is_valid = False

    def add_warning(self, warning: str):
        self.warnings.append(warning)

    def add_info(self, key: str, value: Any):
        self.info[key] = value

    def merge(self, other: 'ValidationResult'):
        if not other.is_valid:
            self.is_valid = False
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)
        self.info.update(other.info)

    def summary(self) -> str:
        lines = []
        lines.append(f"Valid: {self.is_valid}")

        if self.errors:
            lines.append(f"Errors ({len(self.errors)}):")
            for error in self.errors[:5]:
                lines.append(f"  - {error}")
            if len(self.errors) > 5:
                lines.append(f"  ... and {len(self.errors) - 5} more")

        if self.warnings:
            lines.append(f"Warnings ({len(self.warnings)}):")
            for warning in self.warnings[:5]:
                lines.append(f"  - {warning}")
            if len(self.warnings) > 5:
                lines.append(f"  ... and {len(self.warnings) - 5} more")

        return "\n".join(lines)


@dataclass
class DataSchema:
    numeric_features: List[str] = field(default_factory=list)
    categorical_features: List[str] = field(default_factory=list)
    text_features: List[str] = field(default_factory=list)
    image_features: List[str] = field(default_factory=list)
    target_columns: List[str] = field(default_factory=list)
    required_columns: List[str] = field(default_factory=list)


class SchemaValidator:
    def __init__(self, schema: DataSchema):
        self.schema = schema

    def validate_dataframe(self, df: pd.DataFrame) -> ValidationResult:
        result = ValidationResult(is_valid=True)

        for col in self.schema.required_columns:
            if col not in df.columns:
                result.add_error(f"Missing required column: {col}")

        for col in self.schema.numeric_features:
            if col in df.columns:
                if not pd.api.types.is_numeric_dtype(df[col]):
                    result.add_warning(f"Column {col} should be numeric")

        for col in self.schema.categorical_features:
            if col in df.columns:
                unique_count = df[col].nunique()
                result.add_info(f"{col}_unique_values", unique_count)

                if unique_count > 100:
                    result.add_warning(f"Column {col} has {unique_count} unique values (possibly numeric)")

        return result


class StatisticalValidator:
    @staticmethod
    def check_distribution_shift(
        reference_data: np.ndarray,
        current_data: np.ndarray,
        threshold: float = 0.1
    ) -> ValidationResult:
        result = ValidationResult(is_valid=True)

        ref_mean = np.mean(reference_data)
        curr_mean = np.mean(current_data)
        mean_diff = abs(ref_mean - curr_mean) / (abs(ref_mean) + 1e-8)

        result.add_info("mean_reference", float(ref_mean))
        result.add_info("mean_current", float(curr_mean))
        result.add_info("mean_diff_ratio", float(mean_diff))

        if mean_diff > threshold:
            result.add_warning(f"Mean distribution shift detected: {mean_diff:.4f} > {threshold}")

        ref_std = np.std(reference_data)
        curr_std = np.std(current_data)
        std_diff = abs(ref_std - curr_std) / (abs(ref_std) + 1e-8)

        result.add_info("std_reference", float(ref_std))
        result.add_info("std_current", float(curr_std))
        result.add_info("std_diff_ratio", float(std_diff))

        if std_diff > threshold:
            result.add_warning(f"Std distribution shift detected: {std_diff:.4f} > {threshold}")

        ks_stat, ks_p = stats.ks_2samp(reference_data.flatten(), current_data.flatten())
        result.add_info("ks_statistic", float(ks_stat))
        result.add_info("ks_pvalue", float(ks_p))

        if ks_p < 0.05:
            result.add_warning(f"Kolmogorov-Smirnov test p-value: {ks_p:.4f} < 0.05")

        return result

    @staticmethod
    def detect_outliers(
        data: np.ndarray,
        method: str = "iqr",
        threshold: float = 3.0
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if method == "iqr":
            q1 = np.percentile(data, 25)
            q3 = np.percentile(data, 75)
            iqr = q3 - q1

            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            outliers = (data < lower_bound) | (data > upper_bound)

            info = {
                'method': 'iqr',
                'lower_bound': float(lower_bound),
                'upper_bound': float(upper_bound),
                'q1': float(q1),
                'q3': float(q3),
                'iqr': float(iqr)
            }

        elif method == "zscore":
            z_scores = np.abs((data - np.mean(data)) / (np.std(data) + 1e-8))
            outliers = z_scores > threshold

            info = {
                'method': 'zscore',
                'threshold': threshold,
                'mean': float(np.mean(data)),
                'std': float(np.std(data))
            }

        else:
            outliers = np.zeros_like(data, dtype=bool)
            info = {'method': 'unknown'}

        info['num_outliers'] = int(np.sum(outliers))
        info['outlier_ratio'] = float(np.sum(outliers) / len(data))

        return outliers, info

    @staticmethod
    def compute_data_quality_scores(
        data: np.ndarray,
        reference_stats: Optional[Dict[str, float]] = None
    ) -> Dict[str, float]:
        scores = {}

        scores['completeness'] = 1.0 - (np.isnan(data).sum() / data.size)

        scores['consistency'] = 1.0 - np.std(data) / (np.mean(data) + 1e-8) if np.mean(data) != 0 else 1.0

        if reference_stats:
            ref_mean = reference_stats.get('mean', np.mean(data))
            ref_std = reference_stats.get('std', np.std(data))

            mean_diff = abs(np.mean(data) - ref_mean) / (abs(ref_mean) + 1e-8)
            std_diff = abs(np.std(data) - ref_std) / (abs(ref_std) + 1e-8)

            scores['drift_score'] = 1.0 - min(mean_diff, 1.0)
            scores['variance_drift'] = 1.0 - min(std_diff, 1.0)

        unique_ratio = len(np.unique(data)) / data.size
        scores['diversity'] = unique_ratio

        return scores


class DataIntegrityChecker:
    @staticmethod
    def check_missing_values(df: pd.DataFrame) -> ValidationResult:
        result = ValidationResult(is_valid=True)

        missing_counts = df.isnull().sum()
        total_cells = df.size

        for col, count in missing_counts.items():
            if count > 0:
                ratio = count / len(df)
                result.add_warning(f"Column '{col}': {count} missing values ({ratio:.2%})")

                if ratio > 0.5:
                    result.add_error(f"Column '{col}' has >50% missing values")

        total_missing = missing_counts.sum()
        total_missing_ratio = total_missing / total_cells
        result.add_info("total_missing_ratio", float(total_missing_ratio))

        if total_missing_ratio > 0.1:
            result.add_warning(f"Overall {total_missing_ratio:.2%} missing values")

        return result

    @staticmethod
    def check_duplicates(df: pd.DataFrame, subset: Optional[List[str]] = None) -> ValidationResult:
        result = ValidationResult(is_valid=True)

        duplicates = df.duplicated(subset=subset)
        num_duplicates = duplicates.sum()

        result.add_info("num_duplicates", int(num_duplicates))
        result.add_info("duplicate_ratio", float(num_duplicates / len(df)))

        if num_duplicates > 0:
            result.add_warning(f"Found {num_duplicates} duplicate rows")

        return result

    @staticmethod
    def check_value_ranges(
        df: pd.DataFrame,
        ranges: Dict[str, Tuple[float, float]]
    ) -> ValidationResult:
        result = ValidationResult(is_valid=True)

        for col, (min_val, max_val) in ranges.items():
            if col not in df.columns:
                result.add_error(f"Column '{col}' not found for range check")
                continue

            if not pd.api.types.is_numeric_dtype(df[col]):
                continue

            out_of_range = ((df[col] < min_val) | (df[col] > max_val)).sum()
            ratio = out_of_range / len(df)

            if out_of_range > 0:
                result.add_warning(
                    f"Column '{col}': {out_of_range} values ({ratio:.2%}) outside range [{min_val}, {max_val}]"
                )

        return result

    @staticmethod
    def check_data_types(df: pd.DataFrame, expected_types: Dict[str, str]) -> ValidationResult:
        result = ValidationResult(is_valid=True)

        type_mapping = {
            'int': pd.api.types.is_integer_dtype,
            'float': pd.api.types.is_float_dtype,
            'string': pd.api.types.is_string_dtype,
            'datetime': pd.api.types.is_datetime64_any_dtype,
            'category': pd.api.types.is_categorical_dtype
        }

        for col, expected_type in expected_types.items():
            if col not in df.columns:
                result.add_error(f"Column '{col}' not found")
                continue

            check_fn = type_mapping.get(expected_type)
            if check_fn and not check_fn(df[col]):
                result.add_warning(
                    f"Column '{col}': expected type {expected_type}, got {df[col].dtype}"
                )

        return result


class BatchValidator:
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}

        self.logger = logging.getLogger("BatchValidator")
        self.logger.setLevel(logging.INFO)

        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    def validate_batch(
        self,
        batch: Dict[str, torch.Tensor],
        expected_shapes: Optional[Dict[str, Tuple[int, ...]]] = None
    ) -> ValidationResult:
        result = ValidationResult(is_valid=True)

        for key, tensor in batch.items():
            if not isinstance(tensor, torch.Tensor):
                result.add_error(f"Batch key '{key}' is not a torch.Tensor")
                continue

            if torch.isnan(tensor).any():
                result.add_error(f"Batch key '{key}' contains NaN values")

            if torch.isinf(tensor).any():
                result.add_error(f"Batch key '{key}' contains inf values")

            if expected_shapes and key in expected_shapes:
                expected_shape = expected_shapes[key]
                actual_shape = tuple(tensor.shape)

                if actual_shape != expected_shape:
                    result.add_warning(
                        f"Batch key '{key}': expected shape {expected_shape}, got {actual_shape}"
                    )

        return result

    def validate_modality_completeness(
        self,
        batch: Dict[str, torch.Tensor],
        required_modalities: List[str] = None
    ) -> ValidationResult:
        if required_modalities is None:
            required_modalities = ['images', 'input_ids', 'numeric_features']

        result = ValidationResult(is_valid=True)

        present_modalities = [key for key in batch.keys() if key in required_modalities]
        missing_modalities = [m for m in required_modalities if m not in present_modalities]

        result.add_info("present_modalities", present_modalities)
        result.add_info("missing_modalities", missing_modalities)

        if missing_modalities:
            result.add_warning(f"Missing modalities: {missing_modalities}")

        return result


class CrossValidationSplitter:
    def __init__(
        self,
        n_splits: int = 5,
        shuffle: bool = True,
        random_state: int = 42
    ):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Optional[np.ndarray] = None
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        if isinstance(X, pd.DataFrame):
            indices = np.arange(len(X))
        else:
            indices = np.arange(len(X))

        if self.shuffle:
            np.random.seed(self.random_state)
            np.random.shuffle(indices)

        fold_size = len(indices) // self.n_splits

        splits = []

        for i in range(self.n_splits):
            if i < self.n_splits - 1:
                val_indices = indices[i * fold_size:(i + 1) * fold_size]
            else:
                val_indices = indices[i * fold_size:]

            train_indices = np.array([idx for idx in indices if idx not in val_indices])

            splits.append((train_indices, val_indices))

        return splits

    def get_n_splits(self) -> int:
        return self.n_splits


class StratifiedSplitter(CrossValidationSplitter):
    def split(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: np.ndarray
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        if isinstance(X, pd.DataFrame):
            indices = np.arange(len(X))
        else:
            indices = np.arange(len(X))

        unique_classes = np.unique(y)
        class_indices = {c: np.where(y == c)[0] for c in unique_classes}

        for c_indices in class_indices.values():
            if self.shuffle:
                np.random.seed(self.random_state)
                np.random.shuffle(c_indices)

        folds = [[] for _ in range(self.n_splits)]

        for c_indices in class_indices.values():
            fold_size = len(c_indices) // self.n_splits

            for i in range(self.n_splits):
                if i < self.n_splits - 1:
                    folds[i] = np.concatenate([folds[i], c_indices[i * fold_size:(i + 1) * fold_size]])
                else:
                    folds[i] = np.concatenate([folds[i], c_indices[i * fold_size:]])

        splits = []

        for i in range(self.n_splits):
            val_indices = folds[i]
            train_indices = np.array([idx for idx in indices if idx not in val_indices])

            splits.append((train_indices, val_indices))

        return splits


class DataQualityAnalyzer:
    def __init__(self):
        self.logger = logging.getLogger("DataQualityAnalyzer")

    def analyze_dataframe(self, df: pd.DataFrame) -> Dict[str, Any]:
        analysis = {
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
            'missing_values': df.isnull().sum().to_dict(),
            'missing_ratios': (df.isnull().sum() / len(df)).to_dict(),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / (1024 ** 2)
        }

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        analysis['numeric_summary'] = {}

        for col in numeric_cols:
            analysis['numeric_summary'][col] = {
                'mean': float(df[col].mean()),
                'std': float(df[col].std()),
                'min': float(df[col].min()),
                'max': float(df[col].max()),
                'median': float(df[col].median()),
                'q25': float(df[col].quantile(0.25)),
                'q75': float(df[col].quantile(0.75))
            }

        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        analysis['categorical_summary'] = {}

        for col in categorical_cols:
            value_counts = df[col].value_counts()
            analysis['categorical_summary'][col] = {
                'num_unique': int(df[col].nunique()),
                'top_values': value_counts.head(5).to_dict()
            }

        return analysis

    def detect_anomalies(
        self,
        df: pd.DataFrame,
        sensitivity: float = 3.0
    ) -> Dict[str, List[int]]:
        anomalies = {}

        numeric_cols = df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            outliers, _ = StatisticalValidator.detect_outliers(
                df[col].values,
                method="zscore",
                threshold=sensitivity
            )

            anomaly_indices = np.where(outliers)[0].tolist()

            if anomaly_indices:
                anomalies[col] = anomaly_indices

        return anomalies

    def generate_report(self, df: pd.DataFrame, output_path: str):
        analysis = self.analyze_dataframe(df)

        report = {
            'timestamp': datetime.now().isoformat(),
            'analysis': analysis
        }

        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)


class PipelineValidator:
    def __init__(self):
        self.validators = []
        self.logger = logging.getLogger("PipelineValidator")

    def add_validator(
        self,
        name: str,
        validator_fn: Callable,
        error_level: str = "error"
    ):
        self.validators.append({
            'name': name,
            'fn': validator_fn,
            'level': error_level
        })

    def validate(self, data: Any) -> ValidationResult:
        result = ValidationResult(is_valid=True)

        for validator in self.validators:
            try:
                validator_result = validator['fn'](data)

                if isinstance(validator_result, ValidationResult):
                    result.merge(validator_result)
                elif isinstance(validator_result, bool):
                    if not validator_result:
                        error_msg = f"Validator '{validator['name']}' failed"
                        if validator['level'] == 'error':
                            result.add_error(error_msg)
                        else:
                            result.add_warning(error_msg)

            except Exception as e:
                error_msg = f"Validator '{validator['name']}' raised exception: {str(e)}"
                result.add_error(error_msg)

        return result


def validate_dataset_integrity(
    dataset_path: str,
    schema: DataSchema,
    check_types: bool = True,
    check_ranges: bool = True,
    check_missing: bool = True
) -> ValidationResult:
    result = ValidationResult(is_valid=True)

    path = Path(dataset_path)

    if not path.exists():
        result.add_error(f"Dataset path does not exist: {dataset_path}")
        return result

    if path.suffix == '.csv':
        df = pd.read_csv(path)
    elif path.suffix == '.parquet':
        df = pd.read_parquet(path)
    elif path.suffix == '.json':
        df = pd.read_json(path)
    else:
        result.add_error(f"Unsupported file format: {path.suffix}")
        return result

    schema_validator = SchemaValidator(schema)
    result.merge(schema_validator.validate_dataframe(df))

    if check_missing:
        result.merge(DataIntegrityChecker.check_missing_values(df))

    if check_types:
        type_mapping = {}
        for col in schema.numeric_features:
            type_mapping[col] = 'float'
        for col in schema.categorical_features:
            type_mapping[col] = 'category'
        for col in schema.text_features:
            type_mapping[col] = 'string'

        if type_mapping:
            result.merge(DataIntegrityChecker.check_data_types(df, type_mapping))

    return result


def run_data_quality_check(
    batch: Dict[str, torch.Tensor],
    config: Dict[str, Any] = None
) -> ValidationResult:
    if config is None:
        config = {}

    validator = BatchValidator(config)

    result = validator.validate_batch(batch)

    return result
