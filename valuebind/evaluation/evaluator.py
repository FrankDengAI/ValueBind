"""
Comprehensive Evaluation Metrics and Analysis for ValueBind.

This module implements:
1. Multi-task evaluation metrics (price, grade, factors)
2. Regression metrics (MAE, MSE, RMSE, MAPE, R2)
3. Classification metrics (accuracy, F1, precision, recall)
4. Factor correlation analysis
5. Calibration analysis for probabilities
6. Cross-modal consistency evaluation
7. Error analysis and breakdown
8. Statistical significance testing
9. Benchmark comparison utilities
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
from collections import defaultdict
import json
from pathlib import Path
import scipy.stats as stats
from scipy.optimize import minimize
import warnings


@dataclass
class EvaluationConfig:
    compute_confidence_intervals: bool = True
    confidence_level: float = 0.95
    num_bootstrap_samples: int = 1000
    compute_calibration: bool = True
    num_calibration_bins: int = 10
    compute_factor_correlation: bool = True
    compute_cross_modal_consistency: bool = True
    save_predictions: bool = True
    detailed_error_analysis: bool = True
    compute_percentile_errors: bool = True
    stratification_key: Optional[str] = None


@dataclass
class MetricResult:
    name: str
    value: float
    std: Optional[float] = None
    ci_lower: Optional[float] = None
    ci_upper: Optional[float] = None
    p_value: Optional[float] = None


class RegressionMetrics:
    def __init__(self):
        pass

    @staticmethod
    def mae(predictions: torch.Tensor, targets: torch.Tensor) -> float:
        return torch.abs(predictions - targets).mean().item()

    @staticmethod
    def mse(predictions: torch.Tensor, targets: torch.Tensor) -> float:
        return torch.pow(predictions - targets, 2).mean().item()

    @staticmethod
    def rmse(predictions: torch.Tensor, targets: torch.Tensor) -> float:
        return torch.sqrt(torch.pow(predictions - targets, 2).mean()).item()

    @staticmethod
    def mape(predictions: torch.Tensor, targets: torch.Tensor, epsilon: float = 1e-8) -> float:
        return (torch.abs(predictions - targets) / (targets.abs() + epsilon) * 100).mean().item()

    @staticmethod
    def smape(predictions: torch.Tensor, targets: torch.Tensor, epsilon: float = 1e-8) -> float:
        numerator = torch.abs(predictions - targets)
        denominator = (torch.abs(predictions) + torch.abs(targets)) / 2 + epsilon
        return (numerator / denominator * 100).mean().item()

    @staticmethod
    def r2_score(predictions: torch.Tensor, targets: torch.Tensor) -> float:
        ss_res = torch.pow(targets - predictions, 2).sum()
        ss_tot = torch.pow(targets - targets.mean(), 2).sum()
        return (1 - ss_res / (ss_tot + 1e-8)).item()

    @staticmethod
    def explained_variance(predictions: torch.Tensor, targets: torch.Tensor) -> float:
        var_pred = predictions.var()
        var_res = (targets - predictions).var()
        return (1 - var_res / (var_pred + 1e-8)).item()

    @staticmethod
    def median_absolute_error(predictions: torch.Tensor, targets: torch.Tensor) -> float:
        return torch.median(torch.abs(predictions - targets)).item()

    @staticmethod
    def compute_all(predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        return {
            'mae': RegressionMetrics.mae(predictions, targets),
            'mse': RegressionMetrics.mse(predictions, targets),
            'rmse': RegressionMetrics.rmse(predictions, targets),
            'mape': RegressionMetrics.mape(predictions, targets),
            'smape': RegressionMetrics.smape(predictions, targets),
            'r2': RegressionMetrics.r2_score(predictions, targets),
            'explained_variance': RegressionMetrics.explained_variance(predictions, targets),
            'median_ae': RegressionMetrics.median_absolute_error(predictions, targets)
        }


class ClassificationMetrics:
    def __init__(self):
        pass

    @staticmethod
    def accuracy(predictions: torch.Tensor, targets: torch.Tensor) -> float:
        return (predictions == targets).float().mean().item()

    @staticmethod
    def top_k_accuracy(predictions: torch.Tensor, targets: torch.Tensor, k: int = 3) -> float:
        batch_size = targets.size(0)
        _, top_k_preds = predictions.topk(k, dim=-1)
        targets_expanded = targets.unsqueeze(-1).expand_as(top_k_preds)
        return (top_k_preds == targets_expanded).any(dim=-1).float().mean().item()

    @staticmethod
    def precision(predictions: torch.Tensor, targets: torch.Tensor, average: str = 'macro') -> float:
        return ClassificationMetrics._compute_precision_recall_f1(predictions, targets, average)['precision']

    @staticmethod
    def recall(predictions: torch.Tensor, targets: torch.Tensor, average: str = 'macro') -> float:
        return ClassificationMetrics._compute_precision_recall_f1(predictions, targets, average)['recall']

    @staticmethod
    def f1_score(predictions: torch.Tensor, targets: torch.Tensor, average: str = 'macro') -> float:
        return ClassificationMetrics._compute_precision_recall_f1(predictions, targets, average)['f1']

    @staticmethod
    def _compute_precision_recall_f1(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        average: str = 'macro'
    ) -> Dict[str, float]:
        num_classes = predictions.max().item() + 1
        targets_np = targets.cpu().numpy()
        predictions_np = predictions.cpu().numpy()

        results = {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

        per_class_metrics = []
        for c in range(num_classes):
            true_positive = ((predictions_np == c) & (targets_np == c)).sum()
            false_positive = ((predictions_np == c) & (targets_np != c)).sum()
            false_negative = ((predictions_np != c) & (targets_np == c)).sum()

            precision = true_positive / (true_positive + false_positive + 1e-8)
            recall = true_positive / (true_positive + false_negative + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)

            per_class_metrics.append({
                'precision': precision,
                'recall': recall,
                'f1': f1
            })

        if average == 'macro':
            for key in ['precision', 'recall', 'f1']:
                values = [m[key] for m in per_class_metrics]
                results[key] = sum(values) / len(values)
        elif average == 'micro':
            tp_total = sum([((predictions_np == c) & (targets_np == c)).sum() for c in range(num_classes)])
            fp_total = sum([((predictions_np == c) & (targets_np != c)).sum() for c in range(num_classes)])
            fn_total = sum([((predictions_np != c) & (targets_np == c)).sum() for c in range(num_classes)])

            results['precision'] = tp_total / (tp_total + fp_total + 1e-8)
            results['recall'] = tp_total / (tp_total + fn_total + 1e-8)
            results['f1'] = 2 * results['precision'] * results['recall'] / (results['precision'] + results['recall'] + 1e-8)

        return results

    @staticmethod
    def confusion_matrix(predictions: torch.Tensor, targets: torch.Tensor) -> np.ndarray:
        num_classes = predictions.max().item() + 1
        conf_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

        targets_np = targets.cpu().numpy()
        predictions_np = predictions.cpu().numpy()

        for t, p in zip(targets_np, predictions_np):
            conf_matrix[t, p] += 1

        return conf_matrix

    @staticmethod
    def compute_all(predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        return {
            'accuracy': ClassificationMetrics.accuracy(predictions, targets),
            'precision_macro': ClassificationMetrics.precision(predictions, targets, 'macro'),
            'recall_macro': ClassificationMetrics.recall(predictions, targets, 'macro'),
            'f1_macro': ClassificationMetrics.f1_score(predictions, targets, 'macro'),
            'precision_micro': ClassificationMetrics.precision(predictions, targets, 'micro'),
            'recall_micro': ClassificationMetrics.recall(predictions, targets, 'micro'),
            'f1_micro': ClassificationMetrics.f1_score(predictions, targets, 'micro')
        }


class FactorAnalysis:
    @staticmethod
    def compute_factor_correlations(
        factor_predictions: Dict[str, torch.Tensor],
        factor_targets: torch.Tensor,
        factor_names: List[str]
    ) -> Dict[str, Dict[str, float]]:
        correlations = {}

        target_np = factor_targets.cpu().numpy()

        for i, name in enumerate(factor_names):
            if name in factor_predictions:
                pred_np = factor_predictions[name].cpu().numpy()
                corr, p_value = stats.pearsonr(pred_np, target_np[:, i])
                correlations[name] = {
                    'pearson_correlation': corr,
                    'p_value': p_value,
                    'significant': p_value < 0.05
                }

                spearman_corr, spearman_p = stats.spearmanr(pred_np, target_np[:, i])
                correlations[name]['spearman_correlation'] = spearman_corr
                correlations[name]['spearman_p_value'] = spearman_p

        return correlations

    @staticmethod
    def compute_factor_separability(
        factor_predictions: Dict[str, torch.Tensor],
        factor_names: List[str]
    ) -> float:
        embeddings = []
        for name in factor_names:
            if name in factor_predictions:
                embeddings.append(factor_predictions[name].cpu().numpy())

        if len(embeddings) < 2:
            return 0.0

        embeddings_matrix = np.stack(embeddings, axis=0)

        correlation_matrix = np.corrcoef(embeddings_matrix)

        mask = np.ones_like(correlation_matrix, dtype=bool)
        np.fill_diagonal(mask, False)

        off_diag_correlations = correlation_matrix[mask]

        separability = 1.0 - np.abs(off_diag_correlations).mean()

        return separability

    @staticmethod
    def compute_monotonicity_score(
        factor_predictions: Dict[str, torch.Tensor],
        factor_targets: torch.Tensor,
        factor_names: List[str]
    ) -> Dict[str, float]:
        monotonicity_scores = {}

        for i, name in enumerate(factor_names):
            if name in factor_predictions:
                pred_np = factor_predictions[name].cpu().numpy()
                target_np = factor_targets[:, i].cpu().numpy()

                sorted_indices = np.argsort(target_np)
                sorted_preds = pred_np[sorted_indices]

                n = len(sorted_preds)
                violations = np.sum(sorted_preds[1:] < sorted_preds[:-1])

                monotonicity = 1.0 - (violations / (n - 1 + 1e-8))
                monotonicity_scores[name] = monotonicity

        return monotonicity_scores


class CalibrationAnalysis:
    @staticmethod
    def compute_expected_calibration_error(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        num_bins: int = 10
    ) -> float:
        bin_boundaries = torch.linspace(0, 1, num_bins + 1)

        ece = 0.0
        total_samples = predictions.size(0)

        for i in range(num_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]

            in_bin = (predictions >= bin_lower) & (predictions < bin_upper)
            if i == num_bins - 1:
                in_bin = in_bin | (predictions >= bin_lower)

            if in_bin.sum() > 0:
                bin_accuracy = (targets[in_bin] == predictions[in_bin]).float().mean()
                bin_confidence = predictions[in_bin].mean()

                ece += (in_bin.sum().item() / total_samples) * torch.abs(bin_accuracy - bin_confidence).item()

        return ece

    @staticmethod
    def compute_maximum_calibration_error(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        num_bins: int = 10
    ) -> float:
        bin_boundaries = torch.linspace(0, 1, num_bins + 1)

        mce = 0.0

        for i in range(num_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]

            in_bin = (predictions >= bin_lower) & (predictions < bin_upper)
            if i == num_bins - 1:
                in_bin = in_bin | (predictions >= bin_lower)

            if in_bin.sum() > 0:
                bin_accuracy = (targets[in_bin] == predictions[in_bin]).float().mean()
                bin_confidence = predictions[in_bin].mean()

                mce = max(mce, torch.abs(bin_accuracy - bin_confidence).item())

        return mce

    @staticmethod
    def compute_calibration_curve(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        num_bins: int = 10
    ) -> Tuple[List[float], List[float], List[float]]:
        bin_boundaries = torch.linspace(0, 1, num_bins + 1)

        accuracies = []
        confidences = []
        counts = []

        for i in range(num_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]

            in_bin = (predictions >= bin_lower) & (predictions < bin_upper)
            if i == num_bins - 1:
                in_bin = in_bin | (predictions >= bin_lower)

            if in_bin.sum() > 0:
                bin_accuracy = (targets[in_bin] == predictions[in_bin]).float().mean().item()
                bin_confidence = predictions[in_bin].mean().item()

                accuracies.append(bin_accuracy)
                confidences.append(bin_confidence)
                counts.append(in_bin.sum().item())

        return confidences, accuracies, counts


class CrossModalConsistency:
    @staticmethod
    def compute_modality_agreement(
        visual_predictions: torch.Tensor,
        text_predictions: torch.Tensor,
        numeric_predictions: torch.Tensor,
        threshold: float = 0.1
    ) -> float:
        visual_diff = torch.abs(visual_predictions - text_predictions)
        text_diff = torch.abs(text_predictions - numeric_predictions)
        numeric_diff = torch.abs(numeric_predictions - visual_predictions)

        agreement = (
            (visual_diff < threshold).float() +
            (text_diff < threshold).float() +
            (numeric_diff < threshold).float()
        ) / 3.0

        return agreement.mean().item()

    @staticmethod
    def compute_pairwise_correlation(
        embeddings_dict: Dict[str, torch.Tensor]
    ) -> Dict[Tuple[str, str], float]:
        correlations = {}

        keys = list(embeddings_dict.keys())
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                key1, key2 = keys[i], keys[j]

                emb1 = embeddings_dict[key1].cpu().numpy()
                emb2 = embeddings_dict[key2].cpu().numpy()

                corr, _ = stats.pearsonr(emb1.flatten(), emb2.flatten())
                correlations[(key1, key2)] = corr

        return correlations


class ErrorAnalysis:
    @staticmethod
    def compute_percentile_errors(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        percentiles: List[int] = None
    ) -> Dict[str, float]:
        if percentiles is None:
            percentiles = [50, 75, 90, 95, 99]

        errors = torch.abs(predictions - targets).cpu().numpy()

        results = {}
        for p in percentiles:
            results[f'p{p}'] = float(np.percentile(errors, p))

        return results

    @staticmethod
    def compute_error_by_range(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        num_ranges: int = 5
    ) -> Dict[str, Dict[str, float]]:
        target_ranges = torch.linspace(targets.min(), targets.max(), num_ranges + 1)

        results = {}
        for i in range(num_ranges):
            range_lower = target_ranges[i]
            range_upper = target_ranges[i + 1]

            in_range = (targets >= range_lower) & (targets < range_upper)
            if i == num_ranges - 1:
                in_range = in_range | (targets >= range_lower)

            if in_range.sum() > 0:
                range_errors = torch.abs(predictions[in_range] - targets[in_range])
                results[f'range_{i}'] = {
                    'mean_error': range_errors.mean().item(),
                    'std_error': range_errors.std().item(),
                    'count': in_range.sum().item()
                }

        return results

    @staticmethod
    def identify_outliers(
        predictions: torch.Tensor,
        targets: torch.Tensor,
        threshold: float = 3.0
    ) -> Tuple[torch.Tensor, List[int]]:
        errors = torch.abs(predictions - targets)
        mean_error = errors.mean()
        std_error = errors.std()

        outlier_mask = errors > (mean_error + threshold * std_error)
        outlier_indices = torch.where(outlier_mask)[0].tolist()

        return outlier_mask, outlier_indices


class BootstrapConfidenceIntervals:
    @staticmethod
    def compute_confidence_interval(
        data: torch.Tensor,
        metric_func: Callable,
        num_samples: int = 1000,
        confidence_level: float = 0.95
    ) -> Tuple[float, float, float]:
        data_np = data.cpu().numpy()
        n = len(data_np)

        bootstrap_scores = []
        for _ in range(num_samples):
            sample_indices = np.random.choice(n, n, replace=True)
            sample = torch.tensor(data_np[sample_indices])
            score = metric_func(sample)
            bootstrap_scores.append(score)

        bootstrap_scores = np.array(bootstrap_scores)

        alpha = 1 - confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100

        ci_lower = np.percentile(bootstrap_scores, lower_percentile)
        ci_upper = np.percentile(bootstrap_scores, upper_percentile)

        mean_score = np.mean(bootstrap_scores)
        std_score = np.std(bootstrap_scores)

        return mean_score, ci_lower, ci_upper


class ValueBindEvaluator:
    def __init__(
        self,
        model: torch.nn.Module,
        config: EvaluationConfig = None,
        device: torch.device = None
    ):
        self.model = model
        self.config = config or EvaluationConfig()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.to(self.device)
        self.model.eval()

        self.regression_metrics = RegressionMetrics()
        self.classification_metrics = ClassificationMetrics()

        self.all_predictions = defaultdict(list)
        self.all_targets = defaultdict(list)
        self.all_embeddings = defaultdict(list)

    def reset(self):
        self.all_predictions.clear()
        self.all_targets.clear()
        self.all_embeddings.clear()

    @torch.no_grad()
    def evaluate_batch(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        images = batch.get('images')
        input_ids = batch.get('input_ids')
        attention_mask = batch.get('attention_mask')
        numeric_features = batch.get('numeric_features')

        if images is not None:
            images = images.to(self.device)
        if input_ids is not None:
            input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        if numeric_features is not None:
            numeric_features = numeric_features.to(self.device)

        outputs = self.model(
            images=images,
            input_ids=input_ids,
            attention_mask=attention_mask,
            numeric_features=numeric_features
        )

        return outputs

    @torch.no_grad()
    def evaluate(self, dataloader: Any) -> Dict[str, Any]:
        self.reset()

        for batch in dataloader:
            outputs = self.evaluate_batch(batch)

            price_pred = outputs.get('price', torch.zeros(batch['price_targets'].size()))
            grade_pred = outputs.get('predicted_grade', torch.zeros(batch['grade_targets'].size(), dtype=torch.long))
            factor_preds = outputs.get('factor_probs', {})

            price_targets = batch['price_targets'].to(self.device)
            grade_targets = batch['grade_targets'].to(self.device)
            factor_targets = batch['factor_targets'].to(self.device)

            self.all_predictions['price'].append(price_pred.cpu())
            self.all_predictions['grade'].append(grade_pred.cpu())
            self.all_targets['price'].append(price_targets.cpu())
            self.all_targets['grade'].append(grade_targets.cpu())

            for key in factor_preds:
                if key not in self.all_predictions:
                    self.all_predictions[key] = []
                self.all_predictions[key].append(factor_preds[key].cpu())

            self.all_targets['factor_targets'] = self.all_targets.get('factor_targets', [])
            self.all_targets['factor_targets'].append(factor_targets.cpu())

            if 'embeddings' in outputs:
                for emb_key, emb in outputs['embeddings'].items():
                    if emb_key not in self.all_embeddings:
                        self.all_embeddings[emb_key] = []
                    self.all_embeddings[emb_key].append(emb.cpu())

        return self.compute_metrics()

    def compute_metrics(self) -> Dict[str, Any]:
        metrics = {}

        price_preds = torch.cat(self.all_predictions['price'])
        price_targets = torch.cat(self.all_targets['price'])
        metrics['price'] = RegressionMetrics.compute_all(price_preds, price_targets)

        if self.config.compute_percentile_errors:
            metrics['price']['percentile_errors'] = ErrorAnalysis.compute_percentile_errors(
                price_preds, price_targets
            )

        grade_preds = torch.cat(self.all_predictions['grade'])
        grade_targets = torch.cat(self.all_targets['grade'])
        metrics['grade'] = ClassificationMetrics.compute_all(grade_preds, grade_targets)
        metrics['grade']['confusion_matrix'] = ClassificationMetrics.confusion_matrix(
            grade_preds, grade_targets
        ).tolist()

        factor_targets = torch.cat(self.all_targets['factor_targets'])
        factor_names = ['cosmetic', 'functional', 'authenticity']
        factor_predictions = {name: torch.cat(self.all_predictions[name])
                              for name in factor_names if name in self.all_predictions}

        metrics['factors'] = {}
        if self.config.compute_factor_correlation:
            metrics['factors']['correlations'] = FactorAnalysis.compute_factor_correlations(
                factor_predictions, factor_targets, factor_names
            )
            metrics['factors']['separability'] = FactorAnalysis.compute_factor_separability(
                factor_predictions, factor_names
            )
            metrics['factors']['monotonicity'] = FactorAnalysis.compute_monotonicity_score(
                factor_predictions, factor_targets, factor_names
            )

        if self.config.compute_cross_modal_consistency and len(self.all_embeddings) > 1:
            embeddings_dict = {k: torch.cat(v) for k, v in self.all_embeddings.items()}
            metrics['cross_modal'] = {
                'pairwise_correlations': CrossModalConsistency.compute_pairwise_correlation(embeddings_dict)
            }

        return metrics

    def generate_report(self, output_dir: str = None) -> str:
        metrics = self.compute_metrics()

        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("ValueBind Evaluation Report")
        report_lines.append("=" * 60)

        report_lines.append("\n" + "-" * 40)
        report_lines.append("Price Prediction Metrics")
        report_lines.append("-" * 40)
        for metric_name, value in metrics['price'].items():
            if metric_name != 'percentile_errors':
                report_lines.append(f"  {metric_name.upper()}: {value:.4f}")
            else:
                report_lines.append(f"  Percentile Errors:")
                for p_name, p_value in value.items():
                    report_lines.append(f"    {p_name}: {p_value:.4f}")

        report_lines.append("\n" + "-" * 40)
        report_lines.append("Grade Classification Metrics")
        report_lines.append("-" * 40)
        for metric_name, value in metrics['grade'].items():
            if metric_name != 'confusion_matrix':
                report_lines.append(f"  {metric_name.upper()}: {value:.4f}")

        if 'factors' in metrics:
            report_lines.append("\n" + "-" * 40)
            report_lines.append("Factor Analysis")
            report_lines.append("-" * 40)
            if 'correlations' in metrics['factors']:
                for factor_name, corr_data in metrics['factors']['correlations'].items():
                    report_lines.append(f"  {factor_name.upper()}:")
                    report_lines.append(f"    Pearson: {corr_data['pearson_correlation']:.4f}")
                    report_lines.append(f"    Spearman: {corr_data['spearman_correlation']:.4f}")

        if 'cross_modal' in metrics:
            report_lines.append("\n" + "-" * 40)
            report_lines.append("Cross-Modal Consistency")
            report_lines.append("-" * 40)
            for (mod1, mod2), corr in metrics['cross_modal']['pairwise_correlations'].items():
                report_lines.append(f"  {mod1} - {mod2}: {corr:.4f}")

        report = "\n".join(report_lines)

        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            with open(output_path / "evaluation_report.txt", "w") as f:
                f.write(report)

            with open(output_path / "metrics.json", "w") as f:
                json.dump(metrics, f, indent=2)

        return report


def evaluate_model(
    model: torch.nn.Module,
    dataloader: Any,
    device: torch.device = None,
    config: EvaluationConfig = None
) -> Dict[str, Any]:
    evaluator = ValueBindEvaluator(model, config, device)
    return evaluator.evaluate(dataloader)


def compare_models(
    models: Dict[str, torch.nn.Module],
    dataloader: Any,
    device: torch.device = None
) -> Dict[str, Dict[str, Any]]:
    results = {}

    for model_name, model in models.items():
        evaluator = ValueBindEvaluator(model, device=device)
        metrics = evaluator.evaluate(dataloader)
        results[model_name] = metrics

    return results
