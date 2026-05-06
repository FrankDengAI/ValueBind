"""
Visualization Utilities for ValueBind Analysis.

This module implements comprehensive visualization capabilities:
1. Training curves and loss visualization
2. Factor correlation heatmaps
3. Prediction error distributions
4. Confusion matrices
5. Cross-modal embedding visualization
6. Calibration curves
7. Feature importance plots
8. Attention weight visualization
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import json
from collections import defaultdict
import pandas as pd


class TrainingVisualizer:
    @staticmethod
    def plot_training_curves(
        metrics_history: Dict[str, List[float]],
        output_path: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 8)
    ) -> plt.Figure:
        fig, axes = plt.subplots(2, 2, figsize=figsize)

        axes = axes.flatten()

        if 'train_loss' in metrics_history:
            axes[0].plot(metrics_history['train_loss'], label='Train Loss', alpha=0.8)
        if 'val_loss' in metrics_history:
            axes[0].plot(metrics_history['val_loss'], label='Val Loss', alpha=0.8)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Loss Curves')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        if 'train_price_loss' in metrics_history:
            axes[1].plot(metrics_history['train_price_loss'], label='Train Price Loss', alpha=0.8)
        if 'val_price_loss' in metrics_history:
            axes[1].plot(metrics_history['val_price_loss'], label='Val Price Loss', alpha=0.8)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Price Loss (MAE)')
        axes[1].set_title('Price Prediction Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        if 'learning_rate' in metrics_history:
            axes[2].plot(metrics_history['learning_rate'], label='Learning Rate', color='orange')
            axes[2].set_xlabel('Step')
            axes[2].set_ylabel('Learning Rate')
            axes[2].set_title('Learning Rate Schedule')
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)

        if 'grad_norm' in metrics_history:
            axes[3].plot(metrics_history['grad_norm'], label='Gradient Norm', color='green', alpha=0.7)
            axes[3].set_xlabel('Step')
            axes[3].set_ylabel('Gradient Norm')
            axes[3].set_title('Gradient Norm')
            axes[3].legend()
            axes[3].grid(True, alpha=0.3)

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        return fig


class FactorVisualizer:
    @staticmethod
    def plot_factor_correlation_matrix(
        correlations: Dict[str, Dict[str, float]],
        factor_names: List[str],
        output_path: Optional[str] = None,
        figsize: Tuple[int, int] = (8, 6)
    ) -> plt.Figure:
        corr_matrix = np.zeros((len(factor_names), len(factor_names)))

        for i, name1 in enumerate(factor_names):
            for j, name2 in enumerate(factor_names):
                if name1 in correlations and 'correlation' in correlations[name1]:
                    corr_matrix[i, j] = correlations[name1]['correlation'].get(name2, 0.0)

        fig, ax = plt.subplots(figsize=figsize)

        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt='.3f',
            cmap='coolwarm',
            center=0,
            xticklabels=factor_names,
            yticklabels=factor_names,
            ax=ax,
            vmin=-1,
            vmax=1
        )

        ax.set_title('Factor Correlation Matrix')

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        return fig

    @staticmethod
    def plot_factor_distributions(
        factor_predictions: Dict[str, np.ndarray],
        factor_targets: np.ndarray,
        factor_names: List[str],
        output_path: Optional[str] = None,
        figsize: Tuple[int, int] = (15, 5)
    ) -> plt.Figure:
        fig, axes = plt.subplots(1, len(factor_names), figsize=figsize)

        if len(factor_names) == 1:
            axes = [axes]

        for i, name in enumerate(factor_names):
            pred = factor_predictions.get(name, np.zeros_like(factor_targets[:, i]))

            axes[i].scatter(factor_targets[:, i], pred, alpha=0.3, s=10)
            axes[i].plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect Prediction')
            axes[i].set_xlabel(f'True {name.title()} Score')
            axes[i].set_ylabel(f'Predicted {name.title()} Score')
            axes[i].set_title(f'{name.title()} Factor')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        return fig


class PredictionVisualizer:
    @staticmethod
    def plot_prediction_scatter(
        predictions: np.ndarray,
        targets: np.ndarray,
        title: str = "Predictions vs Targets",
        output_path: Optional[str] = None,
        figsize: Tuple[int, int] = (8, 8)
    ) -> plt.Figure:
        fig, ax = plt.subplots(figsize=figsize)

        ax.scatter(targets, predictions, alpha=0.3, s=20)

        min_val = min(targets.min(), predictions.min())
        max_val = max(targets.max(), predictions.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')

        ax.set_xlabel('True Values')
        ax.set_ylabel('Predicted Values')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        return fig

    @staticmethod
    def plot_error_distribution(
        predictions: np.ndarray,
        targets: np.ndarray,
        title: str = "Prediction Error Distribution",
        output_path: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 4)
    ) -> plt.Figure:
        errors = predictions - targets
        abs_errors = np.abs(errors)

        fig, axes = plt.subplots(1, 3, figsize=figsize)

        axes[0].hist(errors, bins=50, edgecolor='black', alpha=0.7)
        axes[0].axvline(x=0, color='r', linestyle='--', linewidth=2)
        axes[0].set_xlabel('Error')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Error Distribution (Signed)')
        axes[0].grid(True, alpha=0.3)

        axes[1].hist(abs_errors, bins=50, edgecolor='black', alpha=0.7, color='orange')
        axes[1].set_xlabel('Absolute Error')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Error Distribution (Absolute)')
        axes[1].grid(True, alpha=0.3)

        axes[2].scatter(targets, abs_errors, alpha=0.3, s=10)
        axes[2].axhline(y=np.mean(abs_errors), color='r', linestyle='--', linewidth=2, label=f'Mean: {np.mean(abs_errors):.2f}')
        axes[2].set_xlabel('True Value')
        axes[2].set_ylabel('Absolute Error')
        axes[2].set_title('Error vs True Value')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        return fig

    @staticmethod
    def plot_confusion_matrix(
        confusion_matrix: np.ndarray,
        class_names: List[str],
        title: str = "Confusion Matrix",
        output_path: Optional[str] = None,
        figsize: Tuple[int, int] = (8, 6)
    ) -> plt.Figure:
        fig, ax = plt.subplots(figsize=figsize)

        sns.heatmap(
            confusion_matrix,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            cbar_kws={'label': 'Count'}
        )

        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title(title)

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        return fig


class CalibrationVisualizer:
    @staticmethod
    def plot_calibration_curve(
        confidences: List[float],
        accuracies: List[float],
        counts: List[int],
        title: str = "Calibration Curve",
        output_path: Optional[str] = None,
        figsize: Tuple[int, int] = (8, 6)
    ) -> plt.Figure:
        fig, ax = plt.subplots(figsize=figsize)

        confidences = np.array(confidences)
        accuracies = np.array(accuracies)
        counts = np.array(counts)

        ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfect Calibration')

        valid_mask = counts > 0
        if valid_mask.sum() > 0:
            sorted_indices = np.argsort(confidences[valid_mask])
            sorted_conf = confidences[valid_mask][sorted_indices]
            sorted_acc = accuracies[valid_mask][sorted_indices]
            sorted_counts = counts[valid_mask][sorted_indices]

            ax.plot(sorted_conf, sorted_acc, 'o-', linewidth=2, markersize=8, label='Model Calibration')

            for i in range(len(sorted_conf)):
                ax.annotate(f'n={sorted_counts[i]}', (sorted_conf[i], sorted_acc[i]),
                           textcoords="offset points", xytext=(5, 5), fontsize=8)

        ax.set_xlabel('Confidence')
        ax.set_ylabel('Accuracy')
        ax.set_title(title)
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        return fig

    @staticmethod
    def plot_reliability_diagram(
        predictions: np.ndarray,
        targets: np.ndarray,
        num_bins: int = 10,
        title: str = "Reliability Diagram",
        output_path: Optional[str] = None,
        figsize: Tuple[int, int] = (8, 8)
    ) -> plt.Figure:
        bin_boundaries = np.linspace(0, 1, num_bins + 1)

        mean_confidences = []
        mean_accuracies = []
        bin_counts = []

        for i in range(num_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]

            if i == num_bins - 1:
                in_bin = (predictions >= bin_lower) | (predictions < bin_upper)
            else:
                in_bin = (predictions >= bin_lower) & (predictions < bin_upper)

            if in_bin.sum() > 0:
                mean_conf = predictions[in_bin].mean()
                mean_acc = (targets[in_bin] == (predictions[in_bin] > 0.5)).mean()

                mean_confidences.append(mean_conf)
                mean_accuracies.append(mean_acc)
                bin_counts.append(in_bin.sum())

        fig, ax = plt.subplots(figsize=figsize)

        ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfect Calibration')

        if mean_confidences:
            ax.plot(mean_confidences, mean_accuracies, 'o-', linewidth=2, markersize=8, label='Model')

        ax.fill_between([0, 1], [0, 0], [1, 1], alpha=0.1, color='gray')

        ax.set_xlabel('Average Confidence')
        ax.set_ylabel('Fraction of Positives')
        ax.set_title(title)
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        return fig


class EmbeddingVisualizer:
    @staticmethod
    def plot_embedding_clusters(
        embeddings: np.ndarray,
        labels: np.ndarray,
        label_names: Optional[List[str]] = None,
        title: str = "Embedding Clusters",
        output_path: Optional[str] = None,
        figsize: Tuple[int, int] = (10, 8)
    ) -> plt.Figure:
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE

        if embeddings.shape[1] > 50:
            pca = PCA(n_components=50)
            embeddings_reduced = pca.fit_transform(embeddings)
        else:
            embeddings_reduced = embeddings

        if embeddings_reduced.shape[1] > 2:
            tsne = TSNE(n_components=2, random_state=42)
            embeddings_2d = tsne.fit_transform(embeddings_reduced)
        else:
            embeddings_2d = embeddings_reduced[:, :2]

        fig, ax = plt.subplots(figsize=figsize)

        scatter = ax.scatter(
            embeddings_2d[:, 0],
            embeddings_2d[:, 1],
            c=labels,
            cmap='tab10',
            alpha=0.6,
            s=20
        )

        if label_names is not None:
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_ticks(range(len(label_names)))
            cbar.set_ticklabels(label_names)

        ax.set_xlabel('Dimension 1')
        ax.set_ylabel('Dimension 2')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        return fig

    @staticmethod
    def plot_cross_modal_alignment(
        visual_embeddings: np.ndarray,
        text_embeddings: np.ndarray,
        numeric_embeddings: np.ndarray,
        title: str = "Cross-Modal Embedding Alignment",
        output_path: Optional[str] = None,
        figsize: Tuple[int, int] = (15, 5)
    ) -> plt.Figure:
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE

        all_embeddings = np.concatenate([visual_embeddings, text_embeddings, numeric_embeddings], axis=0)

        if all_embeddings.shape[1] > 50:
            pca = PCA(n_components=50)
            all_embeddings = pca.fit_transform(all_embeddings)

        tsne = TSNE(n_components=2, random_state=42)
        embeddings_2d = tsne.fit_transform(all_embeddings)

        n_samples = visual_embeddings.shape[0]
        visual_2d = embeddings_2d[:n_samples]
        text_2d = embeddings_2d[n_samples:2*n_samples]
        numeric_2d = embeddings_2d[2*n_samples:]

        fig, axes = plt.subplots(1, 3, figsize=figsize)

        axes[0].scatter(visual_2d[:, 0], visual_2d[:, 1], c='blue', alpha=0.5, s=10)
        axes[0].set_title('Visual Embeddings')
        axes[0].grid(True, alpha=0.3)

        axes[1].scatter(text_2d[:, 0], text_2d[:, 1], c='green', alpha=0.5, s=10)
        axes[1].set_title('Text Embeddings')
        axes[1].grid(True, alpha=0.3)

        axes[2].scatter(numeric_2d[:, 0], numeric_2d[:, 1], c='red', alpha=0.5, s=10)
        axes[2].set_title('Numeric Embeddings')
        axes[2].grid(True, alpha=0.3)

        plt.suptitle(title)
        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        return fig


class AttentionVisualizer:
    @staticmethod
    def plot_attention_heatmap(
        attention_weights: np.ndarray,
        row_labels: Optional[List[str]] = None,
        col_labels: Optional[List[str]] = None,
        title: str = "Attention Weights",
        output_path: Optional[str] = None,
        figsize: Tuple[int, int] = (10, 8)
    ) -> plt.Figure:
        fig, ax = plt.subplots(figsize=figsize)

        sns.heatmap(
            attention_weights,
            cmap='viridis',
            xticklabels=col_labels or range(attention_weights.shape[1]),
            yticklabels=row_labels or range(attention_weights.shape[0]),
            ax=ax,
            cbar_kws={'label': 'Attention Weight'}
        )

        ax.set_title(title)
        ax.set_xlabel('Key')
        ax.set_ylabel('Query')

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        return fig

    @staticmethod
    def plot_modality_attention_weights(
        modality_weights: Dict[str, float],
        title: str = "Modality Attention Weights",
        output_path: Optional[str] = None,
        figsize: Tuple[int, int] = (8, 5)
    ) -> plt.Figure:
        fig, ax = plt.subplots(figsize=figsize)

        modalities = list(modality_weights.keys())
        weights = list(modality_weights.values())

        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        bars = ax.bar(modalities, weights, color=colors[:len(modalities)], alpha=0.8)

        for bar, weight in zip(bars, weights):
            height = bar.get_height()
            ax.annotate(f'{weight:.3f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom')

        ax.set_xlabel('Modality')
        ax.set_ylabel('Attention Weight')
        ax.set_title(title)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        return fig


class ComprehensiveVisualizer:
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.training_visualizer = TrainingVisualizer()
        self.factor_visualizer = FactorVisualizer()
        self.prediction_visualizer = PredictionVisualizer()
        self.calibration_visualizer = CalibrationVisualizer()
        self.embedding_visualizer = EmbeddingVisualizer()
        self.attention_visualizer = AttentionVisualizer()

    def save_training_curves(self, metrics_history: Dict[str, List[float]]) -> None:
        self.training_visualizer.plot_training_curves(
            metrics_history,
            output_path=str(self.output_dir / "training_curves.png")
        )

    def save_factor_analysis(
        self,
        factor_predictions: Dict[str, np.ndarray],
        factor_targets: np.ndarray,
        factor_names: List[str]
    ) -> None:
        self.factor_visualizer.plot_factor_distributions(
            factor_predictions,
            factor_targets,
            factor_names,
            output_path=str(self.output_dir / "factor_distributions.png")
        )

    def save_prediction_analysis(
        self,
        price_predictions: np.ndarray,
        price_targets: np.ndarray,
        grade_predictions: np.ndarray,
        grade_targets: np.ndarray,
        confusion_matrix: np.ndarray
    ) -> None:
        self.prediction_visualizer.plot_prediction_scatter(
            price_predictions,
            price_targets,
            title="Price Predictions vs Targets",
            output_path=str(self.output_dir / "price_scatter.png")
        )

        self.prediction_visualizer.plot_error_distribution(
            price_predictions,
            price_targets,
            title="Price Prediction Errors",
            output_path=str(self.output_dir / "price_errors.png")
        )

        self.prediction_visualizer.plot_confusion_matrix(
            confusion_matrix,
            class_names=[f"Grade {i}" for i in range(confusion_matrix.shape[0])],
            title="Grade Classification Confusion Matrix",
            output_path=str(self.output_dir / "grade_confusion.png")
        )

    def save_calibration_curves(
        self,
        confidences: List[float],
        accuracies: List[float],
        counts: List[int]
    ) -> None:
        self.calibration_visualizer.plot_calibration_curve(
            confidences,
            accuracies,
            counts,
            title="Grade Classification Calibration",
            output_path=str(self.output_dir / "calibration_curve.png")
        )

    def generate_dashboard(self, metrics_history: Dict[str, Any], metrics: Dict[str, Any]) -> None:
        dashboard_fig = plt.figure(figsize=(20, 12))

        ax1 = plt.subplot(3, 3, 1)
        if 'train_loss' in metrics_history:
            ax1.plot(metrics_history.get('train_loss', []), label='Train')
            ax1.plot(metrics_history.get('val_loss', []), label='Val')
            ax1.set_title('Loss Curves')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

        ax2 = plt.subplot(3, 3, 2)
        if 'price' in metrics:
            price_metrics = metrics['price']
            metric_names = ['mae', 'rmse', 'mape']
            metric_values = [price_metrics.get(m, 0) for m in metric_names]
            ax2.bar(metric_names, metric_values)
            ax2.set_title('Price Prediction Metrics')
            ax2.grid(True, alpha=0.3, axis='y')

        ax3 = plt.subplot(3, 3, 3)
        if 'grade' in metrics:
            grade_metrics = metrics['grade']
            metric_names = ['accuracy', 'f1_macro', 'precision_macro']
            metric_values = [grade_metrics.get(m, 0) for m in metric_names]
            ax3.bar(metric_names, metric_values)
            ax3.set_title('Grade Classification Metrics')
            ax3.set_ylim([0, 1])
            ax3.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        dashboard_fig.savefig(str(self.output_dir / "dashboard.png"), dpi=150, bbox_inches='tight')


def create_visualization_dashboard(
    metrics_history: Dict[str, List[float]],
    metrics: Dict[str, Any],
    output_dir: str
) -> None:
    visualizer = ComprehensiveVisualizer(output_dir)

    visualizer.save_training_curves(metrics_history)

    if 'factors' in metrics and 'factor_targets' in metrics:
        visualizer.save_factor_analysis(
            metrics.get('factor_predictions', {}),
            metrics['factor_targets'],
            ['cosmetic', 'functional', 'authenticity']
        )

    if 'price' in metrics:
        visualizer.save_prediction_analysis(
            metrics.get('price_predictions', np.array([])),
            metrics.get('price_targets', np.array([])),
            metrics.get('grade_predictions', np.array([])),
            metrics.get('grade_targets', np.array([])),
            np.array(metrics.get('grade', {}).get('confusion_matrix', [[0]]))
        )

    visualizer.generate_dashboard(metrics_history, metrics)
