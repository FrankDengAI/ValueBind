"""
Model Interpretation and Explainability for ValueBind.

This module implements:
1. Attention visualization
2. Feature importance analysis
3. Gradient-based saliency methods
4. SHAP values for model explanations
5. Counterfactual explanations
6. Concept-based explanations
7. Modality attribution
8. Decision path analysis
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json


@dataclass
class ExplanationResult:
    importance_scores: Dict[str, torch.Tensor]
    visualizations: Dict[str, Any] = None
    textual_explanation: str = ""
    metadata: Dict[str, Any] = None


class GradientAnalyzer:
    def __init__(self, model: nn.Module):
        self.model = model
        self.model.eval()

    def compute_gradients(
        self,
        inputs: Dict[str, torch.Tensor],
        target: torch.Tensor,
        loss_fn: Callable = None
    ) -> Dict[str, torch.Tensor]:
        self.model.zero_grad()

        for key, input_tensor in inputs.items():
            if input_tensor is not None and input_tensor.requires_grad:
                input_tensor.requires_grad_(True)

        outputs = self.model(**inputs)

        if loss_fn is None:
            if isinstance(target, torch.Tensor):
                loss = F.mse_loss(outputs['price'], target)
            else:
                loss = outputs.get('loss', 0)
        else:
            loss = loss_fn(outputs, target)

        loss.backward()

        gradients = {}

        for key, input_tensor in inputs.items():
            if input_tensor is not None and input_tensor.grad is not None:
                gradients[key] = input_tensor.grad.clone()

        return gradients

    def integrated_gradients(
        self,
        inputs: Dict[str, torch.Tensor],
        baseline: Optional[Dict[str, torch.Tensor]] = None,
        num_steps: int = 50,
        target: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        if baseline is None:
            baseline = {
                key: torch.zeros_like(val)
                for key, val in inputs.items()
            }

        scaled_inputs = {
            key: baseline[key] + (inputs[key] - baseline[key]) * (i / num_steps)
            for key in inputs.keys()
        }

        gradients = []

        for i in range(num_steps):
            step_inputs = {key: val.detach().requires_grad_(True) for key, val in scaled_inputs.items()}

            outputs = self.model(**step_inputs)

            if target is not None:
                loss = F.mse_loss(outputs['price'], target)
            else:
                loss = outputs['price'].mean()

            self.model.zero_grad()
            loss.backward()

            step_gradients = {
                key: step_inputs[key].grad.clone()
                for key in step_inputs.keys()
                if step_inputs[key].grad is not None
            }

            gradients.append(step_gradients)

        integrated_grads = {}

        for key in inputs.keys():
            grads = [g[key] for g in gradients if key in g]

            if grads:
                avg_grads = torch.stack(grads).mean(dim=0)
                integrated_grads[key] = (inputs[key] - baseline[key]) * avg_grads

        return integrated_grads


class AttentionAnalyzer:
    @staticmethod
    def extract_attention_weights(model: nn.Module) -> Dict[str, torch.Tensor]:
        attention_weights = {}

        for name, module in model.named_modules():
            if 'attention' in name.lower():
                if hasattr(module, 'attention_weights'):
                    attention_weights[name] = module.attention_weights
                elif hasattr(module, 'attn'):
                    attention_weights[name] = module.attn

        return attention_weights

    @staticmethod
    def visualize_attention(
        attention_matrix: np.ndarray,
        row_labels: Optional[List[str]] = None,
        col_labels: Optional[List[str]] = None,
        output_path: Optional[str] = None,
        figsize: Tuple[int, int] = (10, 8)
    ) -> plt.Figure:
        fig, ax = plt.subplots(figsize=figsize)

        sns.heatmap(
            attention_matrix,
            cmap='viridis',
            xticklabels=col_labels or range(attention_matrix.shape[1]),
            yticklabels=row_labels or range(attention_matrix.shape[0]),
            ax=ax,
            cbar_kws={'label': 'Attention Weight'}
        )

        ax.set_title('Attention Visualization')

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')

        return fig


class FeatureImportance:
    def __init__(self, model: nn.Module):
        self.model = model

    def compute_permutation_importance(
        self,
        dataloader: Any,
        metric_fn: Callable,
        num_trials: int = 10
    ) -> Dict[str, float]:
        baseline_metric = self._compute_baseline_metric(dataloader, metric_fn)

        importances = {}

        for name, param in self.model.named_parameters():
            if param.requires_grad and param.dim() > 1:
                original_values = param.data.clone()

                trial_metrics = []

                for _ in range(num_trials):
                    noise = torch.randn_like(param) * param.std()
                    param.data = original_values + noise

                    metric = self._compute_baseline_metric(dataloader, metric_fn)
                    trial_metrics.append(metric)

                importance = np.mean(trial_metrics) - baseline_metric

                importances[name] = importance

                param.data = original_values

        return importances

    def _compute_baseline_metric(
        self,
        dataloader: Any,
        metric_fn: Callable
    ) -> float:
        self.model.eval()

        metrics = []

        with torch.no_grad():
            for batch in dataloader:
                inputs = {
                    'images': batch.get('images'),
                    'input_ids': batch.get('input_ids'),
                    'attention_mask': batch.get('attention_mask'),
                    'numeric_features': batch.get('numeric_features')
                }

                outputs = self.model(**inputs)

                metric = metric_fn(outputs, batch)
                metrics.append(metric)

        return np.mean(metrics)

    def compute_layerwise_importance(
        self,
        inputs: Dict[str, torch.Tensor],
        target: torch.Tensor
    ) -> Dict[str, float]:
        importances = {}

        hooks = []

        def hook_fn(name):
            def forward_hook(module, input, output):
                if isinstance(output, torch.Tensor):
                    importances[name] = output.abs().mean().item()
            return forward_hook

        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d, nn.LayerNorm)):
                hook = module.register_forward_hook(hook_fn(name))
                hooks.append(hook)

        outputs = self.model(**inputs)
        loss = F.mse_loss(outputs['price'], target)
        loss.backward()

        for hook in hooks:
            hook.remove()

        return importances


class SHAPExplainer:
    def __init__(self, model: nn.Module, background_data: Any = None):
        self.model = model
        self.model.eval()
        self.background_data = background_data

    def explain_instance(
        self,
        instance: Dict[str, torch.Tensor],
        num_samples: int = 100
    ) -> Dict[str, np.ndarray]:
        self.model.eval()

        shap_values = {}

        for key, value in instance.items():
            if isinstance(value, torch.Tensor) and value.requires_grad:
                baseline = torch.zeros_like(value)

                step_size = (value - baseline) / num_samples

                feature_attributions = []

                current_baseline = baseline

                for i in range(num_samples):
                    perturbed = current_baseline + step_size

                    perturbed.requires_grad_(True)

                    outputs = self.model(**{key: perturbed for key in instance.keys()})

                    if 'price' in outputs:
                        grad = torch.autograd.grad(
                            outputs['price'].sum(),
                            perturbed,
                            retain_graph=True
                        )[0]

                        feature_attributions.append(grad)

                    current_baseline = perturbed

                if feature_attributions:
                    shap_values[key] = torch.stack(feature_attributions).mean(dim=0).cpu().numpy()

        return shap_values

    def explain_prediction(
        self,
        instance: Dict[str, torch.Tensor],
        baseline: Optional[Dict[str, torch.Tensor]] = None
    ) -> ExplanationResult:
        shap_values = self.explain_instance(instance)

        visualizations = {}

        for key, values in shap_values.items():
            if isinstance(values, np.ndarray) and len(values.shape) <= 2:
                fig, ax = plt.subplots(figsize=(8, 6))
                sns.heatmap(values, ax=ax, cmap='coolwarm', center=0)
                visualizations[key] = fig

        return ExplanationResult(
            importance_scores={k: torch.from_numpy(v) for k, v in shap_values.items()},
            visualizations=visualizations
        )


class ModalityAttributor:
    def __init__(self, model: nn.Module):
        self.model = model

    def compute_modality_importance(
        self,
        batch: Dict[str, torch.Tensor],
        target: torch.Tensor
    ) -> Dict[str, float]:
        self.model.eval()

        modalities = ['images', 'input_ids', 'numeric_features']

        full_inputs = {
            'images': batch.get('images'),
            'input_ids': batch.get('input_ids'),
            'attention_mask': batch.get('attention_mask'),
            'numeric_features': batch.get('numeric_features')
        }

        full_outputs = self.model(**full_inputs)
        full_loss = F.mse_loss(full_outputs['price'], target)

        importance = {}

        for modality in modalities:
            if full_inputs[modality] is None:
                importance[modality] = 0.0
                continue

            masked_inputs = full_inputs.copy()
            masked_inputs[modality] = torch.zeros_like(masked_inputs[modality])

            masked_outputs = self.model(**masked_inputs)
            masked_loss = F.mse_loss(masked_outputs['price'], target)

            importance[modality] = (full_loss - masked_loss).item()

        return importance

    def compute_cross_modal_interactions(
        self,
        batch: Dict[str, torch.Tensor],
        target: torch.Tensor
    ) -> Dict[Tuple[str, str], float]:
        modalities = ['images', 'input_ids', 'numeric_features']

        full_inputs = {
            'images': batch.get('images'),
            'input_ids': batch.get('input_ids'),
            'attention_mask': batch.get('attention_mask'),
            'numeric_features': batch.get('numeric_features')
        }

        full_outputs = self.model(**full_inputs)
        full_loss = F.mse_loss(full_outputs['price'], target)

        interactions = {}

        for i, mod1 in enumerate(modalities):
            for mod2 in modalities[i+1:]:
                if full_inputs[mod1] is None or full_inputs[mod2] is None:
                    continue

                masked_inputs = full_inputs.copy()
                masked_inputs[mod1] = torch.zeros_like(masked_inputs[mod1])
                masked_inputs[mod2] = torch.zeros_like(masked_inputs[mod2])

                masked_outputs = self.model(**masked_inputs)
                masked_loss = F.mse_loss(masked_outputs['price'], target)

                interactions[(mod1, mod2)] = (full_loss - masked_loss).item()

        return interactions


class CounterfactualExplainer:
    def __init__(self, model: nn.Module):
        self.model = model

    def find_counterfactuals(
        self,
        instance: Dict[str, torch.Tensor],
        target_prediction: float,
        num_candidates: int = 10,
        distance_threshold: float = 0.1
    ) -> List[Dict[str, torch.Tensor]]:
        self.model.eval()

        counterfactuals = []

        original_output = self.model(**instance)['price'].item()

        for _ in range(num_candidates):
            perturbed_instance = {}

            for key, value in instance.items():
                if isinstance(value, torch.Tensor):
                    noise = torch.randn_like(value) * distance_threshold
                    perturbed_instance[key] = torch.clamp(value + noise, 0, 1)
                else:
                    perturbed_instance[key] = value

            perturbed_output = self.model(**perturbed_instance)['price'].item()

            if (target_prediction > original_output and perturbed_output > original_output) or \
               (target_prediction < original_output and perturbed_output < original_output):
                counterfactuals.append(perturbed_instance)

        return counterfactuals


class ConceptExtractor:
    def __init__(self, model: nn.Module, concept_bank: Dict[str, torch.Tensor]):
        self.model = model
        self.concept_bank = concept_bank

    def extract_concepts(
        self,
        instance: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        self.model.eval()

        with torch.no_grad():
            instance_embedding = self.model(**instance).get('embedding', None)

            if instance_embedding is None:
                return {}

        concept_scores = {}

        for concept_name, concept_embedding in self.concept_bank.items():
            if isinstance(concept_embedding, torch.Tensor) and isinstance(instance_embedding, torch.Tensor):
                similarity = F.cosine_similarity(
                    instance_embedding.flatten(),
                    concept_embedding.flatten(),
                    dim=0
                )

                concept_scores[concept_name] = similarity.item()

        return concept_scores


class DecisionPathAnalyzer:
    def __init__(self, model: nn.Module):
        self.model = model

    def analyze_decision_path(
        self,
        instance: Dict[str, torch.Tensor]
    ) -> Dict[str, Any]:
        self.model.eval()

        decision_path = {
            'modules_activated': [],
            'activation_values': {},
            'decision_factors': []
        }

        hooks = []

        def hook_fn(name):
            def forward_hook(module, input, output):
                decision_path['modules_activated'].append(name)

                if isinstance(output, torch.Tensor):
                    decision_path['activation_values'][name] = {
                        'mean': output.mean().item(),
                        'std': output.std().item(),
                        'max': output.max().item()
                    }
            return forward_hook

        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d, nn.MultiheadAttention)):
                hook = module.register_forward_hook(hook_fn(name))
                hooks.append(hook)

        with torch.no_grad():
            outputs = self.model(**instance)

        for hook in hooks:
            hook.remove()

        if 'factor_scores' in outputs:
            decision_path['decision_factors'] = outputs['factor_scores'].cpu().numpy().tolist()

        decision_path['final_output'] = {
            'price': outputs.get('price', torch.tensor(0.0)).item() if isinstance(outputs.get('price'), torch.Tensor) else outputs.get('price'),
            'grade': outputs.get('predicted_grade', torch.tensor(0)).item() if isinstance(outputs.get('predicted_grade'), torch.Tensor) else outputs.get('predicted_grade')
        }

        return decision_path


class InterpretabilityReport:
    def __init__(self, output_dir: str = "./interpretability"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_report(
        self,
        explanations: List[ExplanationResult],
        metadata: Dict[str, Any] = None
    ) -> str:
        report = {
            'timestamp': str(Path(self.output_dir).name),
            'num_explanations': len(explanations),
            'metadata': metadata or {}
        }

        aggregated_importance = defaultdict(list)

        for exp in explanations:
            for key, value in exp.importance_scores.items():
                aggregated_importance[key].append(value.mean().item())

        report['aggregated_importance'] = {
            key: np.mean(values)
            for key, values in aggregated_importance.items()
        }

        report_path = self.output_dir / "interpretability_report.json"

        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        return str(report_path)

    def create_visualizations(
        self,
        importance_scores: Dict[str, torch.Tensor],
        output_prefix: str = "importance"
    ) -> Dict[str, str]:
        visualization_paths = {}

        for key, values in importance_scores.items():
            if isinstance(values, torch.Tensor):
                values_np = values.cpu().numpy()

                if len(values_np.shape) == 1:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.bar(range(len(values_np)), values_np)
                    ax.set_xlabel('Feature Index')
                    ax.set_ylabel('Importance')
                    ax.set_title(f'{key} Feature Importance')

                    output_path = self.output_dir / f"{output_prefix}_{key}.png"
                    plt.savefig(output_path, dpi=150, bbox_inches='tight')
                    visualization_paths[key] = str(output_path)

                elif len(values_np.shape) == 2:
                    fig, ax = plt.subplots(figsize=(12, 10))
                    sns.heatmap(values_np, ax=ax, cmap='viridis')

                    output_path = self.output_dir / f"{output_prefix}_{key}_heatmap.png"
                    plt.savefig(output_path, dpi=150, bbox_inches='tight')
                    visualization_paths[key] = str(output_path)

        return visualization_paths


def explain_prediction(
    model: nn.Module,
    instance: Dict[str, torch.Tensor],
    method: str = "gradient",
    target: Optional[torch.Tensor] = None
) -> ExplanationResult:
    if method == "gradient":
        analyzer = GradientAnalyzer(model)
        gradients = analyzer.compute_gradients(
            instance,
            target if target is not None else torch.tensor([0.0])
        )

        return ExplanationResult(
            importance_scores=gradients
        )

    elif method == "integrated_gradients":
        analyzer = GradientAnalyzer(model)
        ig_gradients = analyzer.integrated_gradients(instance, target=target)

        return ExplanationResult(
            importance_scores=ig_gradients
        )

    elif method == "shap":
        explainer = SHAPExplainer(model)
        return explainer.explain_prediction(instance)

    else:
        raise ValueError(f"Unknown explanation method: {method}")
