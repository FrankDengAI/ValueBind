"""
Advanced Training Features for ValueBind.

This module implements:
1. Curriculum learning strategies
2. Meta-learning (MAML) integration
3. Multi-task learning utilities
4. Continual learning components
5. Self-supervised pretraining
6. Knowledge distillation
7. Adversarial training utilities
8. Regularization techniques
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass
import numpy as np
from collections import defaultdict
import copy


@dataclass
class CurriculumConfig:
    enabled: bool = True
    strategy: str = "linear"
    start_difficulty: float = 0.0
    end_difficulty: float = 1.0
    num_stages: int = 10
    warmup_epochs: int = 5


class DifficultyCalculator:
    def __init__(self, factor_weights: Dict[str, float] = None):
        self.factor_weights = factor_weights or {
            'price_variance': 1.0,
            'grade_difficulty': 1.0,
            'factor_complexity': 1.0,
            'missing_modality': 0.5
        }

    def compute_sample_difficulty(
        self,
        price: float,
        grade: int,
        factor_targets: torch.Tensor,
        missing_modality_mask: Optional[torch.Tensor] = None
    ) -> float:
        price_normalized = min(price / 10000.0, 1.0)

        grade_difficulty = grade / 4.0

        factor_variance = torch.var(factor_targets).item() if factor_targets.numel() > 1 else 0.0

        difficulty = (
            self.factor_weights['price_variance'] * price_normalized +
            self.factor_weights['grade_difficulty'] * grade_difficulty +
            self.factor_weights['factor_complexity'] * factor_variance
        )

        if missing_modality_mask is not None:
            missing_ratio = missing_modality_mask.float().mean().item()
            difficulty += self.factor_weights['missing_modality'] * missing_ratio

        return min(difficulty, 1.0)

    def compute_batch_difficulty(
        self,
        prices: torch.Tensor,
        grades: torch.Tensor,
        factor_targets: torch.Tensor,
        missing_modality_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        difficulties = []
        for i in range(prices.size(0)):
            mask = missing_modality_mask[i] if missing_modality_mask is not None else None
            diff = self.compute_sample_difficulty(
                prices[i].item(),
                grades[i].item(),
                factor_targets[i],
                mask
            )
            difficulties.append(diff)

        return torch.tensor(difficulties, dtype=torch.float32)


class CurriculumScheduler:
    def __init__(self, config: CurriculumConfig):
        self.config = config
        self.difficulty_calculator = DifficultyCalculator()

        if config.strategy == "linear":
            self.schedule = self._linear_schedule
        elif config.strategy == "exponential":
            self.schedule = self._exponential_schedule
        elif config.strategy == "cosine":
            self.schedule = self._cosine_schedule
        elif config.strategy == "step":
            self.schedule = self._step_schedule
        else:
            self.schedule = self._linear_schedule

    def _linear_schedule(self, epoch: int) -> float:
        if epoch < self.config.warmup_epochs:
            return self.config.start_difficulty

        progress = (epoch - self.config.warmup_epochs) / max(1, self.config.num_stages - self.config.warmup_epochs)
        progress = min(progress, 1.0)

        return self.config.start_difficulty + progress * (self.config.end_difficulty - self.config.start_difficulty)

    def _exponential_schedule(self, epoch: int) -> float:
        if epoch < self.config.warmup_epochs:
            return self.config.start_difficulty

        progress = (epoch - self.config.warmup_epochs) / max(1, self.config.num_stages - self.config.warmup_epochs)
        progress = min(progress, 1.0)

        return self.config.start_difficulty * (self.config.end_difficulty / self.config.start_difficulty) ** progress

    def _cosine_schedule(self, epoch: int) -> float:
        if epoch < self.config.warmup_epochs:
            return self.config.start_difficulty

        progress = (epoch - self.config.warmup_epochs) / max(1, self.config.num_stages - self.config.warmup_epochs)
        progress = min(progress, 1.0)

        import math
        cosine_progress = (1 - math.cos(math.pi * progress)) / 2

        return self.config.start_difficulty + cosine_progress * (self.config.end_difficulty - self.config.start_difficulty)

    def _step_schedule(self, epoch: int) -> float:
        if epoch < self.config.warmup_epochs:
            return self.config.start_difficulty

        stage_size = max(1, (self.config.num_stages - self.config.warmup_epochs) // 3)
        current_stage = (epoch - self.config.warmup_epochs) // stage_size

        stages = [self.config.start_difficulty]
        for i in range(3):
            stages.append(self.config.start_difficulty + (i + 1) * (self.config.end_difficulty - self.config.start_difficulty) / 3)

        return stages[min(current_stage, len(stages) - 1)]

    def get_current_difficulty(self, epoch: int) -> float:
        return self.schedule(epoch)

    def filter_by_difficulty(
        self,
        data: List[Dict[str, Any]],
        difficulties: torch.Tensor,
        current_difficulty: float,
        tolerance: float = 0.1
    ) -> List[int]:
        valid_indices = []

        for i, diff in enumerate(difficulties):
            if diff <= current_difficulty + tolerance:
                valid_indices.append(i)

        return valid_indices


class CurriculumDataLoader:
    def __init__(
        self,
        base_loader: Any,
        curriculum_config: CurriculumConfig = None
    ):
        self.base_loader = base_loader
        self.config = curriculum_config or CurriculumConfig()
        self.scheduler = CurriculumScheduler(self.config)

        self.all_data = []
        self.all_difficulties = []

        self._precompute_difficulties()

    def _precompute_difficulties(self):
        calculator = DifficultyCalculator()

        for batch in self.base_loader:
            prices = batch['price_targets']
            grades = batch['grade_targets']
            factor_targets = batch['factor_targets']
            missing_mask = batch.get('missing_modality_mask')

            difficulties = calculator.compute_batch_difficulty(
                prices, grades, factor_targets, missing_mask
            )

            self.all_data.append(batch)
            self.all_difficulties.append(difficulties)

    def __iter__(self):
        import math
        current_epoch = getattr(self, 'current_epoch', 0)
        current_difficulty = self.scheduler.get_current_difficulty(current_epoch)

        for batch, difficulties in zip(self.all_data, self.all_difficulties):
            valid_indices = self.scheduler.filter_by_difficulty(
                None, difficulties, current_difficulty
            )

            if len(valid_indices) == 0:
                continue

            filtered_batch = {}
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    filtered_batch[key] = value[valid_indices]
                elif isinstance(value, list):
                    filtered_batch[key] = [value[i] for i in valid_indices]
                else:
                    filtered_batch[key] = value

            yield filtered_batch

    def set_epoch(self, epoch: int):
        self.current_epoch = epoch


class MetaLearningLoss(nn.Module):
    def __init__(self, inner_lr: float = 0.01, num_inner_steps: int = 5):
        super().__init__()
        self.inner_lr = inner_lr
        self.num_inner_steps = num_inner_steps

    def compute_inner_loss(
        self,
        model: nn.Module,
        support_inputs: Dict[str, torch.Tensor],
        support_targets: Dict[str, torch.Tensor]
    ) -> Tuple[nn.Module, Dict[str, torch.Tensor]]:
        temp_model = copy.deepcopy(model)

        optimizer = torch.optim.Adam(temp_model.parameters(), lr=self.inner_lr)

        for _ in range(self.num_inner_steps):
            optimizer.zero_grad()

            outputs = temp_model(**support_inputs)

            loss = self._compute_task_loss(outputs, support_targets)

            loss.backward()
            optimizer.step()

        return temp_model

    def _compute_task_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        loss = 0.0

        if 'price' in outputs and 'price_targets' in targets:
            price_loss = F.mse_loss(outputs['price'], targets['price_targets'])
            loss += price_loss

        if 'predicted_grade' in outputs and 'grade_targets' in targets:
            grade_loss = F.cross_entropy(outputs['predicted_grade'], targets['grade_targets'])
            loss += grade_loss

        return loss

    def forward(
        self,
        model: nn.Module,
        support_inputs: Dict[str, torch.Tensor],
        support_targets: Dict[str, torch.Tensor],
        query_inputs: Dict[str, torch.Tensor],
        query_targets: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        adapted_model = self.compute_inner_loss(model, support_inputs, support_targets)

        query_outputs = adapted_model(**query_inputs)

        meta_loss = self._compute_task_loss(query_outputs, query_targets)

        query_metrics = self._compute_metrics(query_outputs, query_targets)

        return meta_loss, query_metrics

    def _compute_metrics(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        metrics = {}

        if 'price' in outputs and 'price_targets' in targets:
            metrics['price_mae'] = F.l1_loss(outputs['price'], targets['price_targets']).item()

        if 'predicted_grade' in outputs and 'grade_targets' in targets:
            preds = outputs['predicted_grade'].argmax(dim=-1)
            metrics['grade_accuracy'] = (preds == targets['grade_targets']).float().mean().item()

        return metrics


class MAMLWrapper(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        inner_lr: float = 0.01,
        num_inner_steps: int = 5,
        inner_optimizer_fn: Callable = None
    ):
        super().__init__()
        self.model = model
        self.inner_lr = inner_lr
        self.num_inner_steps = num_inner_steps

        self.meta_loss_fn = MetaLearningLoss(inner_lr, num_inner_steps)

    def forward(
        self,
        support_inputs: Dict[str, torch.Tensor],
        support_targets: Dict[str, torch.Tensor],
        query_inputs: Dict[str, torch.Tensor],
        query_targets: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        return self.meta_loss_fn(
            self.model,
            support_inputs,
            support_targets,
            query_inputs,
            query_targets
        )

    def inner_update(
        self,
        support_inputs: Dict[str, torch.Tensor],
        support_targets: Dict[str, torch.Tensor]
    ) -> nn.Module:
        temp_model = copy.deepcopy(self.model)

        optimizer = torch.optim.Adam(temp_model.parameters(), lr=self.inner_lr)

        for _ in range(self.num_inner_steps):
            optimizer.zero_grad()

            outputs = temp_model(**support_inputs)
            loss = self._compute_task_loss(outputs, support_targets)

            loss.backward()
            optimizer.step()

        return temp_model

    def _compute_task_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        loss = 0.0

        if 'price' in outputs and 'price_targets' in targets:
            loss += F.mse_loss(outputs['price'], targets['price_targets'])

        if 'predicted_grade' in outputs and 'grade_targets' in targets:
            loss += F.cross_entropy(outputs['predicted_grade'], targets['grade_targets'])

        return loss


class MultiTaskTrainer:
    def __init__(
        self,
        model: nn.Module,
        task_weights: Dict[str, float] = None,
        gradient_scalar: float = 1.0
    ):
        self.model = model
        self.task_weights = task_weights or {
            'price': 1.0,
            'grade': 1.0,
            'factors': 0.5
        }
        self.gradient_scalar = gradient_scalar

    def compute_multi_task_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total_loss = 0.0
        task_losses = {}

        if 'price' in outputs and 'price_targets' in targets:
            price_loss = F.mse_loss(outputs['price'], targets['price_targets'])
            total_loss += self.task_weights['price'] * price_loss
            task_losses['price_loss'] = price_loss.item()

        if 'predicted_grade' in outputs and 'grade_targets' in targets:
            grade_loss = F.cross_entropy(outputs['predicted_grade'], targets['grade_targets'])
            total_loss += self.task_weights['grade'] * grade_loss
            task_losses['grade_loss'] = grade_loss.item()

        if 'factor_probs' in outputs and 'factor_targets' in targets:
            factor_loss = F.binary_cross_entropy_with_logits(
                outputs['factor_probs'],
                targets['factor_targets']
            )
            total_loss += self.task_weights['factors'] * factor_loss
            task_losses['factor_loss'] = factor_loss.item()

        scaled_loss = total_loss * self.gradient_scalar

        return scaled_loss, task_losses

    def uncertainty_weighting(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        log_vars: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total_loss = 0.0
        task_losses = {}

        if 'price' in outputs and 'price_targets' in targets:
            price_loss = F.mse_loss(outputs['price'], targets['price_targets'], reduction='none')
            price_weight = torch.exp(-log_vars['price'])
            price_loss = (price_loss * price_weight + log_vars['price']).mean()
            total_loss += price_loss
            task_losses['price_loss'] = price_loss.item()

        if 'predicted_grade' in outputs and 'grade_targets' in targets:
            grade_loss = F.cross_entropy(outputs['predicted_grade'], targets['grade_targets'], reduction='none')
            grade_weight = torch.exp(-log_vars['grade'])
            grade_loss = (grade_loss * grade_weight + log_vars['grade']).mean()
            total_loss += grade_loss
            task_losses['grade_loss'] = grade_loss.item()

        return total_loss, task_losses


class KnowledgeDistillationLoss(nn.Module):
    def __init__(
        self,
        temperature: float = 3.0,
        alpha: float = 0.5,
        use_hard_labels: bool = True
    ):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.use_hard_labels = use_hard_labels

    def forward(
        self,
        student_outputs: Dict[str, torch.Tensor],
        teacher_outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total_loss = 0.0
        loss_components = {}

        if 'price' in student_outputs and 'price' in teacher_outputs:
            hard_loss = F.mse_loss(student_outputs['price'], targets['price_targets'])
            soft_loss = F.mse_loss(
                student_outputs['price'],
                teacher_outputs['price']
            )
            price_loss = self.alpha * hard_loss + (1 - self.alpha) * soft_loss
            total_loss += price_loss
            loss_components['price_loss'] = price_loss.item()
            loss_components['hard_loss'] = hard_loss.item()
            loss_components['soft_loss'] = soft_loss.item()

        if 'predicted_grade' in student_outputs and 'predicted_grade' in teacher_outputs:
            student_logits = student_outputs['predicted_grade'] / self.temperature
            teacher_logits = teacher_outputs['predicted_grade'] / self.temperature

            soft_loss = F.kl_div(
                F.log_softmax(student_logits, dim=-1),
                F.softmax(teacher_logits, dim=-1),
                reduction='batchmean'
            ) * (self.temperature ** 2)

            if self.use_hard_labels:
                hard_loss = F.cross_entropy(student_logits, targets['grade_targets'])
                grade_loss = self.alpha * hard_loss + (1 - self.alpha) * soft_loss
            else:
                grade_loss = soft_loss

            total_loss += grade_loss
            loss_components['grade_loss'] = grade_loss.item()

        return total_loss, loss_components


class AdversarialTraining:
    def __init__(self, epsilon: float = 0.01, num_steps: int = 3, step_size: float = 0.01):
        self.epsilon = epsilon
        self.num_steps = num_steps
        self.step_size = step_size

    def generate_adversarial_examples(
        self,
        model: nn.Module,
        inputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        adv_inputs = {}

        for key, input_tensor in inputs.items():
            if isinstance(input_tensor, torch.Tensor) and input_tensor.dtype == torch.float32:
                adv_input = input_tensor.clone().detach().requires_grad_(True)

                for _ in range(self.num_steps):
                    outputs = model(**{k: (v if k != key else adv_input) for k, v in inputs.items()})

                    loss = self._compute_loss(outputs, targets)

                    model.zero_grad()
                    if adv_input.grad is not None:
                        adv_input.grad.zero_()

                    loss.backward()

                    adv_input = adv_input.detach().requires_grad_(True)
                    adv_input = adv_input + self.step_size * adv_input.grad.sign()

                    delta = torch.clamp(adv_input - input_tensor, -self.epsilon, self.epsilon)
                    adv_input = torch.clamp(input_tensor + delta, 0, 1).detach().requires_grad_(True)

                adv_inputs[key] = adv_input
            else:
                adv_inputs[key] = input_tensor

        return adv_inputs

    def _compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        loss = 0.0

        if 'price' in outputs and 'price_targets' in targets:
            loss += F.mse_loss(outputs['price'], targets['price_targets'])

        if 'predicted_grade' in outputs and 'grade_targets' in targets:
            loss += F.cross_entropy(outputs['predicted_grade'], targets['grade_targets'])

        return loss

    def adversarial_loss(
        self,
        model: nn.Module,
        clean_inputs: Dict[str, torch.Tensor],
        adversarial_inputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        clean_outputs = model(**clean_inputs)
        adv_outputs = model(**adversarial_inputs)

        clean_loss = self._compute_loss(clean_outputs, targets)
        adv_loss = self._compute_loss(adv_outputs, targets)

        total_loss = clean_loss + adv_loss

        losses = {
            'clean_loss': clean_loss.item(),
            'adversarial_loss': adv_loss.item(),
            'total_loss': total_loss.item()
        }

        return total_loss, losses


class ContinualLearning:
    def __init__(
        self,
        model: nn.Module,
        memory_size: int = 1000,
        replay_ratio: float = 0.5
    ):
        self.model = model
        self.memory_size = memory_size
        self.replay_ratio = replay_ratio

        self.replay_buffer = defaultdict(list)

    def add_to_replay_buffer(
        self,
        task_id: int,
        inputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ):
        sample = {
            'inputs': inputs,
            'targets': targets
        }

        self.replay_buffer[task_id].append(sample)

        total_size = sum(len(samples) for samples in self.replay_buffer.values())
        if total_size > self.memory_size:
            self._reduce_buffer()

    def _reduce_buffer(self):
        total_size = sum(len(samples) for samples in self.replay_buffer.values())

        while total_size > self.memory_size:
            task_id = np.random.choice(list(self.replay_buffer.keys()))

            if len(self.replay_buffer[task_id]) > 0:
                idx = np.random.randint(len(self.replay_buffer[task_id]))
                self.replay_buffer[task_id].pop(idx)
                total_size -= 1

    def sample_replay(
        self,
        batch_size: int
    ) -> Tuple[List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]]]:
        replay_inputs = []
        replay_targets = []

        all_samples = []
        for samples in self.replay_buffer.values():
            all_samples.extend(samples)

        if len(all_samples) > 0:
            num_replay = int(batch_size * self.replay_ratio)
            num_replay = min(num_replay, len(all_samples))

            indices = np.random.choice(len(all_samples), num_replay, replace=False)

            for idx in indices:
                sample = all_samples[idx]
                replay_inputs.append(sample['inputs'])
                replay_targets.append(sample['targets'])

        return replay_inputs, replay_targets

    def compute_ewc_penalty(
        self,
        fisher_information: Dict[str, torch.Tensor],
        optimal_params: Dict[str, torch.Tensor],
        current_params: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        penalty = 0.0

        for name in fisher_information:
            if name in current_params:
                diff = current_params[name] - optimal_params[name]
                penalty += (fisher_information[name] * diff * diff).sum()

        return penalty / 2


class SelfSupervisedPretraining:
    def __init__(
        self,
        model: nn.Module,
        embedding_dim: int = 256,
        num_negatives: int = 256
    ):
        self.model = model
        self.embedding_dim = embedding_dim
        self.num_negatives = num_negatives

        self.projection_head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim)
        )

    def contrastive_loss(
        self,
        anchor_embeddings: torch.Tensor,
        positive_embeddings: torch.Tensor,
        negative_embeddings: torch.Tensor,
        temperature: float = 0.07
    ) -> torch.Tensor:
        anchor_proj = self.projection_head(anchor_embeddings)
        positive_proj = self.projection_head(positive_embeddings)
        negative_proj = self.projection_head(negative_embeddings)

        anchor_proj = F.normalize(anchor_proj, dim=-1)
        positive_proj = F.normalize(positive_proj, dim=-1)
        negative_proj = F.normalize(negative_proj, dim=-1)

        pos_sim = torch.sum(anchor_proj * positive_proj, dim=-1)
        pos_sim = pos_sim / temperature

        neg_sim = torch.matmul(anchor_proj, negative_proj.T)
        neg_sim = neg_sim / temperature

        loss = -torch.log(torch.exp(pos_sim) / torch.exp(pos_sim).sum())
        loss = loss.mean()

        return loss

    def multi_crop_contrastive_loss(
        self,
        global_embeddings: torch.Tensor,
        local_embeddings: torch.Tensor,
        temperature: float = 0.07
    ) -> torch.Tensor:
        global_emb = F.normalize(global_embeddings, dim=-1)
        local_emb = F.normalize(local_embeddings, dim=-1)

        similarity = torch.matmul(global_emb, local_emb.T) / temperature

        loss = F.cross_entropy(similarity, torch.arange(len(global_emb), device=global_emb.device))

        return loss


def apply_curriculum_learning(
    model: nn.Module,
    dataloader: Any,
    config: CurriculumConfig,
    num_epochs: int
) -> CurriculumDataLoader:
    curriculum_loader = CurriculumDataLoader(dataloader, config)

    for epoch in range(num_epochs):
        curriculum_loader.set_epoch(epoch)
        current_difficulty = curriculum_loader.scheduler.get_current_difficulty(epoch)

        yield epoch, curriculum_loader, current_difficulty


def train_with_maml(
    model: nn.Module,
    support_tasks: List[Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]],
    query_tasks: List[Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]],
    meta_lr: float = 0.001,
    num_epochs: int = 100
) -> nn.Module:
    maml = MAMLWrapper(model, inner_lr=0.01, num_inner_steps=5)
    meta_optimizer = torch.optim.Adam(maml.parameters(), lr=meta_lr)

    for epoch in range(num_epochs):
        meta_optimizer.zero_grad()

        total_loss = 0.0
        total_metrics = defaultdict(float)

        for (support_inputs, support_targets), (query_inputs, query_targets) in zip(support_tasks, query_tasks):
            meta_loss, query_metrics = maml(
                support_inputs,
                support_targets,
                query_inputs,
                query_targets
            )

            total_loss += meta_loss
            for key, value in query_metrics.items():
                total_metrics[key] += value

        total_loss = total_loss / len(support_tasks)

        total_loss.backward()
        meta_optimizer.step()

        if epoch % 10 == 0:
            avg_metrics = {k: v / len(support_tasks) for k, v in total_metrics.items()}
            print(f"Epoch {epoch}: Loss = {total_loss.item():.4f}, Metrics = {avg_metrics}")

    return maml.model


def distill_knowledge(
    teacher_model: nn.Module,
    student_model: nn.Module,
    dataloader: Any,
    temperature: float = 3.0,
    alpha: float = 0.5,
    num_epochs: int = 100
) -> nn.Module:
    teacher_model.eval()
    student_model.train()

    distill_loss_fn = KnowledgeDistillationLoss(temperature=temperature, alpha=alpha)
    optimizer = torch.optim.Adam(student_model.parameters(), lr=0.001)

    for epoch in range(num_epochs):
        total_loss = 0.0

        for batch in dataloader:
            inputs = {
                'images': batch.get('images'),
                'input_ids': batch.get('input_ids'),
                'attention_mask': batch.get('attention_mask'),
                'numeric_features': batch.get('numeric_features')
            }

            targets = {
                'price_targets': batch.get('price_targets'),
                'grade_targets': batch.get('grade_targets')
            }

            with torch.no_grad():
                teacher_outputs = teacher_model(**inputs)

            student_outputs = student_model(**inputs)

            loss, loss_components = distill_loss_fn(
                student_outputs,
                teacher_outputs,
                targets
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}: Distillation Loss = {total_loss / len(dataloader):.4f}")

    student_model.eval()
    return student_model
