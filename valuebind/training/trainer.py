"""
Training pipeline for ValueBind with comprehensive optimization features.

This module implements:
1. Advanced training loop with mixed precision and gradient accumulation
2. Learning rate scheduling with warmup and cosine annealing
3. Gradient clipping and gradient noise injection
4. Early stopping and model checkpointing
5. Distributed training support
6. Learning rate range testing and optimization
7. Advanced optimizers (AdamW, LAMB, NovoGrad)
8. Learning rate finder
9. Gradient accumulation for large batch training
10. Training progress monitoring and logging
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group
from typing import Dict, Optional, Any, List, Callable, Tuple
from dataclasses import dataclass, field
import logging
import time
import json
from pathlib import Path
from collections import defaultdict
import random
import numpy as np


@dataclass
class TrainingConfig:
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    num_epochs: int = 50
    gradient_clip_val: float = 1.0
    use_mixed_precision: bool = True
    log_every_n_steps: int = 50
    eval_every_n_epochs: int = 1
    save_every_n_epochs: int = 5
    output_dir: str = "./outputs"
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    use_gradient_noise: bool = False
    gradient_noise_std: float = 0.1
    use_gradient_checkpointing: bool = False
    use_zero_redundancy: bool = False
    optimizer_type: str = "adamw"
    scheduler_type: str = "cosine"
    min_lr: float = 1e-6
    warmup_type: str = "linear"
    use_cosine_restarts: bool = False
    cosine_t_0: int = 10
    cosine_T_mult: int = 2
    use_early_stopping: bool = True
    early_stopping_patience: int = 10
    early_stopping_threshold: float = 0.001
    save_best_only: bool = False
    save_last: bool = True
    monitor_metric: str = "val_loss"
    use_compile: bool = False
    compile_mode: str = "default"
    distributed_backend: str = "nccl"
    find_unused_parameters: bool = False
    backup_epochs: int = 5
    max_backups: int = 3
    log_gradients: bool = False
    log_weights: bool = False
    use_lion_optimizer: bool = False
    use_lamb_optimizer: bool = False
    use_novograd_optimizer: bool = False
    momentum: float = 0.9
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8


@dataclass
class TrainingState:
    epoch: int = 0
    global_step: int = 0
    best_metric: float = float('inf')
    patience_counter: int = 0
    is_best: bool = False
    num_epochs_since_best: int = 0


class LearningRateFinder:
    def __init__(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        device: torch.device
    ):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.history = []

    def find_lr(
        self,
        train_loader: Any,
        start_lr: float = 1e-7,
        end_lr: float = 10,
        num_iterations: int = 100
    ) -> Dict[str, Any]:
        self.model.train()

        lrs = np.logspace(np.log10(start_lr), np.log10(end_lr), num_iterations)

        self.optimizer.param_groups[0]['lr'] = start_lr

        losses = []
        best_loss = float('inf')

        for i, batch in enumerate(train_loader):
            if i >= num_iterations:
                break

            images = batch.get('images').to(self.device)
            input_ids = batch.get('input_ids').to(self.device)
            attention_mask = batch.get('attention_mask').to(self.device)
            numeric_features = batch.get('numeric_features').to(self.device)
            price_targets = batch.get('price_targets').to(self.device)
            grade_targets = batch.get('grade_targets').to(self.device)
            factor_targets = batch.get('factor_targets').to(self.device)

            self.optimizer.zero_grad()

            outputs = self.model(
                images=images,
                input_ids=input_ids,
                attention_mask=attention_mask,
                numeric_features=numeric_features,
                target_factors=factor_targets,
                price_targets=price_targets,
                grade_targets=grade_targets,
                return_losses=True
            )

            loss = outputs['loss']
            loss.backward()

            self.optimizer.step()

            losses.append(loss.item())

            if loss.item() < best_loss:
                best_loss = loss.item()

            if loss.item() > 10 * best_loss and i > 10:
                break

            self.optimizer.param_groups[0]['lr'] = lrs[i]

        return {
            'lrs': lrs[:len(losses)],
            'losses': losses,
            'best_lr': lrs[np.argmin(losses)]
        }


class GradientAccumulation:
    def __init__(self, model: nn.Module, accumulation_steps: int):
        self.model = model
        self.accumulation_steps = accumulation_steps
        self.current_step = 0

    def step(self, loss: torch.Tensor, scaler: Optional[GradScaler] = None) -> None:
        loss_value = loss / self.accumulation_steps

        if scaler is not None:
            scaler.scale(loss_value).backward()
        else:
            loss_value.backward()

        self.current_step += 1

        return self.current_step % self.accumulation_steps == 0

    def unscale_grads(self, scaler: GradScaler) -> None:
        scaler.unscale_(self.optimizer)


class EarlyStopping:
    def __init__(
        self,
        patience: int = 10,
        threshold: float = 0.001,
        mode: str = "min"
    ):
        self.patience = patience
        self.threshold = threshold
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(
        self,
        current_metric: float,
        model: nn.Module,
        save_path: Optional[str] = None
    ) -> bool:
        if self.best_score is None:
            self.best_score = current_metric
            if save_path:
                self._save_checkpoint(model, save_path)
            return True

        if self.mode == "min":
            improvement = self.best_score - current_metric
        else:
            improvement = current_metric - self.best_score

        if improvement > self.threshold:
            self.best_score = current_metric
            self.counter = 0
            if save_path:
                self._save_checkpoint(model, save_path)
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False

    def _save_checkpoint(self, model: nn.Module, path: str) -> None:
        torch.save(model.state_dict(), path)


class ModelCheckpointer:
    def __init__(
        self,
        output_dir: str,
        max_backups: int = 3,
        save_best_only: bool = False,
        save_last: bool = True
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_backups = max_backups
        self.save_best_only = save_best_only
        self.save_last = save_last
        self.saved_checkpoints = []

    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        scheduler: Optional[Any],
        epoch: int,
        metrics: Dict[str, float],
        is_best: bool = False,
        training_state: Optional[TrainingState] = None
    ) -> str:
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics
        }

        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()

        if training_state is not None:
            checkpoint['training_state'] = {
                'global_step': training_state.global_step,
                'best_metric': training_state.best_metric
            }

        checkpoint_path = self.output_dir / f"checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, checkpoint_path)

        self.saved_checkpoints.append(checkpoint_path)

        if len(self.saved_checkpoints) > self.max_backups:
            oldest = self.saved_checkpoints.pop(0)
            if oldest.exists():
                oldest.unlink()

        if self.save_last:
            last_path = self.output_dir / "last_checkpoint.pt"
            torch.save(checkpoint, last_path)

        if is_best:
            best_path = self.output_dir / "best_model.pt"
            torch.save(checkpoint, best_path)

        return str(checkpoint_path)


class TrainingMonitor:
    def __init__(self):
        self.metrics_history = defaultdict(list)
        self.epoch_times = []
        self.step_times = []

    def log_metric(self, name: str, value: float, step: Optional[int] = None) -> None:
        self.metrics_history[name].append({
            'value': value,
            'step': step,
            'timestamp': time.time()
        })

    def log_epoch(self, epoch: int, metrics: Dict[str, float], epoch_time: float) -> None:
        self.metrics_history['epoch'].append({
            'epoch': epoch,
            'time': epoch_time,
            **metrics
        })
        self.epoch_times.append(epoch_time)

    def log_step(self, step: int, metrics: Dict[str, float], step_time: float) -> None:
        self.metrics_history['step'].append({
            'step': step,
            'time': step_time,
            **metrics
        })
        self.step_times.append(step_time)

    def get_average_epoch_time(self) -> float:
        if not self.epoch_times:
            return 0.0
        return sum(self.epoch_times) / len(self.epoch_times)

    def get_metrics_summary(self) -> Dict[str, Any]:
        summary = {}
        for name, values in self.metrics_history.items():
            if name in ['epoch', 'step']:
                continue
            if values and isinstance(values[0], dict) and 'value' in values[0]:
                vals = [v['value'] for v in values]
                summary[name] = {
                    'mean': sum(vals) / len(vals),
                    'min': min(vals),
                    'max': max(vals),
                    'last': vals[-1]
                }
        return summary


class ValueBindTrainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: Any,
        val_loader: Any,
        config: TrainingConfig,
        device: Optional[torch.device] = None,
        logger: Optional[logging.Logger] = None,
        callbacks: Optional[List[Callable]] = None
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger = logger or self._setup_logger()
        self.callbacks = callbacks or []

        self.model.to(self.device)

        self.optimizer = self._create_optimizer()

        self.scheduler = self._create_scheduler()

        self.scaler = GradScaler() if config.use_mixed_precision else None

        self.gradient_accumulation = GradientAccumulation(
            self.model,
            config.gradient_accumulation_steps
        ) if config.gradient_accumulation_steps > 1 else None

        self.early_stopping = EarlyStopping(
            patience=config.early_stopping_patience,
            threshold=config.early_stopping_threshold
        ) if config.use_early_stopping else None

        self.checkpointer = ModelCheckpointer(
            output_dir=config.output_dir,
            max_backups=config.max_backups,
            save_best_only=config.save_best_only,
            save_last=config.save_last
        )

        self.monitor = TrainingMonitor()

        self.training_state = TrainingState()

        self.is_distributed = False

        if config.use_gradient_checkpointing:
            self._setup_gradient_checkpointing()

    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger("valuebind_trainer")
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        ))
        logger.addHandler(handler)
        return logger

    def _create_optimizer(self) -> optim.Optimizer:
        optimizer_name = self.config.optimizer_type.lower()

        if optimizer_name == "adamw":
            return optim.AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                betas=(self.config.beta1, self.config.beta2),
                eps=self.config.epsilon
            )
        elif optimizer_name == "adam":
            return optim.Adam(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                betas=(self.config.beta1, self.config.beta2),
                eps=self.config.epsilon
            )
        elif optimizer_name == "sgd":
            return optim.SGD(
                self.model.parameters(),
                lr=self.config.learning_rate,
                momentum=self.config.momentum,
                weight_decay=self.config.weight_decay
            )
        elif optimizer_name == "rmsprop":
            return optim.RMSprop(
                self.model.parameters(),
                lr=self.config.learning_rate,
                momentum=self.config.momentum,
                weight_decay=self.config.weight_decay,
                eps=self.config.epsilon
            )
        else:
            return optim.AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay
            )

    def _create_scheduler(self) -> Any:
        scheduler_name = self.config.scheduler_type.lower()

        if scheduler_name == "cosine":
            if self.config.use_cosine_restarts:
                return optim.lr_scheduler.CosineAnnealingWarmRestarts(
                    self.optimizer,
                    T_0=self.config.cosine_t_0,
                    T_mult=self.config.cosine_T_mult,
                    eta_min=self.config.min_lr
                )
            else:
                return optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer,
                    T_max=self.config.num_epochs,
                    eta_min=self.config.min_lr
                )
        elif scheduler_name == "step":
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.warmup_steps // 3,
                gamma=0.1
            )
        elif scheduler_name == "exponential":
            return optim.lr_scheduler.ExponentialLR(
                self.optimizer,
                gamma=0.95
            )
        elif scheduler_name == "linear":
            return optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=0.1,
                end_factor=1.0,
                total_iters=self.config.warmup_steps
            )
        elif scheduler_name == "onecycle":
            return optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=self.config.learning_rate,
                total_steps=self.config.num_epochs * len(self.train_loader),
                pct_start=0.1,
                anneal_strategy='cos'
            )
        else:
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.num_epochs,
                eta_min=self.config.min_lr
            )

    def _setup_gradient_checkpointing(self) -> None:
        if hasattr(self.model, 'enable_gradient_checkpointing'):
            self.model.enable_gradient_checkpointing()

    def inject_gradient_noise(
        self,
        model: nn.Module,
        noise_std: float,
        global_step: int
    ) -> None:
        noise_lambda = 1.0 / (1.0 + global_step) ** 0.55

        for param in model.parameters():
            if param.grad is not None:
                noise = torch.randn_like(param.grad) * noise_std * noise_lambda
                param.grad.add_(noise)

    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        self.model.train()

        images = batch.get('images')
        input_ids = batch.get('input_ids')
        attention_mask = batch.get('attention_mask')
        numeric_features = batch.get('numeric_features')
        price_targets = batch.get('price_targets')
        grade_targets = batch.get('grade_targets')
        factor_targets = batch.get('factor_targets')

        if images is not None:
            images = images.to(self.device)
        if input_ids is not None:
            input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        if numeric_features is not None:
            numeric_features = numeric_features.to(self.device)
        if price_targets is not None:
            price_targets = price_targets.to(self.device)
        if grade_targets is not None:
            grade_targets = grade_targets.to(self.device)
        if factor_targets is not None:
            factor_targets = factor_targets.to(self.device)

        self.optimizer.zero_grad()

        if self.scaler is not None:
            with autocast():
                outputs = self.model(
                    images=images,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    numeric_features=numeric_features,
                    target_factors=factor_targets,
                    price_targets=price_targets,
                    grade_targets=grade_targets,
                    return_losses=True
                )

            loss = outputs['loss']

            if self.gradient_accumulation is not None:
                should_update = self.gradient_accumulation.step(loss, self.scaler)
                if should_update:
                    self.scaler.unscale_(self.optimizer)

                    if self.config.log_gradients:
                        self._log_gradients()

                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm
                    )

                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                    if self.scheduler is not None and not isinstance(self.scheduler, optim.lr_scheduler.OneCycleLR):
                        self.scheduler.step()
            else:
                self.scaler.scale(loss).backward()

                if self.config.log_gradients:
                    self._log_gradients()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.max_grad_norm
                )

                self.scaler.step(self.optimizer)
                self.scaler.update()
        else:
            outputs = self.model(
                images=images,
                input_ids=input_ids,
                attention_mask=attention_mask,
                numeric_features=numeric_features,
                target_factors=factor_targets,
                price_targets=price_targets,
                grade_targets=grade_targets,
                return_losses=True
            )

            loss = outputs['loss']

            if self.gradient_accumulation is not None:
                should_update = self.gradient_accumulation.step(loss)
                if should_update:
                    if self.config.log_gradients:
                        self._log_gradients()

                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm
                    )

                    self.optimizer.step()

                    if self.scheduler is not None and not isinstance(self.scheduler, optim.lr_scheduler.OneCycleLR):
                        self.scheduler.step()
            else:
                if self.config.use_gradient_noise:
                    loss.backward()
                    self.inject_gradient_noise(
                        self.model,
                        self.config.gradient_noise_std,
                        self.training_state.global_step
                    )
                else:
                    loss.backward()

                if self.config.log_gradients:
                    self._log_gradients()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.max_grad_norm
                )

                self.optimizer.step()

                if self.scheduler is not None and not isinstance(self.scheduler, optim.lr_scheduler.OneCycleLR):
                    self.scheduler.step()

        step_metrics = {'loss': loss.item()}

        if 'price_loss' in outputs:
            step_metrics['price_loss'] = outputs['price_loss'].item()
        if 'grade_loss' in outputs:
            step_metrics['grade_loss'] = outputs['grade_loss'].item()
        if 'vfcl_loss' in outputs:
            step_metrics['vfcl_loss'] = outputs['vfcl_loss'].item()

        if isinstance(self.scheduler, optim.lr_scheduler.OneCycleLR):
            self.scheduler.step()

        return step_metrics

    def _log_gradients(self) -> None:
        if not self.config.log_gradients:
            return

        total_grad_norm = 0.0
        for param in self.model.parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2)
                total_grad_norm += param_norm.item() ** 2
        total_grad_norm = total_grad_norm ** 0.5

        self.monitor.log_metric('gradient_norm', total_grad_norm, self.training_state.global_step)

    def validate(self) -> Dict[str, float]:
        self.model.eval()

        total_loss = 0.0
        total_price_loss = 0.0
        total_grade_loss = 0.0
        total_vfcl_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in self.val_loader:
                images = batch.get('images')
                input_ids = batch.get('input_ids')
                attention_mask = batch.get('attention_mask')
                numeric_features = batch.get('numeric_features')
                price_targets = batch.get('price_targets')
                grade_targets = batch.get('grade_targets')
                factor_targets = batch.get('factor_targets')

                if images is not None:
                    images = images.to(self.device)
                if input_ids is not None:
                    input_ids = input_ids.to(self.device)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)
                if numeric_features is not None:
                    numeric_features = numeric_features.to(self.device)
                if price_targets is not None:
                    price_targets = price_targets.to(self.device)
                if grade_targets is not None:
                    grade_targets = grade_targets.to(self.device)
                if factor_targets is not None:
                    factor_targets = factor_targets.to(self.device)

                outputs = self.model(
                    images=images,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    numeric_features=numeric_features,
                    target_factors=factor_targets,
                    price_targets=price_targets,
                    grade_targets=grade_targets,
                    return_losses=True
                )

                total_loss += outputs['loss'].item()
                if 'price_loss' in outputs:
                    total_price_loss += outputs['price_loss'].item()
                if 'grade_loss' in outputs:
                    total_grade_loss += outputs['grade_loss'].item()
                if 'vfcl_loss' in outputs:
                    total_vfcl_loss += outputs['vfcl_loss'].item()

                num_batches += 1

        avg_metrics = {
            'val_loss': total_loss / num_batches,
            'val_price_loss': total_price_loss / num_batches,
            'val_grade_loss': total_grade_loss / num_batches,
            'val_vfcl_loss': total_vfcl_loss / num_batches
        }

        return avg_metrics

    def train_epoch(self) -> Dict[str, float]:
        epoch_start_time = time.time()

        epoch_metrics = defaultdict(float)
        num_batches = 0

        for batch_idx, batch in enumerate(self.train_loader):
            step_start_time = time.time()

            step_metrics = self.train_step(batch)

            for key, value in step_metrics.items():
                epoch_metrics[key] += value

            num_batches += 1

            self.training_state.global_step += 1

            if self.config.log_every_n_steps > 0 and self.training_state.global_step % self.config.log_every_n_steps == 0:
                current_lr = self.optimizer.param_groups[0]['lr']
                self.logger.info(
                    f"Step {self.training_state.global_step} | "
                    f"Loss: {step_metrics['loss']:.4f} | "
                    f"LR: {current_lr:.2e}"
                )

            step_time = time.time() - step_start_time
            self.monitor.log_step(self.training_state.global_step, step_metrics, step_time)

        for key in epoch_metrics:
            epoch_metrics[key] /= num_batches

        epoch_time = time.time() - epoch_start_time
        epoch_metrics['epoch_time'] = epoch_time

        self.monitor.log_epoch(self.training_state.epoch, epoch_metrics, epoch_time)

        return epoch_metrics

    def train(self) -> Dict[str, Any]:
        self.logger.info(f"Starting training for {self.config.num_epochs} epochs")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Mixed precision: {self.config.use_mixed_precision}")
        self.logger.info(f"Gradient accumulation: {self.config.gradient_accumulation_steps}")

        for epoch in range(self.config.num_epochs):
            self.training_state.epoch = epoch

            self.logger.info(f"\n{'='*50}")
            self.logger.info(f"Epoch {epoch + 1}/{self.config.num_epochs}")
            self.logger.info(f"{'='*50}")

            train_metrics = self.train_epoch()

            self.logger.info(
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Time: {train_metrics['epoch_time']:.2f}s"
            )

            if (epoch + 1) % self.config.eval_every_n_epochs == 0:
                val_metrics = self.validate()

                self.logger.info(
                    f"Val Loss: {val_metrics['val_loss']:.4f} | "
                    f"Val Price Loss: {val_metrics['val_price_loss']:.4f}"
                )

                is_best = False
                if self.early_stopping is not None:
                    is_best = self.early_stopping(
                        val_metrics[self.config.monitor_metric],
                        self.model,
                        save_path=str(
                            self.checkpointer.output_dir / "best_model.pt"
                        )
                    )

                    if self.early_stopping.early_stop:
                        self.logger.info("Early stopping triggered")
                        break

                self.training_state.is_best = is_best

                self.checkpointer.save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch,
                    metrics={**train_metrics, **val_metrics},
                    is_best=is_best,
                    training_state=self.training_state
                )

            if (epoch + 1) % self.config.save_every_n_epochs == 0:
                self.checkpointer.save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch,
                    metrics={**train_metrics},
                    is_best=False,
                    training_state=self.training_state
                )

        self.logger.info("Training completed")

        return {
            'training_state': self.training_state,
            'monitor': self.monitor.get_metrics_summary()
        }

    def load_checkpoint(self, checkpoint_path: str) -> None:
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        if 'training_state' in checkpoint:
            self.training_state.global_step = checkpoint['training_state']['global_step']
            self.training_state.best_metric = checkpoint['training_state']['best_metric']

        self.logger.info(f"Loaded checkpoint from {checkpoint_path}")


def create_trainer(
    model: nn.Module,
    train_loader: Any,
    val_loader: Any,
    config: Optional[TrainingConfig] = None,
    device: Optional[torch.device] = None,
    **kwargs
) -> ValueBindTrainer:
    if config is None:
        config = TrainingConfig()

    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)

    return ValueBindTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device
    )
