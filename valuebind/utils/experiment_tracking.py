"""
Experiment Tracking and Logging for ValueBind.

This module implements:
1. Experiment manager for organizing training runs
2. Metrics logging with multiple backends (tensorboard, wandb, mlflow)
3. Hyperparameter tracking
4. Model checkpoint management
5. Experiment versioning and reproducibility
6. Distributed training logging
7. Real-time monitoring dashboards
8. Experiment comparison tools
"""

import torch
import torch.nn as nn
import json
import time
import os
import shutil
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from pathlib import Path
from collections import defaultdict, OrderedDict
import numpy as np
import hashlib
import logging
from datetime import datetime
import yaml


@dataclass
class ExperimentConfig:
    name: str
    description: str = ""
    tags: List[str] = field(default_factory=list)
    output_dir: str = "./experiments"
    seed: int = 42
    use_tensorboard: bool = True
    use_wandb: bool = False
    use_mlflow: bool = False
    log_interval: int = 10
    save_checkpoint_interval: int = 1000
    keep_last_n_checkpoints: int = 5


class MetricsLogger:
    def __init__(self, log_dir: str = "./logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.metrics = defaultdict(list)
        self.step_counter = 0

        self.logger = self._setup_logger()

    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger("MetricsLogger")
        logger.setLevel(logging.INFO)

        if not logger.handlers:
            handler = logging.FileHandler(self.log_dir / "metrics.log")
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)

        return logger

    def log_scalar(self, name: str, value: float, step: Optional[int] = None):
        if step is None:
            step = self.step_counter

        self.metrics[name].append({'step': step, 'value': value})

        self.logger.info(f"Step {step}: {name} = {value}")

    def log_scalars(self, scalars: Dict[str, float], step: Optional[int] = None):
        for name, value in scalars.items():
            self.log_scalar(name, value, step)

    def log_histogram(self, name: str, values: np.ndarray, step: Optional[int] = None):
        if step is None:
            step = self.step_counter

        self.metrics[f"{name}_hist"].append({
            'step': step,
            'values': values.tolist(),
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
            'min': float(np.min(values)),
            'max': float(np.max(values))
        })

    def log_image(self, name: str, image: np.ndarray, step: Optional[int] = None):
        if step is None:
            step = self.step_counter

        self.metrics[f"{name}_img"].append({
            'step': step,
            'shape': image.shape,
            'dtype': str(image.dtype)
        })

    def log_text(self, name: str, text: str, step: Optional[int] = None):
        if step is None:
            step = self.step_counter

        self.metrics[f"{name}_text"].append({
            'step': step,
            'text': text
        })

    def increment_step(self):
        self.step_counter += 1

    def get_metrics(self) -> Dict[str, List]:
        return dict(self.metrics)

    def save(self, filepath: str):
        with open(filepath, 'w') as f:
            json.dump(dict(self.metrics), f, indent=2)

    def summary(self) -> Dict[str, Dict[str, float]]:
        summary = {}

        for name, values in self.metrics.items():
            if not name.endswith('_hist') and not name.endswith('_img') and not name.endswith('_text'):
                if values:
                    vals = [v['value'] for v in values]
                    summary[name] = {
                        'last': vals[-1] if vals else 0,
                        'mean': np.mean(vals) if vals else 0,
                        'std': np.std(vals) if vals else 0,
                        'min': np.min(vals) if vals else 0,
                        'max': np.max(vals) if vals else 0
                    }

        return summary


class TensorBoardLogger:
    def __init__(self, log_dir: str = "./runs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(str(self.log_dir))
            self.enabled = True
        except ImportError:
            self.writer = None
            self.enabled = False
            print("TensorBoard not available. Install with: pip install tensorboard")

    def log_scalar(self, name: str, value: float, step: int):
        if self.enabled:
            self.writer.add_scalar(name, value, step)

    def log_scalars(self, scalars: Dict[str, float], step: int):
        if self.enabled:
            for name, value in scalars.items():
                self.writer.add_scalar(name, value, step)

    def log_histogram(self, name: str, values: np.ndarray, step: int):
        if self.enabled:
            self.writer.add_histogram(name, values, step)

    def log_image(self, name: str, image: np.ndarray, step: int):
        if self.enabled:
            self.writer.add_image(name, image, step)

    def close(self):
        if self.enabled:
            self.writer.close()


class WeightsAndBiasesLogger:
    def __init__(self, project_name: str = "valuebind", entity: str = None):
        self.enabled = False

        try:
            import wandb
            self.wandb = wandb
            self.enabled = True
        except ImportError:
            print("Weights & Biases not available. Install with: pip install wandb")
            return

        self.project_name = project_name
        self.entity = entity

    def init(self, config: Dict[str, Any] = None, name: str = None):
        if self.enabled:
            self.run = self.wandb.init(
                project=self.project_name,
                entity=self.entity,
                name=name,
                config=config
            )

    def log_scalar(self, name: str, value: float, step: int):
        if self.enabled:
            self.wandb.log({name: value}, step=step)

    def log_scalars(self, scalars: Dict[str, float], step: int):
        if self.enabled:
            self.wandb.log(scalars, step=step)

    def log_image(self, name: str, image: np.ndarray, step: int):
        if self.enabled:
            self.wandb.log({name: self.wandb.Image(image)}, step=step)

    def finish(self):
        if self.enabled:
            self.wandb.finish()


class MLflowLogger:
    def __init__(self, experiment_name: str = "valuebind", tracking_uri: str = None):
        self.enabled = False

        try:
            import mlflow
            self.mlflow = mlflow
            self.enabled = True
        except ImportError:
            print("MLflow not available. Install with: pip install mlflow")
            return

        if tracking_uri:
            self.mlflow.set_tracking_uri(tracking_uri)

        self.experiment_name = experiment_name

    def init(self, config: Dict[str, Any] = None):
        if self.enabled:
            self.mlflow.set_experiment(self.experiment_name)
            self.mlflow.start_run()

            if config:
                self.mlflow.log_params(config)

    def log_scalar(self, name: str, value: float, step: int):
        if self.enabled:
            self.mlflow.log_metric(name, value, step=step)

    def log_scalars(self, scalars: Dict[str, float], step: int):
        if self.enabled:
            for name, value in scalars.items():
                self.mlflow.log_metric(name, value, step=step)

    def log_artifact(self, filepath: str):
        if self.enabled:
            self.mlflow.log_artifact(filepath)

    def end_run(self):
        if self.enabled:
            self.mlflow.end_run()


class CheckpointManager:
    def __init__(
        self,
        checkpoint_dir: str = "./checkpoints",
        keep_last_n: int = 5,
        keep_best: bool = True
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.keep_last_n = keep_last_n
        self.keep_best = keep_best

        self.checkpoints = []
        self.best_checkpoint = None
        self.best_metric = float('inf')

    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        epoch: int,
        step: int,
        metrics: Dict[str, float],
        filename: Optional[str] = None
    ) -> str:
        if filename is None:
            filename = f"checkpoint_epoch{epoch}_step{step}.pt"

        filepath = self.checkpoint_dir / filename

        checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'epoch': epoch,
            'step': step,
            'metrics': metrics,
            'timestamp': time.time()
        }

        torch.save(checkpoint, filepath)

        self.checkpoints.append({
            'filepath': str(filepath),
            'epoch': epoch,
            'step': step,
            'metrics': metrics,
            'timestamp': time.time()
        })

        if self.keep_best and 'val_loss' in metrics:
            if metrics['val_loss'] < self.best_metric:
                self.best_metric = metrics['val_loss']

                if self.best_checkpoint and os.path.exists(self.best_checkpoint):
                    if self.best_checkpoint != filepath:
                        pass

                self.best_checkpoint = str(filepath)

        self._cleanup_old_checkpoints()

        return str(filepath)

    def _cleanup_old_checkpoints(self):
        if len(self.checkpoints) <= self.keep_last_n:
            return

        checkpoints_to_remove = self.checkpoints[:-self.keep_last_n]

        for checkpoint in checkpoints_to_remove:
            filepath = checkpoint['filepath']
            if os.path.exists(filepath) and filepath != self.best_checkpoint:
                os.remove(filepath)

        self.checkpoints = self.checkpoints[-self.keep_last_n:]

    def load_checkpoint(
        self,
        filepath: str,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None
    ) -> Dict[str, Any]:
        checkpoint = torch.load(filepath, map_location='cpu')

        model.load_state_dict(checkpoint['model_state_dict'])

        if optimizer and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if scheduler and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        return {
            'epoch': checkpoint.get('epoch', 0),
            'step': checkpoint.get('step', 0),
            'metrics': checkpoint.get('metrics', {})
        }

    def get_latest_checkpoint(self) -> Optional[str]:
        if not self.checkpoints:
            checkpoints = list(self.checkpoint_dir.glob("checkpoint_*.pt"))
            if not checkpoints:
                return None
            return str(max(checkpoints, key=os.path.getctime))
        return self.checkpoints[-1]['filepath']

    def get_best_checkpoint(self) -> Optional[str]:
        return self.best_checkpoint


class Experiment:
    def __init__(self, config: ExperimentConfig):
        self.config = config

        self.experiment_dir = Path(config.output_dir) / config.name
        self.experiment_dir.mkdir(parents=True, exist_ok=True)

        self.metrics_logger = MetricsLogger(str(self.experiment_dir / "logs"))
        self.checkpoint_manager = CheckpointManager(
            str(self.experiment_dir / "checkpoints"),
            keep_last_n=config.keep_last_n_checkpoints
        )

        self.tensorboard_logger = TensorBoardLogger(
            str(self.experiment_dir / "runs")
        ) if config.use_tensorboard else None

        self.wandb_logger = WeightsAndBiasesLogger() if config.use_wandb else None
        self.mlflow_logger = MLflowLogger() if config.use_mlflow else None

        self.start_time = time.time()
        self.current_epoch = 0
        self.current_step = 0

        self.experiment_id = self._generate_experiment_id()

        self._save_config()

    def _generate_experiment_id(self) -> str:
        config_str = json.dumps(vars(self.config), sort_keys=True)
        hash_obj = hashlib.md5(config_str.encode())
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{timestamp}_{hash_obj.hexdigest()[:8]}"

    def _save_config(self):
        config_dict = {
            'experiment_id': self.experiment_id,
            'name': self.config.name,
            'description': self.config.description,
            'tags': self.config.tags,
            'seed': self.config.seed,
            'output_dir': str(self.experiment_dir)
        }

        with open(self.experiment_dir / "config.json", "w") as f:
            json.dump(config_dict, f, indent=2)

    def log_metrics(
        self,
        metrics: Dict[str, float],
        step: Optional[int] = None,
        prefix: str = ""
    ):
        if step is None:
            step = self.current_step

        if prefix:
            metrics = {f"{prefix}/{k}": v for k, v in metrics.items()}

        self.metrics_logger.log_scalars(metrics, step)

        if self.tensorboard_logger:
            self.tensorboard_logger.log_scalars(metrics, step)

        if self.wandb_logger and self.wandb_logger.enabled:
            self.wandb_logger.log_scalars(metrics, step)

        if self.mlflow_logger and self.mlflow_logger.enabled:
            self.mlflow_logger.log_scalars(metrics, step)

    def log_epoch(self, epoch: int, metrics: Dict[str, float]):
        self.current_epoch = epoch

        self.log_metrics(metrics, step=epoch, prefix="epoch")

        elapsed = time.time() - self.start_time

        summary = {
            'epoch': epoch,
            'elapsed_time': elapsed,
            **metrics
        }

        with open(self.experiment_dir / "metrics_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any = None,
        metrics: Optional[Dict[str, float]] = None
    ) -> str:
        filepath = self.checkpoint_manager.save_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=self.current_epoch,
            step=self.current_step,
            metrics=metrics or {}
        )

        return filepath

    def load_checkpoint(
        self,
        filepath: str,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None
    ) -> Dict[str, Any]:
        return self.checkpoint_manager.load_checkpoint(
            filepath, model, optimizer, scheduler
        )

    def finish(self):
        if self.tensorboard_logger:
            self.tensorboard_logger.close()

        if self.wandb_logger and self.wandb_logger.enabled:
            self.wandb_logger.finish()

        if self.mlflow_logger and self.mlflow_logger.enabled:
            self.mlflow_logger.end_run()

        final_metrics = self.metrics_logger.summary()

        with open(self.experiment_dir / "final_metrics.json", "w") as f:
            json.dump(final_metrics, f, indent=2)

        print(f"\nExperiment {self.config.name} completed!")
        print(f"Results saved to: {self.experiment_dir}")


class ExperimentManager:
    def __init__(self, base_dir: str = "./experiments"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

        self.experiments = {}

        self.experiments_index_path = self.base_dir / "experiments_index.json"
        self._load_index()

    def _load_index(self):
        if self.experiments_index_path.exists():
            with open(self.experiments_index_path, 'r') as f:
                self.experiments = json.load(f)

    def _save_index(self):
        with open(self.experiments_index_path, 'w') as f:
            json.dump(self.experiments, f, indent=2)

    def create_experiment(self, config: ExperimentConfig) -> Experiment:
        experiment = Experiment(config)

        self.experiments[experiment.experiment_id] = {
            'name': config.name,
            'id': experiment.experiment_id,
            'config': vars(config),
            'dir': str(experiment.experiment_dir),
            'created_at': time.time()
        }

        self._save_index()

        return experiment

    def get_experiment(self, experiment_id: str) -> Optional[Experiment]:
        if experiment_id not in self.experiments:
            return None

        exp_info = self.experiments[experiment_id]
        config = ExperimentConfig(**exp_info['config'])

        return Experiment(config)

    def list_experiments(self) -> List[Dict[str, Any]]:
        return list(self.experiments.values())

    def compare_experiments(
        self,
        experiment_ids: List[str],
        metric_names: List[str]
    ) -> Dict[str, Dict[str, float]]:
        comparison = {}

        for exp_id in experiment_ids:
            if exp_id not in self.experiments:
                continue

            exp_dir = Path(self.experiments[exp_id]['dir'])
            metrics_path = exp_dir / "metrics_summary.json"

            if metrics_path.exists():
                with open(metrics_path, 'r') as f:
                    metrics = json.load(f)

                comparison[exp_id] = {
                    name: metrics.get(name, float('nan'))
                    for name in metric_names
                }

        return comparison


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


class DistributedLogger:
    def __init__(self, rank: int = 0, world_size: int = 1):
        self.rank = rank
        self.world_size = world_size
        self.is_main_process = rank == 0

    def log(self, message: str, level: str = "info"):
        if self.is_main_process:
            print(f"[Rank {self.rank}] {message}")

    def barrier(self):
        if torch.distributed.is_available():
            torch.distributed.barrier()


class ProgressMonitor:
    def __init__(
        self,
        total_epochs: int,
        total_steps: int,
        log_interval: int = 10
    ):
        self.total_epochs = total_epochs
        self.total_steps = total_steps
        self.log_interval = log_interval

        self.current_epoch = 0
        self.current_step = 0

        self.epoch_start_time = None
        self.total_start_time = time.time()

        self.metrics_history = defaultdict(list)

    def update_epoch(self, epoch: int):
        self.current_epoch = epoch
        self.epoch_start_time = time.time()

    def update_step(self, step: int):
        self.current_step = step

    def log_metrics(self, metrics: Dict[str, float]):
        for name, value in metrics.items():
            self.metrics_history[name].append(value)

        if self.current_step % self.log_interval == 0:
            self._print_progress()

    def _print_progress(self):
        epoch_progress = f"Epoch {self.current_epoch}/{self.total_epochs}"
        step_progress = f"Step {self.current_step}/{self.total_steps}"

        metrics_str = " | ".join([
            f"{k}: {v:.4f}"
            for k, v in list(self.metrics_history.items())[-3:]
        ])

        print(f"{epoch_progress} | {step_progress} | {metrics_str}")

    def finish(self):
        total_time = time.time() - self.total_start_time

        print("\n" + "=" * 60)
        print("Training Complete!")
        print("=" * 60)
        print(f"Total time: {total_time:.2f} seconds")

        for name, values in self.metrics_history.items():
            print(f"{name}: {np.mean(values):.4f} (avg)")


class EarlyStopping:
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = "min"
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode

        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == "min":
            improved = score < (self.best_score - self.min_delta)
        else:
            improved = score > (self.best_score + self.min_delta)

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1

            if self.counter >= self.patience:
                self.early_stop = True
                return True

        return False


class LRSchedulerWrapper:
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler_type: str = "cosine",
        num_epochs: int = 100,
        num_steps_per_epoch: int = 100,
        min_lr: float = 1e-6,
        warmup_epochs: int = 5
    ):
        self.optimizer = optimizer
        self.scheduler_type = scheduler_type
        self.num_epochs = num_epochs
        self.num_steps_per_epoch = num_steps_per_epoch
        self.min_lr = min_lr
        self.warmup_epochs = warmup_epochs

        self.total_steps = num_epochs * num_steps_per_epoch
        self.warmup_steps = warmup_epochs * num_steps_per_epoch

        self.current_step = 0

        self.scheduler = self._create_scheduler()

    def _create_scheduler(self) -> torch.optim.lr_scheduler._LRScheduler:
        if self.scheduler_type == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.total_steps,
                eta_min=self.min_lr
            )
        elif self.scheduler_type == "step":
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.num_steps_per_epoch * 10,
                gamma=0.1
            )
        elif self.scheduler_type == "exponential":
            return torch.optim.lr_scheduler.ExponentialLR(
                self.optimizer,
                gamma=0.95
            )
        elif self.scheduler_type == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=5
            )
        else:
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.num_steps_per_epoch,
                gamma=1.0
            )

    def step(self, metrics: Optional[float] = None):
        self.current_step += 1

        if self.scheduler_type == "plateau":
            if metrics is not None:
                self.scheduler.step(metrics)
        else:
            self.scheduler.step()

    def get_lr(self) -> float:
        return self.optimizer.param_groups[0]['lr']

    def get_warmup_lr(self) -> float:
        if self.current_step < self.warmup_steps:
            return self.min_lr + (self.optimizer.param_groups[0]['lr'] - self.min_lr) * \
                   (self.current_step / self.warmup_steps)
        return self.get_lr()
