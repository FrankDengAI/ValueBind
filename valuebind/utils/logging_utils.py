"""
Logging utilities for ValueBind with support for multiple logging backends.
"""

import os
import sys
import logging
import json
import time
from pathlib import Path
from typing import Optional, Dict, Any, List, Union
from datetime import datetime
from collections import defaultdict
import functools

from torch.utils.tensorboard import SummaryWriter


class ColoredFormatter(logging.Formatter):
    COLORS = {
        'DEBUG': '\033[36m',
        'INFO': '\033[32m',
        'WARNING': '\033[33m',
        'ERROR': '\033[31m',
        'CRITICAL': '\033[35m',
    }
    RESET = '\033[0m'

    def format(self, record):
        log_color = self.COLORS.get(record.levelname, self.RESET)
        record.levelname = f"{log_color}{record.levelname}{self.RESET}"
        return super().format(record)


class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_data = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno
        }
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_data)


class StructuredLogger:
    def __init__(self, name: str, log_dir: Optional[str] = None, level: int = logging.INFO):
        self.name = name
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        self.logger.handlers = []
        self.log_dir = log_dir
        self.metrics_history = defaultdict(list)
        self.scalar_history = defaultdict(list)

        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

    def setup_console_handler(self, use_colors: bool = True):
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(self.logger.level)

        if use_colors:
            formatter = ColoredFormatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
        else:
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )

        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        return self

    def setup_file_handler(self, filename: str, use_json: bool = False):
        if not self.log_dir:
            return self

        file_path = os.path.join(self.log_dir, filename)

        if use_json:
            handler = logging.FileHandler(file_path)
            handler.setFormatter(JSONFormatter())
        else:
            handler = logging.FileHandler(file_path)
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            handler.setFormatter(formatter)

        self.logger.addHandler(handler)
        return self

    def add_handler(self, handler: logging.Handler):
        self.logger.addHandler(handler)
        return self

    def debug(self, msg: str, *args, **kwargs):
        self.logger.debug(msg, *args, **kwargs)

    def info(self, msg: str, *args, **kwargs):
        self.logger.info(msg, *args, **kwargs)

    def warning(self, msg: str, *args, **kwargs):
        self.logger.warning(msg, *args, **kwargs)

    def error(self, msg: str, *args, **kwargs):
        self.logger.error(msg, *args, **kwargs)

    def critical(self, msg: str, *args, **kwargs):
        self.logger.critical(msg, *args, **kwargs)

    def exception(self, msg: str, *args, **kwargs):
        self.logger.exception(msg, *args, **kwargs)

    def log(self, level: int, msg: str, *args, **kwargs):
        self.logger.log(level, msg, *args, **kwargs)

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None, prefix: str = ""):
        timestamp = datetime.now().isoformat()

        for key, value in metrics.items():
            self.scalar_history[key].append({
                "step": step,
                "value": value,
                "timestamp": timestamp,
                "prefix": prefix
            })

        metrics_str = f"{prefix} " if prefix else ""
        if step is not None:
            metrics_str += f"[Step {step}] "
        metrics_str += ", ".join([f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
                                  for k, v in metrics.items()])
        self.logger.info(metrics_str)

    def log_scalar(self, tag: str, value: float, step: Optional[int] = None):
        self.scalar_history[tag].append({"step": step, "value": value})

    def log_scalars(self, main_tag: str, tag_scalar_dict: Dict[str, float], step: Optional[int] = None):
        for tag, value in tag_scalar_dict.items():
            full_tag = f"{main_tag}/{tag}"
            self.log_scalar(full_tag, value, step)

    def log_histogram(self, tag: str, values, step: Optional[int] = None):
        self.metrics_history[tag].append({"step": step, "values": values})

    def log_image(self, tag: str, image, step: Optional[int] = None):
        self.metrics_history[f"{tag}_image"].append({"step": step, "image": image})

    def log_text(self, tag: str, text: str, step: Optional[int] = None):
        self.metrics_history[f"{tag}_text"].append({"step": step, "text": text})

    def log_model_info(self, model):
        num_params = sum(p.numel() for p in model.parameters())
        num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.logger.info(f"Model: {model.__class__.__name__}")
        self.logger.info(f"Total parameters: {num_params:,}")
        self.logger.info(f"Trainable parameters: {num_trainable:,}")

    def get_history(self, tag: str) -> List[Dict[str, Any]]:
        return self.scalar_history.get(tag, [])

    def get_all_history(self) -> Dict[str, List[Dict[str, Any]]]:
        return dict(self.scalar_history)


class TensorBoardLogger:
    def __init__(self, log_dir: str, experiment_name: str = ""):
        self.log_dir = os.path.join(log_dir, experiment_name) if experiment_name else log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=self.log_dir)

    def log_scalar(self, tag: str, value: float, step: int):
        self.writer.add_scalar(tag, value, step)

    def log_scalars(self, main_tag: str, tag_scalar_dict: Dict[str, float], step: int):
        self.writer.add_scalars(main_tag, tag_scalar_dict, step)

    def log_histogram(self, tag: str, values, step: int):
        self.writer.add_histogram(tag, values, step)

    def log_image(self, tag: str, image, step: int):
        self.writer.add_image(tag, image, step)

    def log_images(self, tag: str, images, step: int):
        self.writer.add_images(tag, images, step)

    def log_text(self, tag: str, text: str, step: int):
        self.writer.add_text(tag, text, step)

    def log_figure(self, tag: str, figure, step: int):
        self.writer.add_figure(tag, figure, step)

    def log_graph(self, model, input_to_model):
        self.writer.add_graph(model, input_to_model)

    def close(self):
        self.writer.close()


class WandBLogger:
    def __init__(self, project_name: str, experiment_name: str = "", entity: Optional[str] = None,
                 config: Optional[Dict[str, Any]] = None, **kwargs):
        try:
            import wandb
            self.wandb = wandb
        except ImportError:
            raise ImportError("wandb is not installed. Install with: pip install wandb")

        self.experiment_name = experiment_name
        wandb.init(
            project=project_name,
            name=experiment_name,
            entity=entity,
            config=config,
            **kwargs
        )

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None):
        if step is not None:
            self.wandb.log(metrics, step=step)
        else:
            self.wandb.log(metrics)

    def log_scalar(self, tag: str, value: float, step: int):
        self.wandb.log({tag: value}, step=step)

    def log_scalars(self, main_tag: str, tag_scalar_dict: Dict[str, float], step: int):
        self.wandb.log({f"{main_tag}/{tag}": value for tag, value in tag_scalar_dict.items()}, step=step)

    def finish(self):
        self.wandb.finish()


class MLflowLogger:
    def __init__(self, experiment_name: str, tracking_uri: Optional[str] = None,
                 artifact_location: Optional[str] = None):
        try:
            import mlflow
            self.mlflow = mlflow
        except ImportError:
            raise ImportError("mlflow is not installed. Install with: pip install mlflow")

        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

        mlflow.set_experiment(experiment_name)

        if artifact_location:
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_artifact_location(artifact_location)

        self.run = mlflow.start_run()
        self.run_id = self.run.info.run_id

    def log(self, metrics: Dict[str, float], step: Optional[int] = None):
        for key, value in metrics.items():
            self.mlflow.log_metric(key, value, step=step)

    def log_param(self, key: str, value: Any):
        self.mlflow.log_param(key, value)

    def log_params(self, params: Dict[str, Any]):
        self.mlflow.log_params(params)

    def end_run(self):
        self.mlflow.end_run()


def setup_logger(
    name: str = "valuebind",
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    use_colors: bool = True,
    log_dir: Optional[str] = None,
    use_json: bool = False
) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers = []

    if log_file and log_dir:
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, log_file)
        file_handler = logging.FileHandler(log_path)
        if use_json:
            file_handler.setFormatter(JSONFormatter())
        else:
            file_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)

    if use_colors:
        formatter = ColoredFormatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
    else:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


def create_experiment_dirs(output_dir: str, experiment_name: str) -> Dict[str, str]:
    exp_dir = os.path.join(output_dir, experiment_name)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dirs = {
        "root": exp_dir,
        "checkpoint": os.path.join(exp_dir, "checkpoints"),
        "logs": os.path.join(exp_dir, "logs"),
        "tensorboard": os.path.join(exp_dir, "logs", "tensorboard"),
        "plots": os.path.join(exp_dir, "plots"),
        "predictions": os.path.join(exp_dir, "predictions"),
        "exports": os.path.join(exp_dir, "exports"),
        "cache": os.path.join(exp_dir, ".cache"),
        "temp": os.path.join(exp_dir, "temp"),
        "timestamped": os.path.join(exp_dir, f"run_{timestamp}")
    }

    for name, path in dirs.items():
        os.makedirs(path, exist_ok=True)

    return dirs


def log_metrics(
    logger: logging.Logger,
    metrics: Dict[str, float],
    step: Optional[int] = None,
    prefix: str = ""
):
    metrics_str = f"{prefix} " if prefix else ""
    if step is not None:
        metrics_str += f"[Step {step}] "
    metrics_str += ", ".join([f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
                              for k, v in metrics.items()])
    logger.info(metrics_str)


def log_system_info(logger: logging.Logger):
    import platform
    import psutil

    logger.info("=" * 50)
    logger.info("System Information")
    logger.info("=" * 50)
    logger.info(f"Platform: {platform.platform()}")
    logger.info(f"Python: {platform.python_version()}")
    logger.info(f"PyTorch: {torch.__version__}")

    if torch.cuda.is_available():
        logger.info(f"CUDA Available: Yes")
        logger.info(f"CUDA Version: {torch.version.cuda}")
        logger.info(f"GPU Count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            logger.info(f"GPU {i}: {props.name} ({props.total_memory / 1024**3:.1f} GB)")
    else:
        logger.info("CUDA Available: No")

    logger.info(f"CPU Count: {psutil.cpu_count()}")
    logger.info(f"RAM: {psutil.virtual_memory().total / 1024**3:.1f} GB")

    try:
        import torchvision
        logger.info(f"torchvision: {torchvision.__version__}")
    except ImportError:
        pass

    logger.info("=" * 50)


def log_config(logger: logging.Logger, config: Any, prefix: str = ""):
    logger.info("=" * 50)
    logger.info(f"{prefix}Configuration")
    logger.info("=" * 50)

    if hasattr(config, '__dict__'):
        config_dict = vars(config)
    elif hasattr(config, 'to_dict'):
        config_dict = config.to_dict()
    else:
        config_dict = config

    for key, value in config_dict.items():
        if isinstance(value, dict):
            logger.info(f"{key}:")
            for sub_key, sub_value in value.items():
                logger.info(f"  {sub_key}: {sub_value}")
        else:
            logger.info(f"{key}: {value}")

    logger.info("=" * 50)


def log_model_summary(logger: logging.Logger, model: nn.Module):
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info("=" * 50)
    logger.info("Model Summary")
    logger.info("=" * 50)
    logger.info(f"Architecture: {model.__class__.__name__}")
    logger.info(f"Total Parameters: {num_params:,}")
    logger.info(f"Trainable Parameters: {num_trainable:,}")
    logger.info(f"Non-trainable Parameters: {num_params - num_trainable:,}")

    if hasattr(model, 'config'):
        logger.info(f"Model Config: {model.config}")

    logger.info("=" * 50)


class ProfilerContext:
    def __init__(self, logger: Optional[logging.Logger] = None, enabled: bool = True):
        self.logger = logger
        self.enabled = enabled
        self.start_time = None
        self.results = {}

    def __enter__(self):
        if self.enabled:
            self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.enabled:
            elapsed = time.time() - self.start_time
            if self.logger:
                self.logger.info(f"Elapsed time: {elapsed:.4f} seconds")
            return False

    def checkpoint(self, name: str):
        if self.enabled:
            self.results[name] = time.time() - self.start_time


def timer(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(f"{func.__name__} took {end - start:.4f} seconds")
        return result
    return wrapper


def log_training_progress(epoch: int, num_epochs: int, batch: int, num_batches: int,
                          loss: float, metrics: Dict[str, float], logger: logging.Logger):
    progress = (batch + 1) / num_batches * 100
    metrics_str = ", ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
    logger.info(f"Epoch [{epoch}/{num_epochs}] Batch [{batch}/{num_batches}] ({progress:.1f}%) - Loss: {loss:.4f} - {metrics_str}")
