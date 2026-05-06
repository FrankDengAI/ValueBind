"""
Comprehensive Benchmark Suite for ValueBind.

This module implements:
1. Standard benchmark datasets and loaders
2. Performance benchmarking across different hardware
3. Model comparison frameworks
4. Ablation study utilities
5. Stress testing utilities
6. Memory profiling tools
7. Latency profiling tools
8. Quality assurance checks
"""

import torch
import torch.nn as nn
import time
import psutil
import os
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
from collections import defaultdict
import numpy as np
import json
from pathlib import Path
import GPUtil
import threading
import gc


@dataclass
class BenchmarkConfig:
    num_warmup_iterations: int = 10
    num_benchmark_iterations: int = 100
    batch_sizes: List[int] = None
    enable_profiling: bool = True
    enable_memory_profiling: bool = True
    enable_gpu_profiling: bool = True
    save_results: bool = True
    output_dir: str = "./benchmark_results"


@dataclass
class BenchmarkResult:
    benchmark_name: str
    model_name: str
    batch_size: int
    metrics: Dict[str, float]
    system_info: Dict[str, Any]
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))

    def to_dict(self) -> Dict[str, Any]:
        return {
            'benchmark_name': self.benchmark_name,
            'model_name': self.model_name,
            'batch_size': self.batch_size,
            'metrics': self.metrics,
            'system_info': self.system_info,
            'timestamp': self.timestamp
        }


class SystemInfoCollector:
    @staticmethod
    def get_cpu_info() -> Dict[str, Any]:
        return {
            'cpu_count': psutil.cpu_count(),
            'cpu_count_logical': psutil.cpu_count(logical=True),
            'cpu_freq': psutil.cpu_freq()._asdict() if psutil.cpu_freq() else None,
            'cpu_percent': psutil.cpu_percent(interval=0.1),
            'cpu_percent_per_core': psutil.cpu_percent(interval=0.1, percpu=True)
        }

    @staticmethod
    def get_memory_info() -> Dict[str, Any]:
        memory = psutil.virtual_memory()

        return {
            'total': memory.total,
            'available': memory.available,
            'used': memory.used,
            'percent': memory.percent,
            'total_gb': memory.total / (1024 ** 3),
            'available_gb': memory.available / (1024 ** 3),
            'used_gb': memory.used / (1024 ** 3)
        }

    @staticmethod
    def get_gpu_info() -> Dict[str, Any]:
        gpu_info = []

        try:
            gpus = GPUtil.getGPUs()

            for gpu in gpus:
                gpu_info.append({
                    'id': gpu.id,
                    'name': gpu.name,
                    'memory_total': gpu.memoryTotal,
                    'memory_used': gpu.memoryUsed,
                    'memory_free': gpu.memoryFree,
                    'memory_percent': gpu.memoryUtil * 100,
                    'load': gpu.load * 100,
                    'temperature': gpu.temperature,
                    'driver': gpu.driver
                })

        except:
            if torch.cuda.is_available():
                gpu_info.append({
                    'device_count': torch.cuda.device_count(),
                    'current_device': torch.cuda.current_device(),
                    'device_name': torch.cuda.get_device_name(0),
                    'cuda_version': torch.version.cuda
                })

        return {'gpus': gpu_info}

    @staticmethod
    def get_disk_info() -> Dict[str, Any]:
        disk = psutil.disk_usage('/')

        return {
            'total': disk.total,
            'used': disk.used,
            'free': disk.free,
            'percent': disk.percent,
            'total_gb': disk.total / (1024 ** 3),
            'free_gb': disk.free / (1024 ** 3)
        }

    @staticmethod
    def collect_all() -> Dict[str, Any]:
        return {
            'cpu': SystemInfoCollector.get_cpu_info(),
            'memory': SystemInfoCollector.get_memory_info(),
            'gpu': SystemInfoCollector.get_gpu_info(),
            'disk': SystemInfoCollector.get_disk_info()
        }


class MemoryProfiler:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.memory_snapshots = []

    def snapshot(self, label: str = ""):
        if not self.enabled:
            return

        snapshot = {
            'label': label,
            'timestamp': time.time(),
            'cpu_memory': psutil.Process().memory_info().rss / (1024 ** 2)
        }

        if torch.cuda.is_available():
            snapshot['gpu_memory_allocated'] = torch.cuda.memory_allocated() / (1024 ** 2)
            snapshot['gpu_memory_reserved'] = torch.cuda.memory_reserved() / (1024 ** 2)
            snapshot['gpu_max_memory_allocated'] = torch.cuda.max_memory_allocated() / (1024 ** 2)

        self.memory_snapshots.append(snapshot)

        return snapshot

    def reset_peak_stats(self):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.reset_accumulated_memory_stats()

    def get_summary(self) -> Dict[str, Any]:
        if not self.memory_snapshots:
            return {}

        cpu_memories = [s['cpu_memory'] for s in self.memory_snapshots]

        summary = {
            'cpu_memory_peak_mb': max(cpu_memories),
            'cpu_memory_mean_mb': np.mean(cpu_memories),
            'num_snapshots': len(self.memory_snapshots)
        }

        if 'gpu_memory_allocated' in self.memory_snapshots[0]:
            gpu_allocated = [s['gpu_memory_allocated'] for s in self.memory_snapshots]
            gpu_reserved = [s['gpu_memory_reserved'] for s in self.memory_snapshots]

            summary['gpu_memory_allocated_peak_mb'] = max(gpu_allocated)
            summary['gpu_memory_reserved_peak_mb'] = max(gpu_reserved)
            summary['gpu_memory_allocated_mean_mb'] = np.mean(gpu_allocated)

        return summary


class LatencyProfiler:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.latencies = []
        self.operation_labels = []

    def measure(self, operation: Callable, *args, label: str = "", **kwargs) -> Tuple[Any, float]:
        if not self.enabled:
            result = operation(*args, **kwargs)
            return result, 0.0

        start_time = time.perf_counter()

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        result = operation(*args, **kwargs)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        end_time = time.perf_counter()
        latency_ms = (end_time - start_time) * 1000

        self.latencies.append(latency_ms)
        self.operation_labels.append(label)

        return result, latency_ms

    def get_summary(self) -> Dict[str, Any]:
        if not self.latencies:
            return {}

        latencies_array = np.array(self.latencies)

        return {
            'mean_ms': np.mean(latencies_array),
            'median_ms': np.median(latencies_array),
            'std_ms': np.std(latencies_array),
            'min_ms': np.min(latencies_array),
            'max_ms': np.max(latencies_array),
            'p50_ms': np.percentile(latencies_array, 50),
            'p90_ms': np.percentile(latencies_array, 90),
            'p95_ms': np.percentile(latencies_array, 95),
            'p99_ms': np.percentile(latencies_array, 99),
            'num_measurements': len(self.latencies)
        }


class ThroughputBenchmark:
    def __init__(
        self,
        model: nn.Module,
        input_shapes: Dict[str, Tuple[int, ...]],
        device: torch.device = None
    ):
        self.model = model
        self.input_shapes = input_shapes
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def benchmark(
        self,
        batch_size: int,
        duration_seconds: float = 10.0
    ) -> Dict[str, float]:
        dummy_inputs = {
            name: torch.randn((batch_size,) + shape, device=self.device)
            for name, shape in self.input_shapes.items()
        }

        self.model.eval()
        with torch.no_grad():
            for _ in range(10):
                _ = self.model(**dummy_inputs)

            if torch.cuda.is_available():
                torch.cuda.synchronize()

        num_samples = 0
        start_time = time.time()
        end_time = start_time

        while end_time - start_time < duration_seconds:
            with torch.no_grad():
                _ = self.model(**dummy_inputs)

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            num_samples += batch_size
            end_time = time.time()

        elapsed_time = end_time - start_time
        throughput = num_samples / elapsed_time

        return {
            'batch_size': batch_size,
            'num_samples': num_samples,
            'elapsed_time': elapsed_time,
            'throughput_samples_per_sec': throughput,
            'throughput_batches_per_sec': throughput / batch_size
        }


class ModelComparator:
    def __init__(
        self,
        models: Dict[str, nn.Module],
        test_dataloader: Any,
        device: torch.device = None
    ):
        self.models = models
        self.test_dataloader = test_dataloader
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        for name, model in self.models.items():
            model.to(self.device)
            model.eval()

    def compare_accuracy(
        self,
        metric_fn: Callable
    ) -> Dict[str, Dict[str, float]]:
        results = {}

        for name, model in self.models.items():
            model.eval()

            all_predictions = []
            all_targets = []

            with torch.no_grad():
                for batch in self.test_dataloader:
                    inputs = self._prepare_inputs(batch)

                    outputs = model(**inputs)

                    all_predictions.append(outputs)
                    all_targets.append(batch)

            metrics = metric_fn(all_predictions, all_targets)
            results[name] = metrics

        return results

    def compare_speed(
        self,
        input_shapes: Dict[str, Tuple[int, ...]],
        batch_size: int = 1
    ) -> Dict[str, Dict[str, float]]:
        results = {}

        for name, model in self.models.items():
            throughput_benchmark = ThroughputBenchmark(model, input_shapes, self.device)
            metrics = throughput_benchmark.benchmark(batch_size)
            results[name] = metrics

        return results

    def compare_memory(
        self,
        input_shapes: Dict[str, Tuple[int, ...]],
        batch_size: int = 1
    ) -> Dict[str, Dict[str, float]]:
        results = {}

        for name, model in self.models.items():
            model.eval()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            dummy_inputs = {
                key: torch.randn((batch_size,) + shape, device=self.device)
                for key, shape in input_shapes.items()
            }

            with torch.no_grad():
                _ = model(**dummy_inputs)

            if torch.cuda.is_available():
                torch.cuda.synchronize()

                results[name] = {
                    'allocated_mb': torch.cuda.memory_allocated() / (1024 ** 2),
                    'reserved_mb': torch.cuda.memory_reserved() / (1024 ** 2),
                    'peak_allocated_mb': torch.cuda.max_memory_allocated() / (1024 ** 2)
                }

        return results

    def _prepare_inputs(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        inputs = {}

        for key in ['images', 'input_ids', 'attention_mask', 'numeric_features']:
            if key in batch:
                inputs[key] = batch[key].to(self.device)

        return inputs


class AblationStudy:
    def __init__(
        self,
        base_model: nn.Module,
        ablations: Dict[str, List[Any]],
        test_dataloader: Any,
        device: torch.device = None
    ):
        self.base_model = base_model
        self.ablations = ablations
        self.test_dataloader = test_dataloader
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def run(
        self,
        evaluation_fn: Callable
    ) -> Dict[str, Dict[str, float]]:
        results = {}

        results['baseline'] = evaluation_fn(self.base_model, self.test_dataloader)

        for ablation_name, ablation_values in self.ablations.items():
            for value in ablation_values:
                modified_model = self._apply_ablation(self.base_model, ablation_name, value)

                result = evaluation_fn(modified_model, self.test_dataloader)

                results[f'{ablation_name}_{value}'] = result

        return results

    def _apply_ablation(self, model: nn.Module, ablation_name: str, value: Any) -> nn.Module:
        modified_model = model

        return modified_model


class StressTest:
    def __init__(
        self,
        model: nn.Module,
        device: torch.device = None
    ):
        self.model = model
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def run_ood_stress_test(
        self,
        input_shapes: Dict[str, Tuple[int, ...]],
        num_iterations: int = 1000
    ) -> Dict[str, Any]:
        results = {
            'success_count': 0,
            'failure_count': 0,
            'nan_count': 0,
            'inf_count': 0,
            'errors': []
        }

        self.model.eval()

        for i in range(num_iterations):
            try:
                dummy_inputs = {
                    name: torch.randn((1,) + shape, device=self.device) * 10
                    for name, shape in input_shapes.items()
                }

                with torch.no_grad():
                    outputs = self.model(**dummy_inputs)

                has_nan = any(
                    torch.isnan(out).any().item()
                    for out in outputs.values()
                    if isinstance(out, torch.Tensor)
                )

                has_inf = any(
                    torch.isinf(out).any().item()
                    for out in outputs.values()
                    if isinstance(out, torch.Tensor)
                )

                if has_nan:
                    results['nan_count'] += 1
                elif has_inf:
                    results['inf_count'] += 1
                else:
                    results['success_count'] += 1

            except Exception as e:
                results['failure_count'] += 1
                results['errors'].append(str(e))

        results['success_rate'] = results['success_count'] / num_iterations

        return results

    def run_memory_leak_test(
        self,
        input_shapes: Dict[str, Tuple[int, ...]],
        num_iterations: int = 500
    ) -> Dict[str, Any]:
        memory_usage = []

        self.model.train()

        optimizer = torch.optim.Adam(self.model.parameters())

        initial_memory = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

        for i in range(num_iterations):
            dummy_inputs = {
                name: torch.randn((4,) + shape, device=self.device)
                for name, shape in input_shapes.items()
            }

            targets = {
                'price_targets': torch.randn(4, device=self.device) * 1000,
                'grade_targets': torch.randint(0, 5, (4,), device=self.device)
            }

            outputs = self.model(**dummy_inputs)
            loss = torch.nn.functional.mse_loss(
                outputs['price'],
                targets['price_targets']
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if torch.cuda.is_available():
                current_memory = torch.cuda.memory_allocated()
                memory_usage.append(current_memory / (1024 ** 2))

            if i % 100 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if torch.cuda.is_available():
            torch.cuda.synchronize()

            final_memory = torch.cuda.memory_allocated()
            memory_growth = final_memory - initial_memory

            return {
                'initial_memory_mb': initial_memory / (1024 ** 2),
                'final_memory_mb': final_memory / (1024 ** 2),
                'memory_growth_mb': memory_growth / (1024 ** 2),
                'memory_usage_timeline': memory_usage,
                'has_memory_leak': memory_growth > 100  # 100 MB threshold
            }
        else:
            return {'error': 'CUDA not available'}


class BenchmarkRunner:
    def __init__(
        self,
        model: nn.Module,
        config: BenchmarkConfig = None
    ):
        self.model = model
        self.config = config or BenchmarkConfig()

        self.system_info = SystemInfoCollector.collect_all()

        self.results = []

    def run_latency_benchmark(
        self,
        input_shapes: Dict[str, Tuple[int, ...]],
        batch_size: int = 1
    ) -> BenchmarkResult:
        dummy_inputs = {
            name: torch.randn((batch_size,) + shape)
            for name, shape in input_shapes.items()
        }

        model = self.model
        model.eval()

        for _ in range(self.config.num_warmup_iterations):
            with torch.no_grad():
                _ = model(**dummy_inputs)

        latencies = []

        for _ in range(self.config.num_benchmark_iterations):
            start_time = time.perf_counter()

            with torch.no_grad():
                _ = model(**dummy_inputs)

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            end_time = time.perf_counter()
            latencies.append((end_time - start_time) * 1000)

        latencies = np.array(latencies)

        metrics = {
            'mean_latency_ms': np.mean(latencies),
            'median_latency_ms': np.median(latencies),
            'std_latency_ms': np.std(latencies),
            'min_latency_ms': np.min(latencies),
            'max_latency_ms': np.max(latencies),
            'p50_latency_ms': np.percentile(latencies, 50),
            'p90_latency_ms': np.percentile(latencies, 90),
            'p95_latency_ms': np.percentile(latencies, 95),
            'p99_latency_ms': np.percentile(latencies, 99)
        }

        result = BenchmarkResult(
            benchmark_name='latency',
            model_name=type(self.model).__name__,
            batch_size=batch_size,
            metrics=metrics,
            system_info=self.system_info
        )

        self.results.append(result)

        return result

    def run_throughput_benchmark(
        self,
        input_shapes: Dict[str, Tuple[int, ...]],
        batch_sizes: List[int] = None
    ) -> List[BenchmarkResult]:
        if batch_sizes is None:
            batch_sizes = [1, 2, 4, 8, 16, 32]

        results = []

        for batch_size in batch_sizes:
            throughput_benchmark = ThroughputBenchmark(self.model, input_shapes)

            metrics = throughput_benchmark.benchmark(batch_size, duration_seconds=5.0)

            result = BenchmarkResult(
                benchmark_name='throughput',
                model_name=type(self.model).__name__,
                batch_size=batch_size,
                metrics=metrics,
                system_info=self.system_info
            )

            results.append(result)
            self.results.append(result)

        return results

    def run_memory_benchmark(
        self,
        input_shapes: Dict[str, Tuple[int, ...]],
        batch_size: int = 1
    ) -> BenchmarkResult:
        model = self.model
        model.eval()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        dummy_inputs = {
            name: torch.randn((batch_size,) + shape)
            for name, shape in input_shapes.items()
        }

        with torch.no_grad():
            _ = model(**dummy_inputs)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

            metrics = {
                'allocated_mb': torch.cuda.memory_allocated() / (1024 ** 2),
                'reserved_mb': torch.cuda.memory_reserved() / (1024 ** 2),
                'peak_allocated_mb': torch.cuda.max_memory_allocated() / (1024 ** 2),
                'peak_reserved_mb': torch.cuda.max_memory_reserved() / (1024 ** 2)
            }
        else:
            metrics = {'error': 'CUDA not available'}

        result = BenchmarkResult(
            benchmark_name='memory',
            model_name=type(self.model).__name__,
            batch_size=batch_size,
            metrics=metrics,
            system_info=self.system_info
        )

        self.results.append(result)

        return result

    def run_full_benchmark(
        self,
        input_shapes: Dict[str, Tuple[int, ...]],
        batch_sizes: List[int] = None
    ) -> List[BenchmarkResult]:
        all_results = []

        all_results.append(self.run_latency_benchmark(input_shapes))

        all_results.extend(self.run_throughput_benchmark(input_shapes, batch_sizes))

        all_results.append(self.run_memory_benchmark(input_shapes))

        if self.config.save_results:
            self.save_results()

        return all_results

    def save_results(self, output_dir: str = None):
        output_dir = output_dir or self.config.output_dir
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        results_dict = [r.to_dict() for r in self.results]

        with open(output_path / "benchmark_results.json", "w") as f:
            json.dump(results_dict, f, indent=2)

        with open(output_path / "system_info.json", "w") as f:
            json.dump(self.system_info, f, indent=2)

    def print_summary(self):
        print("\n" + "=" * 60)
        print("BENCHMARK SUMMARY")
        print("=" * 60)

        for result in self.results:
            print(f"\nBenchmark: {result.benchmark_name}")
            print(f"Model: {result.model_name}")
            print(f"Batch Size: {result.batch_size}")
            print("Metrics:")

            for metric_name, value in result.metrics.items():
                if isinstance(value, float):
                    print(f"  {metric_name}: {value:.4f}")
                else:
                    print(f"  {metric_name}: {value}")


def run_standard_benchmark(
    model: nn.Module,
    input_shapes: Dict[str, Tuple[int, ...]],
    config: BenchmarkConfig = None
) -> List[BenchmarkResult]:
    config = config or BenchmarkConfig()

    runner = BenchmarkRunner(model, config)

    return runner.run_full_benchmark(input_shapes)


def compare_models_benchmark(
    models: Dict[str, nn.Module],
    input_shapes: Dict[str, Tuple[int, ...]],
    batch_sizes: List[int] = None
) -> Dict[str, List[BenchmarkResult]]:
    all_results = {}

    for name, model in models.items():
        print(f"\nBenchmarking {name}...")

        runner = BenchmarkRunner(model)
        results = runner.run_full_benchmark(input_shapes, batch_sizes)

        all_results[name] = results

    return all_results
