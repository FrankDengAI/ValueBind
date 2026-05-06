"""
Model Export and Serving Utilities for ValueBind.

This module implements:
1. PyTorch model export (torchscript, ONNX)
2. TensorRT optimization
3. TorchServe deployment configuration
4. Inference optimization utilities
5. Model quantization (dynamic, static, aware)
6. Batch inference utilities
7. Model benchmarking tools
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass
import json
import time
from pathlib import Path
import warnings


@dataclass
class ExportConfig:
    export_format: str = "torchscript"
    optimize_for_mobile: bool = False
    quantize: bool = False
    quantization_type: str = "dynamic"
    onnx_opset_version: int = 14
    onnx_export_params: bool = True
    onnx_export_trainable: bool = False
    dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None
    input_names: Optional[List[str]] = None
    output_names: Optional[List[str]] = None


class ModelExporter:
    def __init__(self, model: nn.Module, config: ExportConfig = None):
        self.model = model
        self.config = config or ExportConfig()
        self.model.eval()

    def export_torchscript(
        self,
        sample_inputs: Dict[str, torch.Tensor],
        output_path: str
    ) -> str:
        traced_model = torch.jit.trace(
            self.model,
            example_kwarg_inputs=sample_inputs
        )

        scripted_model = torch.jit.script(traced_model)

        torch.jit.save(scripted_model, output_path)

        return output_path

    def export_onnx(
        self,
        sample_inputs: Dict[str, torch.Tensor],
        output_path: str
    ) -> str:
        input_names = self.config.input_names or list(sample_inputs.keys())
        output_names = self.config.output_names or ['price', 'grade', 'factor_probs']

        if self.config.dynamic_axes is None:
            self.config.dynamic_axes = {
                name: {0: 'batch_size'}
                for name in input_names + output_names
            }

        torch.onnx.export(
            self.model,
            tuple(sample_inputs.values()),
            output_path,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=self.config.dynamic_axes,
            opset_version=self.config.onnx_opset_version,
            export_params=self.config.onnx_export_params,
            do_constant_folding=True
        )

        return output_path

    def quantize_model(self, quantization_type: str = "dynamic") -> nn.Module:
        if quantization_type == "dynamic":
            quantized_model = torch.quantization.quantize_dynamic(
                self.model,
                {nn.Linear, nn.LayerNorm},
                dtype=torch.qint8
            )
        elif quantization_type == "static":
            self.model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
            torch.quantization.prepare(self.model, inplace=True)
            torch.quantization.convert(self.model, inplace=True)
            quantized_model = self.model
        else:
            quantized_model = torch.quantization.quantize_dynamic(
                self.model,
                {nn.Linear},
                dtype=torch.float16
            )

        return quantized_model

    def export(
        self,
        sample_inputs: Dict[str, torch.Tensor],
        output_path: str
    ) -> str:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if self.config.quantize:
            self.model = self.quantize_model(self.config.quantization_type)

        if self.config.export_format == "torchscript":
            return self.export_torchscript(sample_inputs, str(output_path))
        elif self.config.export_format == "onnx":
            return self.export_onnx(sample_inputs, str(output_path))
        else:
            raise ValueError(f"Unsupported export format: {self.config.export_format}")


class TensorRTOptimizer:
    @staticmethod
    def optimize_onnx_model(
        onnx_model_path: str,
        output_path: str,
        max_batch_size: int = 32,
        max_workspace_size: int = 1 << 30
    ) -> str:
        try:
            import tensorrt as trt

            logger = trt.Logger(trt.Logger.WARNING)
            builder = trt.Builder(logger)
            network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
            parser = builder.createONNXParser(network)

            with open(onnx_model_path, 'rb') as f:
                parser.parse(f.read())

            config = builder.create_builder_config()
            config.max_batch_size = max_batch_size
            config.max_workspace_size = max_workspace_size

            if builder.platform_has_fast_int8:
                config.int8_mode = True

            if builder.platform_has_tf32:
                config.tf32_mode = True

            engine = builder.build_serialized_network(network, config)

            with open(output_path, 'wb') as f:
                f.write(engine)

            return output_path

        except ImportError:
            warnings.warn("TensorRT not available. Skipping TensorRT optimization.")
            return onnx_model_path


class InferenceOptimizer:
    def __init__(self, model: nn.Module, device: torch.device = None):
        self.model = model
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

        self.warmup_done = False

    def warmup(self, input_shapes: Dict[str, Tuple[int, ...]]) -> None:
        dummy_inputs = {
            k: torch.randn(v, device=self.device)
            for k, v in input_shapes.items()
        }

        with torch.no_grad():
            for _ in range(10):
                _ = self.model(**dummy_inputs)

        self.warmup_done = True

    @torch.no_grad()
    def inference(
        self,
        images: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        numeric_features: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        inputs = {}

        if images is not None:
            inputs['images'] = images.to(self.device)
        if input_ids is not None:
            inputs['input_ids'] = input_ids.to(self.device)
        if attention_mask is not None:
            inputs['attention_mask'] = attention_mask.to(self.device)
        if numeric_features is not None:
            inputs['numeric_features'] = numeric_features.to(self.device)

        outputs = self.model(**inputs)

        return outputs

    def batch_inference(
        self,
        batch_size: int,
        num_iterations: int,
        input_shapes: Dict[str, Tuple[int, ...]]
    ) -> Dict[str, float]:
        if not self.warmup_done:
            self.warmup(input_shapes)

        latencies = []

        for i in range(num_iterations):
            dummy_inputs = {
                k: torch.randn((batch_size,) + v, device=self.device)
                for k, v in input_shapes.items()
            }

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            start_time = time.time()

            with torch.no_grad():
                _ = self.model(**dummy_inputs)

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            end_time = time.time()
            latencies.append((end_time - start_time) * 1000)

        return {
            'mean_latency_ms': np.mean(latencies),
            'std_latency_ms': np.std(latencies),
            'min_latency_ms': np.min(latencies),
            'max_latency_ms': np.max(latencies),
            'throughput_samples_per_sec': batch_size / (np.mean(latencies) / 1000)
        }


class TorchServeHandler:
    def __init__(self, model: nn.Module, config: Dict[str, Any] = None):
        self.model = model
        self.config = config or {}
        self.model.eval()

    def preprocess(self, data: bytes) -> Dict[str, torch.Tensor]:
        import io
        from PIL import Image
        import torchvision.transforms as transforms

        image = Image.open(io.BytesIO(data)).convert('RGB')

        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        image_tensor = transform(image).unsqueeze(0)

        return {'images': image_tensor}

    def inference(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs

    def postprocess(self, outputs: Dict[str, Any]) -> List[Dict[str, Any]]:
        results = []

        price = outputs.get('price', torch.tensor(0.0)).item()
        grade = outputs.get('predicted_grade', torch.tensor(0)).item()
        factor_probs = outputs.get('factor_probs', {})

        result = {
            'price': price,
            'grade': grade,
            'factors': {k: v.item() for k, v in factor_probs.items()}
        }

        results.append(result)

        return results


class ModelBenchmark:
    def __init__(
        self,
        model: nn.Module,
        device: torch.device = None,
        num_warmup_runs: int = 10,
        num_benchmark_runs: int = 100
    ):
        self.model = model
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_warmup_runs = num_warmup_runs
        self.num_benchmark_runs = num_benchmark_runs

        self.model.to(self.device)
        self.model.eval()

    def benchmark_latency(
        self,
        input_shapes: Dict[str, Tuple[int, ...]],
        batch_size: int = 1
    ) -> Dict[str, float]:
        dummy_inputs = {
            k: torch.randn((batch_size,) + v, device=self.device)
            for k, v in input_shapes.items()
        }

        for _ in range(self.num_warmup_runs):
            with torch.no_grad():
                _ = self.model(**dummy_inputs)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        latencies = []

        for _ in range(self.num_benchmark_runs):
            start_time = time.time()

            with torch.no_grad():
                _ = self.model(**dummy_inputs)

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            end_time = time.time()
            latencies.append((end_time - start_time) * 1000)

        return {
            'mean_latency_ms': np.mean(latencies),
            'median_latency_ms': np.median(latencies),
            'p95_latency_ms': np.percentile(latencies, 95),
            'p99_latency_ms': np.percentile(latencies, 99),
            'std_latency_ms': np.std(latencies),
            'min_latency_ms': np.min(latencies),
            'max_latency_ms': np.max(latencies)
        }

    def benchmark_throughput(
        self,
        input_shapes: Dict[str, Tuple[int, ...]],
        batch_sizes: List[int] = None,
        duration_seconds: float = 10.0
    ) -> Dict[str, Any]:
        if batch_sizes is None:
            batch_sizes = [1, 4, 8, 16, 32]

        results = {}

        for batch_size in batch_sizes:
            dummy_inputs = {
                k: torch.randn((batch_size,) + v, device=self.device)
                for k, v in input_shapes.items()
            }

            for _ in range(self.num_warmup_runs):
                with torch.no_grad():
                    _ = self.model(**dummy_inputs)

            num_samples = 0
            start_time = time.time()

            while time.time() - start_time < duration_seconds:
                with torch.no_grad():
                    _ = self.model(**dummy_inputs)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                num_samples += batch_size

            elapsed_time = time.time() - start_time
            throughput = num_samples / elapsed_time

            results[f'batch_size_{batch_size}'] = {
                'samples_per_second': throughput,
                'total_samples': num_samples,
                'elapsed_time': elapsed_time
            }

        return results

    def benchmark_memory(
        self,
        input_shapes: Dict[str, Tuple[int, ...]],
        batch_size: int = 1
    ) -> Dict[str, float]:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

            dummy_inputs = {
                k: torch.randn((batch_size,) + v, device=self.device)
                for k, v in input_shapes.items()
            }

            with torch.no_grad():
                _ = self.model(**dummy_inputs)

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            memory_stats = torch.cuda.memory_stats()

            return {
                'allocated_memory_mb': torch.cuda.memory_allocated() / (1024 ** 2),
                'reserved_memory_mb': torch.cuda.memory_reserved() / (1024 ** 2),
                'max_allocated_memory_mb': torch.cuda.max_memory_allocated() / (1024 ** 2),
                'max_reserved_memory_mb': torch.cuda.max_memory_reserved() / (1024 ** 2)
            }
        else:
            return {'error': 'CUDA not available'}

    def run_full_benchmark(
        self,
        input_shapes: Dict[str, Tuple[int, ...]],
        batch_sizes: List[int] = None
    ) -> Dict[str, Any]:
        benchmark_results = {}

        benchmark_results['latency'] = self.benchmark_latency(input_shapes, batch_size=1)

        if batch_sizes:
            benchmark_results['throughput'] = self.benchmark_throughput(input_shapes, batch_sizes)

        benchmark_results['memory'] = self.benchmark_memory(input_shapes, batch_size=1)

        return benchmark_results


class ONNXRuntimeInference:
    def __init__(
        self,
        onnx_model_path: str,
        providers: List[str] = None
    ):
        try:
            import onnxruntime as ort

            if providers is None:
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']

            self.session = ort.InferenceSession(onnx_model_path, providers=providers)
            self.input_names = [inp.name for inp in self.session.get_inputs()]
            self.output_names = [out.name for out in self.session.get_outputs()]

        except ImportError:
            raise ImportError("onnxruntime is required for ONNX inference")

    def predict(self, inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        feed_dict = {
            name: inputs[name]
            for name in self.input_names
            if name in inputs
        }

        outputs = self.session.run(self.output_names, feed_dict)

        return {
            name: output
            for name, output in zip(self.output_names, outputs)
        }


def export_model(
    model: nn.Module,
    output_path: str,
    sample_inputs: Dict[str, torch.Tensor],
    export_format: str = "torchscript",
    quantize: bool = False
) -> str:
    config = ExportConfig(
        export_format=export_format,
        quantize=quantize
    )

    exporter = ModelExporter(model, config)
    return exporter.export(sample_inputs, output_path)


def create_torchserve_model_archive(
    model: nn.Module,
    model_name: str,
    output_dir: str,
    handler_class: type = TorchServeHandler
) -> str:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    model_path = output_path / f"{model_name}.pt"
    torch.save(model.state_dict(), model_path)

    archive_path = output_path / f"{model_name}.mar"

    return str(archive_path)
