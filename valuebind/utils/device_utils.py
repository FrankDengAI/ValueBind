"""
Device utilities for ValueBind including GPU management, distributed training, and mixed precision support.
"""

import os
import random
import logging
import numpy as np
from typing import Optional, List, Union, Dict, Any
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.cpp_extension import CUDAExtension

logger = logging.getLogger(__name__)


def get_device(device: Optional[str] = None) -> torch.device:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def get_default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_available_devices() -> List[str]:
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")
    return devices


def get_gpu_count() -> int:
    if torch.cuda.is_available():
        return torch.cuda.device_count()
    return 0


def get_gpu_memory_info(device_id: int = 0) -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {"allocated_gb": 0.0, "reserved_gb": 0.0, "free_gb": 0.0, "total_gb": 0.0}

    allocated = torch.cuda.memory_allocated(device_id) / (1024 ** 3)
    reserved = torch.cuda.memory_reserved(device_id) / (1024 ** 3)
    total = torch.cuda.get_device_properties(device_id).total_memory / (1024 ** 3)
    free = total - allocated

    return {
        "allocated_gb": allocated,
        "reserved_gb": reserved,
        "free_gb": free,
        "total_gb": total
    }


def get_all_gpu_memory_info() -> List[Dict[str, float]]:
    num_gpus = get_gpu_count()
    return [get_gpu_memory_info(i) for i in range(num_gpus)]


def set_device(device_id: int):
    if torch.cuda.is_available():
        torch.cuda.set_device(device_id)


def empty_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def reset_peak_memory_stats(device_id: Optional[int] = None):
    if torch.cuda.is_available():
        if device_id is not None:
            torch.cuda.reset_peak_memory_stats(device_id)
        else:
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)


def get_peak_memory_usage(device_id: int = 0) -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated(device_id) / (1024 ** 3)


def get_current_memory_usage(device_id: int = 0) -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated(device_id) / (1024 ** 3)


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def wait_for_device(device_id: int = 0):
    if torch.cuda.is_available():
        torch.cuda.current_stream().synchronize()


def create_stream():
    if torch.cuda.is_available():
        return torch.cuda.Stream()
    return None


@contextmanager
def cuda_memory_tracker(device_id: int = 0):
    initial_allocated = get_current_memory_usage(device_id)
    initial_reserved = torch.cuda.memory_reserved(device_id) / (1024 ** 3) if torch.cuda.is_available() else 0.0

    yield

    final_allocated = get_current_memory_usage(device_id)
    final_reserved = torch.cuda.memory_reserved(device_id) / (1024 ** 3) if torch.cuda.is_available() else 0.0

    logger.debug(f"Memory change: allocated={final_allocated - initial_allocated:.3f}GB, "
                 f"reserved={final_reserved - initial_reserved:.3f}GB")


@contextmanager
def inference_mode():
    with torch.inference_mode():
        yield


@contextmanager
def no_grad():
    with torch.no_grad():
        yield


def set_seed(seed: int = 42, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.benchmark = True

    if hasattr(torch, 'mps'):
        torch.mps.manual_seed(seed)


def set_global_seed(seed: int):
    set_seed(seed)


def get_random_state() -> Dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_random_state(state: Dict[str, Any]):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def move_to_device(obj, device: Union[torch.device, str]):
    if isinstance(device, str):
        device = torch.device(device)

    if torch.is_tensor(obj):
        return obj.to(device)
    elif isinstance(obj, nn.Module):
        return obj.to(device)
    elif isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [move_to_device(v, device) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(move_to_device(v, device) for v in obj)
    return obj


def to_cpu(tensor: Union[torch.Tensor, List[torch.Tensor], tuple]) -> Union[torch.Tensor, List[torch.Tensor], tuple]:
    if isinstance(tensor, (list, tuple)):
        return type(tensor)([to_cpu(t) for t in tensor])
    return tensor.cpu()


def to_cuda(tensor: Union[torch.Tensor, List[torch.Tensor], tuple], device: int = 0) -> Union[torch.Tensor, List[torch.Tensor], tuple]:
    if isinstance(tensor, (list, tuple)):
        return type(tensor)([to_cuda(t, device) for t in tensor])
    return tensor.cuda(device)


def get_tensor_info(tensor: torch.Tensor) -> Dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "requires_grad": tensor.requires_grad,
        "is_contiguous": tensor.is_contiguous(),
        "numel": tensor.numel(),
        "stride": tensor.stride(),
    }


def summarize_tensor(tensor: torch.Tensor, name: str = "Tensor") -> str:
    info = get_tensor_info(tensor)
    return f"{name}: shape={info['shape']}, dtype={info['dtype']}, device={info['device']}"


def is_contiguous_tensor(tensor: torch.Tensor) -> bool:
    return tensor.is_contiguous(memory_format=torch.channels_last) or tensor.is_contiguous()


def channels_last_to_channels_first(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dim() == 4:
        return tensor.contiguous(memory_format=torch.channels_last).permute(0, 3, 1, 2)
    return tensor


def channels_first_to_channels_last(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dim() == 4:
        return tensor.contiguous(memory_format=torch.channels_first).permute(0, 2, 3, 1)
    return tensor


def get_model_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def is_distributed_available() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    if is_distributed_available():
        return dist.get_world_size()
    return 1


def get_rank() -> int:
    if is_distributed_available():
        return dist.get_rank()
    return 0


def is_main_process() -> bool:
    return get_rank() == 0


def barrier():
    if is_distributed_available():
        dist.barrier()


def all_reduce(tensor: torch.Tensor, op=dist.ReduceOp.SUM):
    if is_distributed_available():
        dist.all_reduce(tensor, op=op)


def all_gather(tensor: torch.Tensor):
    if not is_distributed_available():
        return [tensor]

    world_size = get_world_size()
    gathered = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor)
    return gathered


def reduce_tensor(tensor: torch.Tensor, dst: int = 0, op=dist.ReduceOp.SUM):
    if not is_distributed_available():
        return tensor

    world_size = get_world_size()
    if world_size == 1:
        return tensor

    tensor = tensor.clone()
    dist.reduce(tensor, dst, op=op)
    return tensor


def broadcast_tensor(tensor: torch.Tensor, src: int = 0):
    if not is_distributed_available():
        return tensor

    dist.broadcast(tensor, src)
    return tensor


def setup_distributed(backend: str = "nccl", init_method: Optional[str] = None,
                      world_size: Optional[int] = None, rank: Optional[int] = None,
                      master_addr: str = "localhost", master_port: int = 29500):
    if world_size is None:
        world_size = int(os.environ.get("WORLD_SIZE", torch.cuda.device_count()))

    if rank is None:
        rank = int(os.environ.get("RANK", 0))

    if init_method is None:
        os.environ["MASTER_ADDR"] = master_addr
        os.environ["MASTER_PORT"] = str(master_port)
        init_method = "env://"

    if not dist.is_initialized():
        dist.init_process_group(
            backend=backend,
            init_method=init_method,
            world_size=world_size,
            rank=rank
        )

    if torch.cuda.is_available():
        torch.cuda.set_device(rank % torch.cuda.device_count())

    return world_size, rank


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


class DistributedContext:
    def __init__(self, backend: str = "nccl", master_addr: str = "localhost", master_port: int = 29500):
        self.backend = backend
        self.master_addr = master_addr
        self.master_port = master_port
        self.world_size = 0
        self.rank = 0
        self.is_distributed = False

    def __enter__(self):
        if torch.cuda.is_available() and torch.cuda.device_count() > 1:
            self.world_size, self.rank = setup_distributed(
                backend=self.backend,
                master_addr=self.master_addr,
                master_port=self.master_port
            )
            self.is_distributed = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.is_distributed:
            cleanup_distributed()
        return False


def get_autocast_dtype(enabled: bool = True, use_bf16: bool = False) -> Optional[torch.dtype]:
    if not enabled:
        return None
    return torch.bfloat16 if use_bf16 else torch.float16


@contextmanager
def autocast_context(enabled: bool = True, use_bf16: bool = False, device_type: str = "cuda"):
    if enabled and torch.cuda.is_available():
        dtype = get_autocast_dtype(enabled=True, use_bf16=use_bf16)
        with torch.cuda.amp.autocast(dtype=dtype, device_type=device_type):
            yield
    else:
        yield


def get_gradient_scaler():
    return torch.cuda.amp.GradScaler()


class FP16Guard:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled and torch.cuda.is_available()

    def __enter__(self):
        if self.enabled:
            self.scaler = torch.cuda.amp.GradScaler()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.enabled:
            del self.scaler
        return False


def apply_torch_memory_utils():
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(1.0)
        torch.cuda.empty_cache()
