"""
Thin wrappers around torch.save / torch.load for checkpoints.

Centralizing load/save reduces duplicated magic strings ("model_state_dict", ...)
and gives a single place to tighten security settings (weights_only) by
PyTorch version.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union, cast

import torch

PathLike = Union[str, Path]


def save_checkpoint_dict(
    payload: Dict[str, Any],
    path: PathLike,
    *,
    mkdir: bool = True,
) -> None:
    """Save a checkpoint dictionary to ``path``."""
    path = Path(path)
    if mkdir:
        path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint_dict(
    path: PathLike,
    map_location: Optional[Union[torch.device, str]] = None,
) -> Dict[str, Any]:
    """
    Load a checkpoint dict from disk.

    Uses ``weights_only=False`` for full training checkpoints (optimizer state).
    """
    path = Path(path)
    kwargs: Dict[str, Any] = {"map_location": map_location}
    try:
        obj = torch.load(path, **kwargs, weights_only=False)  # type: ignore[call-arg]
    except TypeError:
        obj = torch.load(path, **kwargs)
    return cast(Dict[str, Any], obj)
