#!/usr/bin/env python3
"""Print torch / CUDA availability and optional third-party imports."""

from __future__ import annotations

import importlib
import sys


def _try(name: str) -> str:
    try:
        mod = importlib.import_module(name)
        ver = getattr(mod, "__version__", "unknown")
        return f"{name}: OK (version {ver})"
    except Exception as exc:  # noqa: BLE001
        return f"{name}: MISSING ({exc.__class__.__name__})"


def main() -> int:
    print("Python:", sys.version.split()[0])
    print(_try("torch"))
    try:
        import torch

        print("CUDA available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("CUDA device:", torch.cuda.get_device_name(0))
    except Exception as exc:  # noqa: BLE001
        print("torch detail error:", exc)

    for pkg in ("torchvision", "transformers", "pandas", "yaml", "sklearn"):
        mod = "sklearn" if pkg == "sklearn" else pkg
        print(_try(mod))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
