#!/usr/bin/env python3
"""Instantiate default ValueBind and print parameter count (no training)."""

from __future__ import annotations

import sys


def main() -> int:
    try:
        from valuebind.models.valuebind import ValueBind, get_default_config
    except ImportError as exc:
        print("Import error (run from `code/` with `pip install -e .`):", exc)
        return 1

    cfg = get_default_config()
    model = ValueBind(cfg)
    n = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("ValueBind default config:")
    print("  UVRS dim:", cfg.uvrs.embedding_dim)
    print("  CMRF heads:", cfg.cmrf.num_heads)
    print("  Numeric input dim:", cfg.numeric_encoder.input_dim)
    print("Parameters:", f"{n:,} (trainable {trainable:,})")
    print("Approx size MB:", f"{model.get_model_size_mb():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
