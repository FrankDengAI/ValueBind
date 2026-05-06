"""
Resolve repository-relative paths in a predictable way.

`repo_root()` walks upward from this file until it finds a directory that
contains both `valuebind/` and `setup.py` (typical `code/` layout). If not
found, falls back to the parent of the installed package.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

PathLike = Union[str, Path]


def repo_root(marker_files: Optional[tuple[str, ...]] = None) -> Path:
    """
    Best-effort project root for the `code/` tree.

    Args:
        marker_files: If provided, a directory must contain all of these names
            to be accepted as root. Default: ("setup.py", "requirements.txt").
    """
    if marker_files is None:
        marker_files = ("setup.py", "requirements.txt")

    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if all((parent / name).is_file() for name in marker_files):
            return parent
    # Installed package: `.../site-packages/valuebind/io/paths.py`
    return here.parents[3]


def ensure_dir(path: PathLike) -> Path:
    """Create directory if missing; return resolved Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p.resolve()


def timestamped_subdir(base: PathLike, prefix: str = "run") -> Path:
    """Create `{base}/{prefix}_YYYYMMDD_HHMMSS` and return it."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sub = Path(base) / f"{prefix}_{stamp}"
    return ensure_dir(sub)


def expand_env(path: PathLike) -> Path:
    """Expand user and environment variables in a path string."""
    return Path(os.path.expandvars(os.path.expanduser(str(path)))).resolve()
