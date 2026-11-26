"""Portable path configuration for AdaSieve.

The released code never hard-codes the author's local dataset directory.
Set ``VAD_DATA_ROOT`` to a directory containing the EDSS-style ``list/`` CSVs
and CLIP feature ``.npy`` files.  ``VAD_EDSS_ROOT`` may point to a separate
EDSS checkout containing ``ucf.pth``, ``xd.pth`` and ``src/``; it defaults to
``VAD_DATA_ROOT``.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = ROOT / "results"


def resolve_data_root(explicit: str | Path | None = None) -> Path:
    """Resolve the root directory that contains EDSS-style lists and features."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("VAD_DATA_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return (ROOT / "data" / "EDSS-main").resolve()


def resolve_edss_root(explicit: str | Path | None = None) -> Path:
    """Resolve the optional EDSS teacher checkout used only for label generation."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("VAD_EDSS_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return resolve_data_root()


def resolve_results_dir(explicit: str | Path | None = None) -> Path:
    """Resolve the directory storing checkpoints, prototypes and result JSONs."""
    if explicit:
        path = Path(explicit).expanduser().resolve()
    else:
        env = os.environ.get("VAD_RESULTS_DIR")
        path = Path(env).expanduser().resolve() if env else DEFAULT_RESULTS_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path
