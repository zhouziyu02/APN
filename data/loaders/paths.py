"""Resolve processed tensor paths (``processed/`` or dataset root)."""

from __future__ import annotations

from pathlib import Path


def resolve_pt_path(root: str | Path, filename: str) -> Path:
    """Return existing ``{root}/processed/{filename}`` or ``{root}/{filename}``."""
    root = Path(root)
    candidates = [root / "processed" / filename, root / filename]
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def pt_exists(root: str | Path, filename: str) -> bool:
    return resolve_pt_path(root, filename).is_file()
