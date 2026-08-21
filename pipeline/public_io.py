"""Helpers for writing portable metadata in public experiment artifacts."""

from __future__ import annotations

from pathlib import Path


def public_path_label(value: str | Path) -> str:
    """Return a portable label without exposing a local absolute path."""

    raw = str(value)
    path = Path(raw).expanduser()
    if path.is_absolute() or path.exists():
        return path.name
    return raw
