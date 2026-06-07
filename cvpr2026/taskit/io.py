"""JSON helpers for TaskIT profiles and planning inputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .memory import MemoryPredictor


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, data: Any) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def load_memory_profile(path: str | Path) -> MemoryPredictor:
    return MemoryPredictor.from_dict(load_json(path))


def load_importances(path: str | Path) -> dict[str, float]:
    """Load either ``{"importance": {...}}`` or a direct mapping."""

    data = load_json(path)
    if "importance" in data:
        data = data["importance"]
    return {str(key): float(value) for key, value in data.items()}
