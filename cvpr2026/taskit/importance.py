"""Importance and similarity utilities for TaskIT.

The functions in this module implement the model-agnostic parts of
TaskIT's cross-task importance transfer. They accept plain Python
sequences and also work with common tensor objects that expose
``detach``/``reshape`` or ``ravel``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real
from typing import Any


def _flatten(values: Any) -> list[float]:
    """Return a flat float list from nested arrays, tensors, or scalars."""

    if isinstance(values, Real):
        return [float(values)]

    if hasattr(values, "detach"):
        values = values.detach()
        if hasattr(values, "float"):
            values = values.float()
        values = values.reshape(-1).cpu().tolist()
    elif hasattr(values, "ravel") and callable(values.ravel):
        values = values.ravel().tolist()

    if isinstance(values, (str, bytes)):
        raise TypeError("activation values must be numeric, not text")

    flattened: list[float] = []
    try:
        iterator = iter(values)
    except TypeError as exc:
        raise TypeError(f"unsupported activation type: {type(values)!r}") from exc

    for item in iterator:
        if isinstance(item, Real):
            flattened.append(float(item))
        else:
            flattened.extend(_flatten(item))
    return flattened


def l1_relative_importance(module_activation: Any, matrix_activation: Any, eps: float = 1e-8) -> float:
    """Compute TaskIT's LoRA-aware relative output contribution.

    This is Eq. 3 in the paper:

    ``||x(w_i^k; d)||_1 / (||x(W_k; d)||_1 + eps)``.
    """

    module_norm = sum(abs(value) for value in _flatten(module_activation))
    matrix_norm = sum(abs(value) for value in _flatten(matrix_activation))
    return module_norm / (matrix_norm + eps)


def cosine_similarity(left: Any, right: Any, eps: float = 1e-12) -> float:
    """Compute cosine similarity between two activation vectors."""

    left_values = _flatten(left)
    right_values = _flatten(right)
    if len(left_values) != len(right_values):
        raise ValueError("cosine inputs must have the same number of elements")

    dot = sum(a * b for a, b in zip(left_values, right_values))
    left_norm = math.sqrt(sum(a * a for a in left_values))
    right_norm = math.sqrt(sum(b * b for b in right_values))
    return dot / max(left_norm * right_norm, eps)


def transfer_importance(
    learned_importance: Mapping[str, Mapping[str, float]],
    similarities: Mapping[str, float],
    *,
    threshold: float = 0.35,
    normalize: bool = True,
) -> dict[str, float]:
    """Transfer module importance from learned tasks to a new task.

    Args:
        learned_importance: ``task_id -> location_id -> importance``.
        similarities: ``task_id -> phi(new_task, task_id)``.
        threshold: only tasks with similarity strictly above this value
            contribute, matching the positive-transfer rule used in the
            paper.
        normalize: when true, similarity weights are normalized to sum to
            one. The paper writes a weighted sum; normalization is useful
            when similarities are raw cosine values from multiple batches.

    Returns:
        A ``location_id -> predicted importance`` dictionary. Missing
        learned-task modules contribute zero, consistent with Appendix B.2.
    """

    locations = sorted({loc for task_scores in learned_importance.values() for loc in task_scores})
    selected = {
        task_id: score
        for task_id, score in similarities.items()
        if score > threshold and task_id in learned_importance
    }
    if not selected:
        return {loc: 0.0 for loc in locations}

    weight_sum = sum(selected.values())
    if normalize and abs(weight_sum) > 1e-12:
        weights = {task_id: score / weight_sum for task_id, score in selected.items()}
    else:
        weights = selected

    transferred: dict[str, float] = {}
    for loc in locations:
        transferred[loc] = sum(
            weight * float(learned_importance[task_id].get(loc, 0.0))
            for task_id, weight in weights.items()
        )
    return transferred


def rank_scale(rank: int, *, max_rank: int = 64) -> float:
    """Concave rank utility used by the TaskIT scheduler."""

    if rank <= 0:
        return 0.0
    if max_rank <= 0:
        raise ValueError("max_rank must be positive")
    return math.sqrt(math.log(rank) + 1.0) / math.sqrt(math.log(max_rank) + 1.0)
