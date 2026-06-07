"""Dynamic-programming scheduler for TaskIT."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from .importance import rank_scale
from .memory import MemoryPredictor


@dataclass(frozen=True)
class ScheduleItem:
    location: str
    rank: int
    importance: float
    incremental_bytes: int


@dataclass(frozen=True)
class ScheduleResult:
    strategy: dict[str, int]
    items: tuple[ScheduleItem, ...]
    score: float
    transition_bytes: int
    estimated_bytes: int
    budget_bytes: int

    @property
    def estimated_mb(self) -> float:
        return self.estimated_bytes / 1024**2

    @property
    def budget_mb(self) -> float:
        return self.budget_bytes / 1024**2


def schedule_modules(
    importances: Mapping[str, float],
    memory_predictor: MemoryPredictor,
    *,
    budget_bytes: int,
    ranks: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
    bins: int = 500,
) -> ScheduleResult:
    """Search for sparse LoRA locations and ranks under a memory budget.

    The state keeps the latest selected location, matching the DP recurrence
    in the TaskIT paper. Locations are visited in ``memory_predictor`` order.
    """

    if budget_bytes <= 0:
        raise ValueError("budget_bytes must be positive")
    if bins <= 0:
        raise ValueError("bins must be positive")

    locations = [loc.name for loc in memory_predictor.locations]
    positive_ranks = tuple(rank for rank in ranks if rank > 0)
    if not positive_ranks:
        raise ValueError("at least one positive rank is required")
    max_rank = max(positive_ranks)
    dynamic_budget = budget_bytes - memory_predictor.constant_bytes
    if dynamic_budget <= 0:
        strategy = {loc.name: 0 for loc in memory_predictor.locations}
        estimated = memory_predictor.predict(strategy).total_bytes
        return ScheduleResult(
            strategy=strategy,
            items=(),
            score=0.0,
            transition_bytes=0,
            estimated_bytes=estimated,
            budget_bytes=budget_bytes,
        )

    bin_width = max(1, math.ceil(dynamic_budget / bins))

    # State key: (rightmost_selected_index, used_budget_bin). Sentinel index 0
    # means no selected module; real locations are indexed from 1.
    states: dict[tuple[int, int], float] = {(0, 0): 0.0}
    parents: dict[tuple[int, int], tuple[int, int, int, int]] = {}

    for idx, location in enumerate(locations, start=1):
        next_states = dict(states)
        location_importance = float(importances.get(location, 0.0))
        if location_importance <= 0:
            states = next_states
            continue

        for (prev_idx, used_bin), score in states.items():
            if prev_idx >= idx:
                continue
            predecessor = None if prev_idx == 0 else locations[prev_idx - 1]
            for rank in positive_ranks:
                cost = memory_predictor.incremental_cost(predecessor, location, rank)
                cost_bin = math.ceil(cost / bin_width)
                new_bin = used_bin + cost_bin
                if new_bin > bins:
                    continue

                gain = rank_scale(rank, max_rank=max_rank) * location_importance
                candidate = score + gain
                key = (idx, new_bin)
                if candidate > next_states.get(key, float("-inf")):
                    next_states[key] = candidate
                    parents[key] = (prev_idx, used_bin, rank, cost)

        states = next_states

    best_key, best_score = max(states.items(), key=lambda item: item[1])
    selected: list[ScheduleItem] = []
    key = best_key
    transition_bytes = 0
    while key[0] != 0:
        prev_idx, prev_bin, rank, cost = parents[key]
        location = locations[key[0] - 1]
        selected.append(
            ScheduleItem(
                location=location,
                rank=rank,
                importance=float(importances.get(location, 0.0)),
                incremental_bytes=cost,
            )
        )
        transition_bytes += cost
        key = (prev_idx, prev_bin)

    selected.reverse()
    strategy = {location: 0 for location in locations}
    strategy.update({item.location: item.rank for item in selected})
    estimated = memory_predictor.predict(strategy).total_bytes

    return ScheduleResult(
        strategy=strategy,
        items=tuple(selected),
        score=best_score,
        transition_bytes=transition_bytes,
        estimated_bytes=estimated,
        budget_bytes=budget_bytes,
    )
