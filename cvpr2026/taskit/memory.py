"""Block-aware memory prediction for sparse LoRA insertion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping


@dataclass(frozen=True)
class LocationSpec:
    """A candidate LoRA insertion location."""

    name: str
    in_features: int
    out_features: int
    activation_dependencies: tuple[str, ...]
    block: int | None = None
    kind: str | None = None


@dataclass(frozen=True)
class MemoryBreakdown:
    """Predicted memory usage for a strategy."""

    total_bytes: int
    constant_bytes: int
    activation_bytes: int
    module_bytes: int
    parameter_bytes: int

    @property
    def total_mb(self) -> float:
        return self.total_bytes / 1024**2

    @property
    def activation_mb(self) -> float:
        return self.activation_bytes / 1024**2

    @property
    def module_mb(self) -> float:
        return self.module_bytes / 1024**2


class MemoryPredictor:
    """Predict peak fine-tuning memory for a sparse LoRA strategy.

    The predictor follows the decomposition in the paper:

    ``M(s) = M_con + M_w(s) + M_x(s)``.
    """

    def __init__(
        self,
        activation_bytes: Mapping[str, int],
        locations: Iterable[LocationSpec],
        *,
        constant_bytes: int = 0,
        dtype_bytes: int = 2,
        optimizer_state_multiplier: int = 4,
    ) -> None:
        self.activation_bytes = {name: int(size) for name, size in activation_bytes.items()}
        self.locations = list(locations)
        self.location_map = {loc.name: loc for loc in self.locations}
        self.constant_bytes = int(constant_bytes)
        self.dtype_bytes = int(dtype_bytes)
        self.optimizer_state_multiplier = int(optimizer_state_multiplier)

        missing = {
            dep
            for loc in self.locations
            for dep in loc.activation_dependencies
            if dep not in self.activation_bytes
        }
        if missing:
            missing_text = ", ".join(sorted(missing))
            raise ValueError(f"locations reference unknown activations: {missing_text}")

    def lora_parameter_bytes(self, location_name: str, rank: int) -> int:
        """Return LoRA parameter memory for one location and rank."""

        if rank <= 0:
            return 0
        loc = self.location_map[location_name]
        return int(rank * (loc.in_features + loc.out_features) * self.dtype_bytes)

    def module_related_bytes(self, location_name: str, rank: int) -> int:
        """Return parameter, gradient, and optimizer memory for one module."""

        return self.optimizer_state_multiplier * self.lora_parameter_bytes(location_name, rank)

    def activation_bytes_for_locations(self, location_names: Iterable[str]) -> int:
        """Return the unioned activation memory for selected locations."""

        deps: set[str] = set()
        for name in location_names:
            deps.update(self.location_map[name].activation_dependencies)
        return sum(self.activation_bytes[name] for name in deps)

    def predict(self, strategy: Mapping[str, int]) -> MemoryBreakdown:
        """Predict peak memory for a ``location -> rank`` strategy."""

        selected = {name: rank for name, rank in strategy.items() if rank > 0}
        activation_total = self.activation_bytes_for_locations(selected)
        parameter_total = sum(self.lora_parameter_bytes(name, rank) for name, rank in selected.items())
        module_total = self.optimizer_state_multiplier * parameter_total
        total = self.constant_bytes + activation_total + module_total
        return MemoryBreakdown(
            total_bytes=total,
            constant_bytes=self.constant_bytes,
            activation_bytes=activation_total,
            module_bytes=module_total,
            parameter_bytes=parameter_total,
        )

    def incremental_cost(self, predecessor: str | None, location_name: str, rank: int) -> int:
        """Approximate DP transition cost for inserting ``location_name``.

        The paper's DP state keeps the nearest predecessor location. This
        transition mirrors that approximation: it adds LoRA module memory
        plus activations needed by the new location but not by the predecessor.
        """

        if rank <= 0:
            return 0
        previous_deps: set[str] = set()
        if predecessor is not None:
            previous_deps.update(self.location_map[predecessor].activation_dependencies)

        current_deps = set(self.location_map[location_name].activation_dependencies)
        activation_delta = sum(self.activation_bytes[name] for name in current_deps - previous_deps)
        return activation_delta + self.module_related_bytes(location_name, rank)

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "MemoryPredictor":
        """Build a predictor from a JSON-compatible profile."""

        locations = [
            LocationSpec(
                name=str(item["name"]),
                in_features=int(item["in_features"]),
                out_features=int(item["out_features"]),
                activation_dependencies=tuple(str(dep) for dep in item["activation_dependencies"]),
                block=item.get("block"),
                kind=item.get("kind"),
            )
            for item in data["locations"]
        ]
        return cls(
            data["activation_bytes"],
            locations,
            constant_bytes=int(data.get("constant_bytes", 0)),
            dtype_bytes=int(data.get("dtype_bytes", 2)),
            optimizer_state_multiplier=int(data.get("optimizer_state_multiplier", 4)),
        )


def make_transformer_block_profile(
    *,
    num_blocks: int,
    hidden_size: int,
    ffn_size: int,
    sequence_length: int,
    batch_size: int = 1,
    dtype_bytes: int = 2,
    constant_bytes: int = 0,
    optimizer_state_multiplier: int = 4,
) -> MemoryPredictor:
    """Create a schematic profile for a Transformer-like backbone.

    This helper is useful for demos and early experiments before replacing
    the activation sizes with values collected from a real profiler.
    """

    activation_bytes: dict[str, int] = {}
    locations: list[LocationSpec] = []

    hidden_activation = batch_size * sequence_length * hidden_size * dtype_bytes
    ffn_activation = batch_size * sequence_length * ffn_size * dtype_bytes
    attention_weights = batch_size * sequence_length * sequence_length * dtype_bytes

    for block in range(num_blocks):
        prefix = f"block{block}"
        activation_bytes[f"{prefix}.x_in"] = hidden_activation
        activation_bytes[f"{prefix}.q"] = hidden_activation
        activation_bytes[f"{prefix}.k"] = hidden_activation
        activation_bytes[f"{prefix}.v"] = hidden_activation
        activation_bytes[f"{prefix}.attn_weights"] = attention_weights
        activation_bytes[f"{prefix}.attn_out"] = hidden_activation
        activation_bytes[f"{prefix}.norm_attn"] = hidden_activation
        activation_bytes[f"{prefix}.ffn_hidden"] = ffn_activation

    def downstream_deps(block: int) -> list[str]:
        deps: list[str] = []
        for later in range(block + 1, num_blocks):
            prefix = f"block{later}"
            deps.extend([f"{prefix}.q", f"{prefix}.k", f"{prefix}.v", f"{prefix}.attn_weights"])
        return deps

    for block in range(num_blocks):
        prefix = f"block{block}"
        downstream = downstream_deps(block)
        specs = [
            ("q", hidden_size, hidden_size, [f"{prefix}.k", f"{prefix}.v", f"{prefix}.x_in"]),
            ("k", hidden_size, hidden_size, [f"{prefix}.q", f"{prefix}.v", f"{prefix}.x_in"]),
            ("v", hidden_size, hidden_size, [f"{prefix}.q", f"{prefix}.k", f"{prefix}.x_in"]),
            ("o", hidden_size, hidden_size, [f"{prefix}.attn_out"]),
            ("ffn1", hidden_size, ffn_size, [f"{prefix}.norm_attn"]),
            ("ffn2", ffn_size, hidden_size, [f"{prefix}.ffn_hidden"]),
        ]
        for kind, in_features, out_features, intra in specs:
            locations.append(
                LocationSpec(
                    name=f"{prefix}.{kind}",
                    in_features=in_features,
                    out_features=out_features,
                    activation_dependencies=tuple(intra + downstream),
                    block=block,
                    kind=kind,
                )
            )

    return MemoryPredictor(
        activation_bytes,
        locations,
        constant_bytes=constant_bytes,
        dtype_bytes=dtype_bytes,
        optimizer_state_multiplier=optimizer_state_multiplier,
    )
