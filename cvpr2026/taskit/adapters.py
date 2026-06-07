"""Optional PyTorch helpers for applying a TaskIT strategy to linear layers."""

from __future__ import annotations

from typing import Mapping


def _require_torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise ImportError("PyTorch is required for taskit.adapters") from exc
    return torch, nn


def _split_module_name(name: str) -> tuple[str, str]:
    if "." not in name:
        return "", name
    parent, child = name.rsplit(".", 1)
    return parent, child


def _get_module(root, name: str):
    if not name:
        return root
    module = root
    for part in name.split("."):
        module = getattr(module, part)
    return module


def make_lora_linear(base_linear, rank: int, *, alpha: float | None = None, dropout: float = 0.0):
    """Wrap a frozen ``torch.nn.Linear`` with a trainable LoRA branch."""

    torch, nn = _require_torch()
    if rank <= 0:
        return base_linear
    if not isinstance(base_linear, nn.Linear):
        raise TypeError("make_lora_linear expects torch.nn.Linear")

    class LoRALinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = base_linear
            for param in self.base.parameters():
                param.requires_grad = False
            self.lora_a = nn.Linear(base_linear.in_features, rank, bias=False)
            self.lora_b = nn.Linear(rank, base_linear.out_features, bias=False)
            self.dropout = nn.Dropout(dropout)
            self.scale = float(alpha if alpha is not None else rank) / float(rank)
            nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
            nn.init.zeros_(self.lora_b.weight)

        def forward(self, inputs):
            return self.base(inputs) + self.lora_b(self.lora_a(self.dropout(inputs))) * self.scale

    return LoRALinear()


def apply_lora_strategy(model, strategy: Mapping[str, int], *, alpha: float | None = None, dropout: float = 0.0):
    """Replace selected ``nn.Linear`` modules according to a TaskIT strategy.

    ``strategy`` keys are dotted module names from ``model.named_modules()``.
    Values are LoRA ranks; zero ranks are ignored.
    """

    _torch, _nn = _require_torch()
    for module_name, rank in strategy.items():
        if rank <= 0:
            continue
        parent_name, child_name = _split_module_name(module_name)
        parent = _get_module(model, parent_name)
        base = getattr(parent, child_name)
        setattr(parent, child_name, make_lora_linear(base, rank, alpha=alpha, dropout=dropout))
    return model
