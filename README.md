# TaskIT: Memory-Efficient Fine-Tuning of Multi-LoRA LLMs

<p align="center">
  <a href="cvpr2026/assets/taskit_cvpr2026.pdf"><img alt="Paper" src="https://img.shields.io/badge/Paper-CVPR%202026-b31b1b"></a>
  <a href="https://github.com/haojuns/TaskIT"><img alt="GitHub" src="https://img.shields.io/badge/GitHub-Code-black"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.9%2B-blue">
</p>

TaskIT is a framework for adapting a frozen foundation model with task-specific LoRA modules under a memory budget. For a new task, it predicts where LoRA modules should be inserted before full fine-tuning, estimates the training memory of each sparse strategy, and uses dynamic programming to select module locations and ranks.

This repository contains the CVPR 2026 code skeleton for the paper:

> TaskIT: Memory-Efficient Fine-Tuning of Multi-LoRA LLMs via Cross-Task Importance Transfer
>
> Cheng Fang, Zimu Zhou, Ke Ma, Bin Guo

## What Is Included

- Cross-task importance transfer from learned tasks to a new task.
- A block-aware Transformer memory predictor for sparse LoRA insertion.
- A DP scheduler that chooses LoRA locations and ranks under a memory budget.
- Optional PyTorch helpers to apply a generated strategy to `nn.Linear` modules.
- Small JSON examples and tests for the planner path.

This release is model-agnostic: it exposes the planning logic and profile format used by TaskIT. Full task training scripts and benchmark-specific data loaders can be connected through the same profile and strategy interfaces.

## Quick Start

Install the package in editable mode:

```bash
cd cvpr2026
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Run the demo planner:

```bash
taskit-plan plan \
  --profile configs/example_profile.json \
  --importance configs/example_importance.json \
  --budget-mb 518 \
  --bins 200
```

Or run the Python example directly:

```bash
python examples/plan_from_json.py
```

The output is a sparse strategy. Abbreviated example:

```json
{
  "selected": [
    {"location": "block0.o", "rank": 8},
    {"location": "block0.ffn2", "rank": 8},
    {"location": "block1.o", "rank": 8},
    {"location": "block1.ffn2", "rank": 4}
  ],
  "strategy": {
    "block0.o": 8,
    "block0.ffn2": 8,
    "block1.o": 8,
    "block1.ffn2": 4
  }
}
```

## Core API

### Importance Transfer

```python
from taskit.importance import transfer_importance

predicted = transfer_importance(
    learned_importance={
        "vqa": {"block0.o": 0.58, "block1.ffn2": 0.74},
        "summary": {"block0.o": 0.30, "block1.ffn2": 0.42},
    },
    similarities={"vqa": 0.71, "summary": 0.18},
)
```

### Memory Prediction and Scheduling

```python
from taskit.io import load_importances, load_memory_profile
from taskit.scheduler import schedule_modules

predictor = load_memory_profile("configs/example_profile.json")
importance = load_importances("configs/example_importance.json")

result = schedule_modules(
    importance,
    predictor,
    budget_bytes=518 * 1024**2,
    ranks=(1, 2, 4, 8, 16, 32, 64),
    bins=200,
)
print(result.strategy)
```

### Applying a Strategy in PyTorch

Install the optional PyTorch dependency:

```bash
python -m pip install -e ".[torch]"
```

Then replace selected linear layers:

```python
from taskit.adapters import apply_lora_strategy

strategy = {
    "backbone.blocks.0.attn.q_proj": 8,
    "backbone.blocks.3.mlp.fc2": 16,
}
model = apply_lora_strategy(model, strategy, alpha=16, dropout=0.05)
```

## Profile Format

`cvpr2026/configs/example_profile.json` describes candidate insertion locations and activation dependencies:

- `activation_bytes`: memory footprint of candidate cached activations.
- `locations`: one entry per insertable matrix, with `in_features`, `out_features`, and `activation_dependencies`.
- `constant_bytes`: frozen model and runtime memory independent of the strategy.
- `optimizer_state_multiplier`: `4` for AdamW, covering parameters, gradients, and two moment buffers.

For a real backbone, collect activation sizes with your profiler, map each LoRA candidate to the activations required by its backward path, and write the same JSON schema.

## Code Map

| Path | Role |
|------|------|
| `cvpr2026/taskit/importance.py` | LoRA relative importance, cosine similarity, cross-task transfer. |
| `cvpr2026/taskit/memory.py` | TaskIT memory decomposition and Transformer block profile helpers. |
| `cvpr2026/taskit/scheduler.py` | DP scheduler for sparse LoRA location and rank selection. |
| `cvpr2026/taskit/adapters.py` | Optional PyTorch LoRA wrappers for selected linear layers. |
| `cvpr2026/configs/` | Example memory and importance inputs. |
| `cvpr2026/examples/` | Minimal scripts for planning and importance transfer. |
| `cvpr2026/tests/` | Unit tests for the core planner path. |

## Tests

```bash
cd cvpr2026
python -m unittest discover -s tests
```

## Citation

```bibtex
@inproceedings{fang2026taskit,
  title={TaskIT: Memory-Efficient Fine-Tuning of Multi-LoRA LLMs via Cross-Task Importance Transfer},
  author={Fang, Cheng and Zhou, Zimu and Ma, Ke and Guo, Bin},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2026}
}
```
