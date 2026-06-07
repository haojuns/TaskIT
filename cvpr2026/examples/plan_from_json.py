from __future__ import annotations

from pathlib import Path

from taskit.io import load_importances, load_memory_profile
from taskit.scheduler import schedule_modules


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    predictor = load_memory_profile(ROOT / "configs" / "example_profile.json")
    importances = load_importances(ROOT / "configs" / "example_importance.json")
    result = schedule_modules(importances, predictor, budget_bytes=518 * 1024**2, bins=200)

    print(f"score: {result.score:.4f}")
    print(f"estimated memory: {result.estimated_mb:.2f} MiB / {result.budget_mb:.2f} MiB")
    for item in result.items:
        print(f"{item.location}: rank={item.rank}, importance={item.importance:.3f}")


if __name__ == "__main__":
    main()
