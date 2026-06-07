import unittest

from taskit.memory import LocationSpec, MemoryPredictor
from taskit.scheduler import schedule_modules


class SchedulerTest(unittest.TestCase):
    def test_scheduler_selects_high_value_under_budget(self):
        predictor = MemoryPredictor(
            {"a": 20, "b": 20},
            [
                LocationSpec("early", 4, 4, ("a", "b")),
                LocationSpec("late", 4, 4, ("b",)),
            ],
            dtype_bytes=1,
            optimizer_state_multiplier=1,
        )

        result = schedule_modules(
            {"early": 0.1, "late": 10.0},
            predictor,
            budget_bytes=40,
            ranks=(1,),
            bins=40,
        )

        self.assertEqual(result.strategy["early"], 0)
        self.assertEqual(result.strategy["late"], 1)
        self.assertEqual([item.location for item in result.items], ["late"])

    def test_scheduler_returns_empty_when_constant_exceeds_budget(self):
        predictor = MemoryPredictor(
            {"a": 20},
            [LocationSpec("late", 4, 4, ("a",))],
            constant_bytes=100,
            dtype_bytes=1,
        )

        result = schedule_modules({"late": 10.0}, predictor, budget_bytes=90, ranks=(1,))
        self.assertEqual(result.items, ())
        self.assertEqual(result.strategy["late"], 0)


if __name__ == "__main__":
    unittest.main()
