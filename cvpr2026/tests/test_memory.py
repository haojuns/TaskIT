import unittest

from taskit.memory import LocationSpec, MemoryPredictor


class MemoryTest(unittest.TestCase):
    def test_memory_predictor_uses_activation_union(self):
        predictor = MemoryPredictor(
            {"a": 10, "b": 20, "c": 30},
            [
                LocationSpec("l1", 4, 4, ("a", "b")),
                LocationSpec("l2", 4, 4, ("b", "c")),
            ],
            constant_bytes=100,
            dtype_bytes=2,
            optimizer_state_multiplier=4,
        )

        result = predictor.predict({"l1": 2, "l2": 1})
        self.assertEqual(result.activation_bytes, 60)
        self.assertEqual(result.parameter_bytes, 48)
        self.assertEqual(result.module_bytes, 192)
        self.assertEqual(result.total_bytes, 352)

    def test_incremental_cost_uses_predecessor_dependencies(self):
        predictor = MemoryPredictor(
            {"a": 10, "b": 20},
            [
                LocationSpec("l1", 4, 4, ("a",)),
                LocationSpec("l2", 4, 4, ("a", "b")),
            ],
            dtype_bytes=2,
        )

        self.assertEqual(predictor.incremental_cost("l1", "l2", 1), 20 + 64)


if __name__ == "__main__":
    unittest.main()
