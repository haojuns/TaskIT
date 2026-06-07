import unittest

from taskit.importance import cosine_similarity, l1_relative_importance, rank_scale, transfer_importance


class ImportanceTest(unittest.TestCase):
    def test_l1_relative_importance(self):
        self.assertAlmostEqual(l1_relative_importance([1, -2], [3, 1]), 0.75)

    def test_cosine_similarity(self):
        self.assertEqual(cosine_similarity([1, 0], [1, 0]), 1.0)
        self.assertEqual(cosine_similarity([1, 0], [0, 1]), 0.0)

    def test_transfer_importance_filters_low_similarity(self):
        learned = {
            "vision": {"a": 1.0, "b": 0.5},
            "text": {"a": 0.1, "b": 2.0},
        }
        transferred = transfer_importance(learned, {"vision": 0.8, "text": 0.1})
        self.assertEqual(transferred, {"a": 1.0, "b": 0.5})

    def test_rank_scale_is_concave_and_zero_for_no_insert(self):
        self.assertEqual(rank_scale(0), 0.0)
        self.assertEqual(rank_scale(64), 1.0)
        self.assertGreater(rank_scale(4), rank_scale(1))


if __name__ == "__main__":
    unittest.main()
