"""Метрика считается так, как описано в задании. Запуск из корня: python -m unittest discover tests"""
import math
import unittest

import pandas as pd

from src.metric import ndcg10


def frame(rows):
    return pd.DataFrame(rows, columns=["search_id", "item_id", "target", "score"])


class Ndcg10Test(unittest.TestCase):
    def test_perfect_order(self):
        self.assertAlmostEqual(ndcg10(frame([("s", "a", 3, 0.9), ("s", "b", 1, 0.5), ("s", "c", 0, 0.1)])), 1.0)

    def test_linear_gain_and_log_discount(self):
        # Контакт на втором месте, открытие на первом.
        got = ndcg10(frame([("s", "a", 1, 0.9), ("s", "b", 3, 0.5)]))
        dcg, ideal = 1 + 3 / math.log2(3), 3 + 1 / math.log2(3)
        self.assertAlmostEqual(got, dcg / ideal)

    def test_ties_go_to_smaller_item_id(self):
        got = ndcg10(frame([("s", "b", 1, 0.5), ("s", "a", 0, 0.5)]))
        self.assertAlmostEqual(got, 1 / math.log2(3))

    def test_eleventh_place_gives_nothing(self):
        rows = [("s", f"{i:02d}", 0, 1.0 - i / 100) for i in range(10)] + [("s", "10", 1, 0.0)]
        self.assertEqual(ndcg10(frame(rows)), 0.0)

    def test_searches_without_actions_are_skipped(self):
        self.assertAlmostEqual(ndcg10(frame([("s1", "a", 1, 1.0), ("s2", "a", 0, 1.0)])), 1.0)


if __name__ == "__main__":
    unittest.main()
