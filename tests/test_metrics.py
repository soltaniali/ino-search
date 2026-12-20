from math import log2

import pytest

from evaluation.metrics import ndcg, recall


def test_graded_ndcg_and_recall():
    grades = {"p": 2, "s": 1}
    assert ndcg(["p", "s"], grades) == 1
    assert ndcg(["s", "p"], grades) == pytest.approx(
        (1 + 3 / log2(3)) / (3 + 1 / log2(3))
    )
    assert recall(["p", "p", "x", "y", "z", "s"], grades) == 0.5
    assert ndcg(["p", "p"], grades) == ndcg(["p"], grades)
    assert ndcg(["x"] * 10 + ["s"], grades) == 0
    assert recall([], grades) == ndcg([], grades) == 0
    assert recall(["x"], {}) == ndcg(["x"], {}) == 0
