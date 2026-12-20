from math import log2


def recall(ids: list[str], grades: dict[str, int], k: int = 5) -> float:
    relevant = {key for key, grade in grades.items() if grade > 0}
    return len(set(ids[:k]) & relevant) / len(relevant) if relevant else 0.0


def dcg(grades: list[int]) -> float:
    return sum((2**grade - 1) / log2(i + 2) for i, grade in enumerate(grades))


def ndcg(ids: list[str], grades: dict[str, int], k: int = 10) -> float:
    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    gains = [
        grades.get(key, 0) if key not in ids[:i] else 0 for i, key in enumerate(ids[:k])
    ]
    return dcg(gains) / ideal if ideal else 0.0
