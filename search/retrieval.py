"""Exact lexical and vector scans. No label or interaction data."""

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from .catalog import normalize
from .config import K1, B
from .model import WEIGHTS

STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "by",
        "for",
        "from",
        "i",
        "in",
        "is",
        "it",
        "my",
        "of",
        "on",
        "or",
        "s",
        "that",
        "the",
        "this",
        "to",
        "with",
    ]
)


def tokens(text: str) -> tuple[str, ...]:
    return tuple(t for t in re.findall(r"[^\W_]+", normalize(text)) if t not in STOP)


class BM25:
    def __init__(self, texts: dict[str, str]):
        docs = {key: Counter(tokens(text)) for key, text in texts.items()}
        n = len(docs)
        mean_length = sum(c.total() for c in docs.values()) / n or 1
        df = Counter(term for c in docs.values() for term in c)
        self.idf = {
            term: math.log1p((n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        self.postings = defaultdict(list)
        for key, counts in docs.items():
            prior = K1 * (1 - B + B * counts.total() / mean_length)
            for term, freq in counts.items():
                self.postings[term].append(
                    (key, self.idf[term] * freq * (K1 + 1) / (freq + prior))
                )

    def search(self, query: str, eligible: set[str]) -> dict[str, float]:
        terms = sorted(set(tokens(query)))
        scores = defaultdict(float)
        for term in terms:
            for key, score in self.postings.get(term, ()):
                if key in eligible:
                    scores[key] += score
        # Theoretical per-query upper bound. Independent of eligibility and outliers.
        bound = (K1 + 1) * sum(self.idf.get(t, 0) for t in terms)
        return {key: score / bound for key, score in scores.items()}


class Dense:
    """MiniLM, CPU, one sequence per call to avoid batch padding."""

    def __init__(self, texts: dict[str, str], folder: Path):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(folder / WEIGHTS), options, providers=["CPUExecutionProvider"]
        )
        self.ids = list(texts)
        self.matrix = np.stack([self.encode(text) for text in texts.values()])

    def encode(self, text: str):
        import numpy as np

        enc = self.tokenizer.encode(text)
        inputs = {
            name: np.asarray([row], dtype=np.int64)
            for name, row in [
                ("input_ids", enc.ids),
                ("attention_mask", enc.attention_mask),
                ("token_type_ids", enc.type_ids),
            ]
        }
        hidden = self.session.run(None, inputs)[0][0]
        vector = hidden.mean(axis=0)
        return vector / max(np.linalg.norm(vector), 1e-12)

    def search(self, query: str, eligible: set[str]) -> dict[str, float]:
        scores = self.matrix @ self.encode(query)
        return {
            key: float(score) for key, score in zip(self.ids, scores) if key in eligible
        }
