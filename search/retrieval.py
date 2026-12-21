"""Exact lexical and vector scans. No label or interaction data."""

import math
from collections import Counter, defaultdict
from pathlib import Path

from .config import K1, MIN_LEXICAL, B
from .model import WEIGHTS
from .text import rewrite, tokens


class BM25:
    def __init__(self, texts: dict[str, str], localized: dict[str, str] | None = None):
        # Union by maximum term count. A translation cannot repeat a vote.
        translations = localized or {}
        docs = {
            key: Counter(tokens(text)) | Counter(tokens(translations.get(key, "")))
            for key, text in texts.items()
        }
        n = len(docs)
        self.unseen_idf = math.log1p((n + 0.5) / 0.5)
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

    def search(
        self, query: str, eligible: set[str], *, require_evidence: bool = False
    ) -> dict[str, float]:
        terms = sorted(set(tokens(query)))
        scores = defaultdict(float)
        shared = False
        for term in terms:
            for key, score in self.postings.get(term, ()):
                if key in eligible:
                    shared |= key in scores
                    scores[key] += score
        # Theoretical per-query upper bound. Independent of eligibility and outliers.
        bound = (K1 + 1) * sum(self.idf.get(t, self.unseen_idf) for t in terms)
        normalized = {key: score / bound for key, score in scores.items()}
        # With many unknown words a single weak overlap is unreliable.
        if (
            require_evidence
            and not shared
            and max(normalized.values(), default=0) < MIN_LEXICAL
        ):
            return {}
        return normalized


class Dense:
    """MiniLM, CPU, one sequence per call to avoid batch padding."""

    def __init__(self, texts: dict[str, str], folder: Path, localized: dict[str, str]):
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
        # One unit vector per item, independent of how many views exist.
        self.ids = list(texts)
        vectors = []
        for key, text in texts.items():
            vector = self.encode(text)
            if key in localized:
                vector = vector + self.encode(localized[key])
                vector /= max(np.linalg.norm(vector), 1e-12)
            vectors.append(vector)
        self.matrix = np.stack(vectors)

    def encode(self, text: str):
        import numpy as np

        enc = self.tokenizer.encode(rewrite(text))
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
            key: float(score)
            for key, score in zip(self.ids, scores, strict=True)
            if key in eligible
        }
