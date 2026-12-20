"""One read-only search snapshot per process."""

import logging
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from . import model
from .catalog import Catalog, Hit, Record, Request
from .config import MODEL
from .ranking import Mode, eligible_items, rank
from .retrieval import BM25, Dense, tokens

log = logging.getLogger(__name__)


class Response(Record):
    query: str
    results: list[Hit]
    latency_ms: float
    mode: Mode


@dataclass
class Timings:
    filter_ms: float
    retrieval_ms: float
    ranking_ms: float


class Engine:
    def __init__(
        self, catalog: Catalog, folder: Path = MODEL, *, lexical_only: bool = False
    ):
        self.catalog = catalog
        records = catalog.products | catalog.posts
        texts = {key: doc.text for key, doc in records.items()}
        localized = {
            key: doc.localized for key, doc in records.items() if doc.localized
        }
        self.bm25 = BM25(
            {key: f"{text} {localized.get(key, '')}" for key, text in texts.items()}
        )
        self.dense = None
        if not lexical_only:
            if model.ready(folder):
                self.dense = Dense(texts, folder, localized)
            else:
                log.warning(
                    "Missing or invalid MiniLM files. Serving lexical search only."
                )

    def search(
        self, request: Request, mode: Mode = "hybrid"
    ) -> tuple[Response, Timings]:
        start = perf_counter()
        if self.dense is None:
            if mode != "lexical" and mode != "hybrid":
                raise RuntimeError("Run python -m search.model before dense evaluation")
            mode = "lexical"
        eligible, links = eligible_items(self.catalog, request.filters)
        filtered = perf_counter()
        lexical, dense = {}, {}
        if eligible and tokens(request.query):
            if mode != "semantic":
                lexical = self.bm25.search(request.query, eligible)
            if mode != "lexical":
                dense = self.dense.search(request.query, eligible)
        retrieved = perf_counter()
        hits = rank(self.catalog, request, mode, links, lexical, dense)
        end = perf_counter()
        response = Response(
            query=request.query,
            results=hits,
            latency_ms=round(1000 * (end - start), 4),
            mode=mode,
        )
        return response, Timings(
            1000 * (filtered - start),
            1000 * (retrieved - filtered),
            1000 * (end - retrieved),
        )
