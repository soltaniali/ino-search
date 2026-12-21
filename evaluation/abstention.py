"""Report false answers separately from judged ranking quality."""

import json
from pathlib import Path

from pydantic import TypeAdapter

from search.catalog import Catalog, Request
from search.engine import Engine

from .run import cases

HERE = Path(__file__).parent


def main():
    catalog = Catalog.load()
    engine = Engine(catalog)
    if engine.dense is None:
        raise RuntimeError("Run python -m search.model first")
    probes = TypeAdapter(list[Request]).validate_json(
        (HERE / "negatives.json").read_bytes()
    )
    positive = [row.request() for row in cases(catalog)]
    for mode in ("lexical", "semantic", "ungated", "strict", "previous", "hybrid"):
        accepted = sum(bool(engine.search(req, mode)[0].results) for req in positive)
        print(f"{mode}: answered {accepted}/{len(positive)} answerable queries")
        for filtered in (False, True):
            subset = [req for req in probes if req.filters.active == filtered]
            errors = []
            for req in subset:
                hits = engine.search(req, mode)[0].results
                if hits:
                    errors.append((req.query, hits[0].id))
            print(
                f"  filtered={filtered}: false answers {len(errors)}/{len(subset)}",
                json.dumps(errors, ensure_ascii=False),
            )


if __name__ == "__main__":
    main()
