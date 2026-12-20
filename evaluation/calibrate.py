"""Query acceptance grid on separate development probes. Never imports scored cases."""

import json
from pathlib import Path

from search.catalog import Catalog
from search.engine import Engine


def main():
    probes = json.loads(
        Path(__file__).with_name("calibration.json").read_text(encoding="utf-8")
    )
    catalog = Catalog.load()
    engine = Engine(catalog)
    if engine.dense is None:
        raise RuntimeError("Run python -m search.model first")
    keys = set(catalog.products) | set(catalog.posts)
    evidence = {}
    for group, queries in probes.items():
        evidence[group] = [
            (
                max(engine.bm25.search(q, keys).values(), default=0),
                max(engine.dense.search(q, keys).values()),
            )
            for q in queries
        ]
    print("min BM25  min cosine  accepted answerable  accepted absent")
    for lexical in [0.1, 0.2, 0.3]:
        for cosine in [0.4, 0.5, 0.6, 0.7]:
            counts = [
                sum(a >= lexical or b >= cosine for a, b in evidence[group])
                for group in ("answerable", "absent")
            ]
            print(f"{lexical:8.1f}  {cosine:10.1f}  {counts[0]:19d}  {counts[1]:15d}")


if __name__ == "__main__":
    main()
