"""Compare the deployed Finglish route with MiniLM reranking on the same pool."""

import argparse
import json
from pathlib import Path
from statistics import mean

from pydantic import TypeAdapter

from search.catalog import Catalog, Request
from search.engine import Engine
from search.ranking import eligible_items, rank

from .metrics import ndcg, recall
from .run import HERE, cases


def rerank(engine: Engine, request: Request):
    """Called only for requests accepted by the existing lexical-first route."""
    resolved = engine.finglish.resolve(request.query)
    if not resolved or engine.dense is None:
        raise ValueError("Expected a resolved Finglish query and verified MiniLM")
    eligible, links = eligible_items(engine.catalog, request.filters)
    pool = engine.bm25.search(resolved, eligible, require_evidence=True)
    if not pool:
        raise ValueError("Expected a non-empty lexical pool")
    semantic = engine.dense.search(resolved, set(pool))
    # The lexical gate already accepted this pool. Reuse the standard 50/50
    # blend, field boosts, link transfer and diversity without a second gate.
    args = (engine.catalog, request.model_copy(update={"query": resolved}))
    blended = rank(*args, "ungated", links, pool, semantic)
    # A relative lift preserves the effect of a weak lexical match. Neither
    # variant introduces semantic-only candidates or fits any parameters.
    boosted = {key: score * (1 + max(0, semantic[key])) for key, score in pool.items()}
    relative = rank(*args, "hybrid", links, boosted, {}, lexical_first=True)
    return blended, relative


def compare(engine: Engine, request: Request):
    current, _ = engine.search(request)
    if current.lexical_first:
        trial, relative = rerank(engine, request)
    else:
        trial = relative = current.results
    previous, _ = engine.search(request, "previous")
    return current.lexical_first, {
        "previous": previous.results,
        "current": current.results,
        "reranked": trial,
        "relative": relative,
    }


def evaluate(engine: Engine, rows):
    queries = {}
    for row in rows:
        routed, runs = compare(engine, row.request())
        result = {"routed": routed}
        for name, hits in runs.items():
            ids = [hit.id for hit in hits]
            result[name] = {
                "recall@5": recall(ids, row.grades),
                "ndcg@10": ndcg(ids, row.grades),
                "top10": ids,
            }
        queries[row.id] = result
    summary = {}
    for name in ("previous", "current", "reranked", "relative"):
        summary[name] = {
            metric: mean(q[name][metric] for q in queries.values())
            for metric in ("recall@5", "ndcg@10")
        }
    summary["routed"] = sum(q["routed"] for q in queries.values())
    return {"summary": summary, "queries": queries}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    catalog = Catalog.load()
    engine = Engine(catalog)
    primary = cases(catalog)
    groups = {
        "finglish": [r for r in primary if r.language == "finglish"],
        "other": [r for r in primary if r.language != "finglish"],
        "spellings": cases(catalog, "spellings"),
        "check": cases(catalog, "check"),
        "filtered": cases(catalog, "filtered"),
    }
    report = {}
    for group, rows in groups.items():
        data = evaluate(engine, rows)
        report[group] = data
        print(group, data["summary"])
        for key, q in data["queries"].items():
            old, now, new, lift = (
                q[k]["ndcg@10"] for k in ("previous", "current", "reranked", "relative")
            )
            if now < old or now != new or now != lift:
                print(key, f"{old:.4f} {now:.4f} {new:.4f} {lift:.4f}")
    probes = TypeAdapter(list[Request]).validate_json(
        (HERE / "negatives.json").read_bytes()
    )
    negatives = []
    for req in probes:
        routed, runs = compare(engine, req)
        negatives.append(
            {
                "routed": routed,
                **{name: [hit.id for hit in hits] for name, hits in runs.items()},
            }
        )
    report["negatives"] = negatives
    for name in ("reranked", "relative"):
        changed = sum(q["current"] != q[name] for q in negatives)
        print(name, "negative responses changed", changed)
    if args.output:
        output = json.dumps(report, ensure_ascii=False).replace('}, "', '},\n"')
        args.output.write_text(output + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
