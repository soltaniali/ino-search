"""Run every ranker on the same frozen requests, without silent degradation."""

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Literal, get_args

from pydantic import TypeAdapter

from search.catalog import Catalog, Request
from search.engine import Engine
from search.ranking import Mode, eligible_items

from .metrics import ndcg, recall

HERE = Path(__file__).parent
METRICS = ("recall@5", "ndcg@10")


class Case(Request):
    id: str
    style: Literal["exact", "attribute", "need", "content"]
    grades: dict[str, Literal[1, 2]]
    why: str = ""

    def request(self) -> Request:
        return Request(query=self.query, filters=self.filters, limit=10)


def cases(catalog: Catalog, split: str = "queries") -> list[Case]:
    path = HERE / f"{split}.json"
    rows = TypeAdapter(list[Case]).validate_json(path.read_bytes())
    if not rows or len({r.id for r in rows}) != len(rows):
        raise ValueError("Check missing or duplicate queries")
    for row in rows:
        eligible, _ = eligible_items(catalog, row.filters)
        if not row.grades or not row.grades.keys() <= eligible:
            raise ValueError(f"{row.id} has missing, unknown or filtered labels")
    return rows


def evaluate(engine: Engine, rows: list[Case]) -> dict:
    if engine.dense is None:
        raise RuntimeError("Evaluation requires MiniLM. Run python -m search.model")
    report = {}
    for mode in get_args(Mode):
        results = {}
        for case in rows:
            response, _ = engine.search(case.request(), mode)
            ids = [hit.id for hit in response.results]
            if response.mode != mode or len(ids) != len(set(ids)):
                raise ValueError("Unexpected fallback or duplicate result IDs")
            results[case.id] = {
                "recall@5": recall(ids, case.grades),
                "ndcg@10": ndcg(ids, case.grades),
                "top10": ids,
            }
        summary = {}
        for style in ["all", *sorted({c.style for c in rows})]:
            group = [results[c.id] for c in rows if style == "all" or c.style == style]
            summary[style] = {m: mean(r[m] for r in group) for m in METRICS}
        report[mode] = {"summary": summary, "queries": results}
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split", choices=["queries", "dev", "check"], default="queries"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    catalog = Catalog.load()
    report = evaluate(Engine(catalog), cases(catalog, args.split))
    print("mode         group       Recall@5  nDCG@10")
    for mode, res in report.items():
        for label, scores in res["summary"].items():
            print(
                f"{mode:12} {label:10}  {scores['recall@5']:.4f}    {scores['ndcg@10']:.4f}"
            )
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
