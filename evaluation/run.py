"""Run every ranker on the same frozen requests, without silent degradation."""

import argparse
import json
import random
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
    language: str | None = None

    def request(self) -> Request:
        return Request(query=self.query, filters=self.filters, limit=10)


def cases(catalog: Catalog, split: str = "queries") -> list[Case]:
    path = HERE / ("queries.json" if split == "spellings" else f"{split}.json")
    rows = TypeAdapter(list[Case]).validate_json(path.read_bytes())
    if not rows or len({r.id for r in rows}) != len(rows):
        raise ValueError("Check missing or duplicate queries")
    for row in rows:
        eligible, _ = eligible_items(catalog, row.filters)
        if not row.grades or not row.grades.keys() <= eligible:
            raise ValueError(f"{row.id} has missing, unknown or filtered labels")
    if split == "spellings":
        spellings = json.loads((HERE / "spellings.json").read_text(encoding="utf-8"))
        if set(spellings) != {row.id for row in rows}:
            raise ValueError("Check spelling query IDs")
        return [
            Case(**{**row.model_dump(), "query": spellings[row.id]}) for row in rows
        ]
    if split != "queries":
        return rows
    variants = json.loads((HERE / "languages.json").read_text(encoding="utf-8"))
    if set(variants) != {row.id for row in rows}:
        raise ValueError("Check parallel query IDs")
    expanded = []
    for row in rows:
        for language, query in zip(
            ("fa", "finglish", "mixed"), variants[row.id], strict=True
        ):
            expanded.append(
                Case(
                    **{
                        **row.model_dump(),
                        "id": f"{language}-{row.id}",
                        "query": query,
                        "language": language,
                    }
                )
            )
        expanded.append(row.model_copy(update={"language": "en"}))
    return expanded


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
            if mode in ("lexical", "hybrid"):
                results[case.id]["lexical_first"] = response.lexical_first
        summary = {}
        groups = ["all", *sorted({c.style for c in rows})]
        if any(c.language for c in rows):
            groups.extend(["fa", "finglish", "mixed", "en"])
        for style in groups:
            group = [
                results[c.id] for c in rows if style in ("all", c.style, c.language)
            ]
            summary[style] = {m: mean(r[m] for r in group) for m in METRICS}
            summary[style]["answered"] = sum(bool(r["top10"]) for r in group)
            if mode in ("lexical", "hybrid"):
                summary[style]["lexical_first"] = sum(r["lexical_first"] for r in group)
        report[mode] = {"summary": summary, "queries": results}
    return report


def paired_interval(report, rows, metric):
    """Resample source intents together with all of their translations."""
    clusters = {}
    for row in rows:
        key = row.id.split("-", 1)[-1] if row.language else row.id
        delta = (
            report["hybrid"]["queries"][row.id][metric]
            - report["lexical"]["queries"][row.id][metric]
        )
        clusters.setdefault(key, []).append(delta)
    values = [mean(group) for group in clusters.values()]
    rng = random.Random(42)
    draws = sorted(
        sum(rng.choices(values, k=len(values))) / len(values) for _ in range(5000)
    )
    return draws[125], draws[4874]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["queries", "dev", "check", "filtered", "spellings", "fresh"],
        default="queries",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    catalog = Catalog.load()
    rows = cases(catalog, args.split)
    report = evaluate(Engine(catalog), rows)
    print("mode         group       Recall@5  nDCG@10   answered")
    for mode, res in report.items():
        for label, scores in res["summary"].items():
            print(
                f"{mode:12} {label:10}  {scores['recall@5']:.1%}    {scores['ndcg@10']:.1%}    {scores['answered']}"
            )
    for metric in METRICS:
        lo, hi = paired_interval(report, rows, metric)
        print(
            f"Hybrid minus lexical {metric} paired 95% interval: {lo:+.1%} to {hi:+.1%}"
        )
    if args.output:
        # Wrap between records to keep arrays of ranked IDs together.
        output = json.dumps(report, ensure_ascii=False).replace('}, "', '},\n"')
        args.output.write_text(output + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
