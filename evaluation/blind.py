"""Make an unranked assessor packet or score returned, independently labeled rows."""

import argparse
import json
import random
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from pydantic import TypeAdapter

from search.catalog import Catalog
from search.engine import Engine
from search.ranking import eligible_items
from search.text import normalize

from .metrics import ndcg, recall
from .run import HERE, Case, cases

INSTRUCTIONS = """Independent search review

Write natural shopping and post searches before reading the catalog. Include Persian,
Finglish, mixed and English requests and some plausible missing products. Avoid
personal information. Use the same price unit as the catalog. Leave filters empty
unless the user explicitly requires a hard constraint. Use a unique id per request.
Use style exact, attribute, content or need. Use language fa, finglish, mixed or en.

Then inspect the shuffled catalog without viewing search results. Record every eligible
direct answer as 2 and useful supporting evidence as 1 in grades. Omit irrelevant IDs.
For example, the grades object might be {"item_id": 2, "another_id": 1}.
Use {} only when nothing qualifies. A filtered post requires one trusted linked
product satisfying every filter. Judge negative reviews for informational value.
Include a short reason in why. Return only judgments.json. Keep your decisions
independent from other assessors.

ابتدا بدون دیدن فهرست، جست‌وجوهای واقعی و بدون اطلاعات شخصی بنویسید.
سپس همهٔ کالاها و پست‌ها را بررسی کنید. به پاسخ مستقیم ۲ و به نتیجهٔ مفید
ولی ناقص ۱ بدهید. اگر پاسخی نیست، بخش grades را خالی بگذارید.
"""


def export(catalog, path):
    items = []
    for record in [*catalog.products.values(), *catalog.posts.values()]:
        item = record.model_dump(exclude_none=True)
        if record.id in catalog.posts:
            item["product_ids"] = list(catalog.links[record.id])
        items.append(item)
    random.SystemRandom().shuffle(items)
    template = [
        {
            "id": "R1",
            "query": "",
            "language": "",
            "style": "",
            "filters": {},
            "grades": {},
            "why": "",
        }
    ]
    with ZipFile(path, "x", ZIP_DEFLATED) as packet:
        packet.writestr("instructions.txt", INSTRUCTIONS)
        packet.writestr("catalog.json", json.dumps(items, ensure_ascii=False, indent=2))
        packet.writestr("judgments.json", json.dumps(template, indent=2))


def validate(catalog, path):
    rows = TypeAdapter(list[Case]).validate_json(path.read_bytes())
    seen = {
        normalize(row.query)
        for split in ("queries", "spellings", "check", "filtered", "fresh", "dev")
        for row in cases(catalog, split)
    }
    probes = json.loads((HERE / "calibration.json").read_bytes())
    seen.update(normalize(q) for group in probes.values() for q in group)
    seen.update(
        normalize(r["query"])
        for r in json.loads((HERE / "negatives.json").read_bytes())
    )
    if not rows or len({r.id for r in rows}) != len(rows):
        raise ValueError("Expected unique IDs and at least one request")
    for row in rows:
        eligible, _ = eligible_items(catalog, row.filters)
        if normalize(row.query) in seen or not row.grades.keys() <= eligible:
            raise ValueError(f"Repeated query or invalid grades for {row.id}")
        if row.language not in ("fa", "finglish", "mixed", "en") or not row.why.strip():
            raise ValueError(f"Missing language or justification for {row.id}")
        seen.add(normalize(row.query))
    return rows


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--export", type=Path)
    group.add_argument("--score", type=Path)
    parser.add_argument("--challengers", action="store_true")
    args = parser.parse_args()
    catalog = Catalog.load()
    if args.export:
        export(catalog, args.export)
        return
    rows = validate(catalog, args.score)
    if args.challengers:
        from .challenge import Trial

        trial = Trial()
        threshold = trial.calibrate()["threshold"]
        runs = [trial.run(row.request(), threshold) for row in rows]
    else:
        engine = Engine(catalog)
        if engine.dense is None:
            raise RuntimeError("Run python -m search.model first")
        runs = [
            {
                mode: [h.id for h in engine.search(row.request(), mode)[0].results]
                for mode in ("lexical", "previous", "hybrid")
            }
            for row in rows
        ]
    for mode in runs[0]:
        positives, negatives = [], []
        for row, run in zip(rows, runs, strict=True):
            ids = run[mode]
            if row.grades:
                positives.append((recall(ids, row.grades), ndcg(ids, row.grades)))
            else:
                negatives.append(bool(ids))
        print(
            mode,
            "answerable",
            len(positives),
            "Recall@5 and nDCG@10",
            [mean(col) for col in zip(*positives)] if positives else "n/a",
            "false answers",
            sum(negatives),
            "/",
            len(negatives),
        )


if __name__ == "__main__":
    main()
