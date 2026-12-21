"""Frozen serving baseline vs. independent query and reranking experiments."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from pydantic import TypeAdapter

from search.catalog import Catalog, Request
from search.engine import Engine
from search.ranking import eligible_items
from search.text import rewrite

from .cross_encoder import CrossEncoder
from .language import CatalogLanguage
from .metrics import ndcg, recall
from .run import HERE, cases


class Trial:
    def __init__(self):
        self.catalog = Catalog.load()
        self.engine = Engine(self.catalog)
        if self.engine.dense is None:
            raise RuntimeError("Run python -m search.model first")
        self.language = CatalogLanguage(self.engine)
        self.model = CrossEncoder()
        self.records = self.catalog.products | self.catalog.posts

    def pairs(self, request, hits):
        query = self.engine.finglish.resolve(request.query) or rewrite(request.query)
        docs = {}
        for hit in hits:
            item = self.records[hit.id]
            docs[hit.id] = (item.text + " " + item.localized).strip()
        return self.model.score(query, docs)

    def calibrate(self):
        probes = json.loads((HERE / "calibration.json").read_bytes())
        scores = {}
        for group, queries in probes.items():
            scores[group] = []
            for q in queries:
                req = Request(query=q)
                hits = self.engine.search(req, "ungated")[0].results
                scores[group].append(max(self.pairs(req, hits).values(), default=-100))

        # Choose the best balanced accuracy on development probes only.
        # Ties prefer fewer false answers.
        def counts(t):
            tp = sum(s >= t for s in scores["answerable"])
            fp = sum(s >= t for s in scores["absent"])
            return tp - fp, -fp, tp

        threshold = max(range(-12, 13), key=counts)
        _, neg_fp, tp = counts(threshold)
        return {"threshold": threshold, "accepted": tp, "false_answers": -neg_fp}

    def run(self, req, threshold):
        current = self.engine.search(req)[0].results
        normalized = req.model_copy(update={"query": self.language.resolve(req.query)})
        adjusted = self.engine.search(normalized)[0].results
        adjusted = self.language.order(normalized.query, adjusted)
        candidates = current or self.engine.search(req, "ungated")[0].results
        scores = self.pairs(req, candidates)
        ordered = sorted(scores, key=lambda key: -scores[key])
        guarded = self.guarded(req, current, candidates, ordered, scores, threshold)
        return {
            "current": [hit.id for hit in current],
            "language": [hit.id for hit in adjusted],
            "cross": ordered if current else [],
            "gated_cross": ordered
            if ordered and scores[ordered[0]] >= threshold
            else [],
            "guarded": guarded,
        }

    def guarded(self, req, current, candidates, ordered, scores, threshold):
        """Exploratory policy. A post can support discovery even below the gate."""
        if not ordered:
            return []
        eligible, links = eligible_items(self.catalog, req.filters)
        if not current:
            # Require both models to independently select the same trusted
            # post. Keep its eligible products together and expose no others.
            dense = self.engine.dense.search(req.query, eligible)
            winner = min(dense, key=lambda key: (-dense[key], key))
            if (
                winner == ordered[0]
                and links.get(winner)
                and not self.catalog.posts[winner].negative_review
            ):
                return [winner, *links[winner]][: req.limit]
            return []
        if scores[ordered[0]] < threshold and not any(
            "lexical" in h.matched_signals for h in current
        ):
            return []
        # Demote conflicting categories with an attribute hit and no title hit.
        return [h.id for h in self.language.demote(req.query, candidates)]

    def evaluate(self, rows, threshold):
        results = {}
        for row in rows:
            runs = self.run(row.request(), threshold)
            results[row.id] = {
                name: {
                    "recall@5": recall(ids, row.grades),
                    "ndcg@10": ndcg(ids, row.grades),
                    "top10": ids,
                }
                for name, ids in runs.items()
            }
        summary = {
            name: {
                metric: mean(r[name][metric] for r in results.values())
                for metric in ("recall@5", "ndcg@10")
            }
            for name in next(iter(results.values()))
        }
        return {"summary": summary, "queries": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--query", help="Inspect a single unfiltered query")
    args = parser.parse_args()
    trial = Trial()
    report = {"development": trial.calibrate()}
    threshold = report["development"]["threshold"]
    print(report["development"])
    if args.query:
        for policy, ids in trial.run(Request(query=args.query), threshold).items():
            print(policy, ids)
        return
    trial.model.times.clear()
    for split in ("queries", "spellings", "filtered", "check", "fresh"):
        rows = cases(trial.catalog, split)
        report[split] = trial.evaluate(rows, threshold)
        print(split, report[split]["summary"])
    samples = sorted(trial.model.times)
    print(
        "Pair batches / median ms / p95 ms",
        len(samples),
        median(samples),
        samples[(95 * len(samples) - 1) // 100],
    )
    probes = TypeAdapter(list[Request]).validate_json(
        (HERE / "negatives.json").read_bytes()
    )
    report["negatives"] = [trial.run(req, threshold) for req in probes]
    print(
        "False answers",
        {
            m: sum(bool(r[m]) for r in report["negatives"])
            for m in report["negatives"][0]
        },
    )
    if args.output:
        out = json.dumps(report, ensure_ascii=False).replace('}, "', '},\n"')
        args.output.write_text(out + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
