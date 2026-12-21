from unittest.mock import Mock

import pytest

from evaluation.metrics import ndcg, recall
from evaluation.run import cases
from search.catalog import Catalog, Filters, Product, Request
from search.config import MODEL
from search.engine import Engine
from search.finglish import Finglish
from search.model import ready
from search.retrieval import BM25
from search.text import LATIN


@pytest.mark.parametrize(
    "spelling",
    [
        "kaafshduzak",  # variable vowels
        "kafshdoozag",  # substitution
        "kafshdooznak",  # insertion
        "kafshdozak",  # deletion
    ],
)
def test_new_product_without_an_alias(spelling):
    assert spelling not in LATIN
    product = Product(id="new", title="Ladybird", title_fa="کفشدوزک")
    engine = Engine(Catalog({"new": product}, {}, {}), lexical_only=True)
    req = Request(query=spelling)
    response, _ = engine.search(req)
    assert response.query == spelling
    assert response.lexical_first and response.mode == "lexical"
    assert response.results[0].title == product.title_fa
    assert not engine.search(req, "lexical")[0].results


def test_ambiguous_keys_and_literal_tokens_are_left_alone():
    index = Finglish(["آبشار ابشار گلستان گلستون", "Golestan S42"])
    assert index.resolve("aabshar") is None  # same key, two spellings
    assert index.resolve("golestan") is None  # literal catalog name
    assert index.resolve("golestyn") is None  # equally close to two words
    assert index.resolve("S42") is None
    assert index.resolve("kaafsh") is None  # missing from this catalog


def test_phrase_rewrites_and_exact_filter_semantics_survive():
    engine = Engine(Catalog.load(), lexical_only=True)
    req = Request(query="kaafsh piade ravi zedab", filters=Filters(category="shoes"))
    response, _ = engine.search(req)
    assert response.lexical_first and response.results[0].id == "p06"
    assert not engine.search(
        Request(query="kaafsh", filters=Filters(category="kaafsh"))
    )[0].results


def test_weak_hits_must_coincide_on_an_eligible_record():
    index = BM25({"a": "x", "b": "y", "c": "x y"})
    query = "x x y one two three four five"
    assert not index.search(query, {"a", "b"}, require_evidence=True)
    assert list(index.search(query, {"c"}, require_evidence=True)) == ["c"]


def test_confident_matches_skip_encoding_and_uncertain_ones_fall_back():
    engine = Engine(Catalog.load(), lexical_only=True)
    engine.dense = Mock()
    engine.dense.search.return_value = {}
    req = Request(query="hendzefri meshkii")
    response, _ = engine.search(req)
    assert response.lexical_first and response.results[0].id == "p25"
    engine.dense.search.assert_not_called()
    weak = Request(query="kaafsh qqqqq xxxxx fffff zzzzz")
    assert not engine.search(weak)[0].lexical_first
    assert engine.dense.search.call_args.args[0] == weak.query


def test_english_words_do_not_trigger_fuzzy_rewrites():
    engine = Engine(Catalog.load(), lexical_only=True)
    for query in (
        "night shifts",
        "minimal jacket",
        "travel mug",
        "shoe for the hospital",
    ):
        assert engine.finglish.resolve(query) is None


@pytest.mark.skipif(not ready(MODEL), reason="Requires the multilingual encoder")
def test_unchanged_persian_english_and_mixed_results():
    engine = Engine(Catalog.load())
    rows = cases(engine.catalog) + cases(engine.catalog, "check")
    # F9 and F11 are the two Finglish requests in the filtered fixture.
    rows += [r for r in cases(engine.catalog, "filtered") if r.id not in {"F9", "F11"}]
    for row in rows:
        if row.language == "finglish":
            continue
        previous, _ = engine.search(row.request(), "previous")
        current, _ = engine.search(row.request())
        assert not current.lexical_first, row.id
        assert current.results == previous.results, row.id


@pytest.mark.skipif(not ready(MODEL), reason="Requires the multilingual encoder")
def test_finglish_improves_both_metrics_on_each_suite():
    engine = Engine(Catalog.load())
    primary = [r for r in cases(engine.catalog) if r.language == "finglish"]
    for rows in (primary, cases(engine.catalog, "spellings")):
        scores = {}
        for mode in ("previous", "hybrid"):
            recalls, gains = [], []
            for row in rows:
                response, _ = engine.search(row.request(), mode)
                ids = [hit.id for hit in response.results]
                recalls.append(recall(ids, row.grades))
                gains.append(ndcg(ids, row.grades))
            scores[mode] = sum(recalls), sum(gains)
        assert scores["hybrid"][0] > scores["previous"][0]
        assert scores["hybrid"][1] > scores["previous"][1]
