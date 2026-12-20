import json
from itertools import product

import pytest
from pydantic import ValidationError

from evaluation.run import cases, evaluate
from search.catalog import Catalog, Filters, Product, Request
from search.config import MODEL
from search.engine import Engine
from search.model import ready
from search.ranking import eligible_items, matches
from search.retrieval import BM25


@pytest.fixture(scope="module")
def engine():
    if not ready(MODEL):
        pytest.skip("Run python -m search.model for the real model tests")
    return Engine(Catalog.load())


def test_lexical_term_frequency_normalization_and_missing_words():
    index = BM25({"a": "Sock sock", "b": "sock belt", "c": "belt hat"})
    assert index.search("neverindexed", {"a", "b"}) == {}
    scores = index.search("SOCK!", {"a", "b", "c"})
    assert scores["a"] > scores["b"] > 0
    assert index.search("sock", {"b"}) == {"b": scores["b"]}


def test_semantic_recovers_paraphrase_without_word_overlap(engine):
    request = Request(query="mute surrounding voices on public transport")
    assert not engine.search(request, "lexical")[0].results
    hit = engine.search(request, "semantic")[0].results[0]
    assert hit.id == "p23" and hit.matched_signals == ["semantic"]


def test_hybrid_recovers_product_from_post_and_is_repeatable(engine):
    req = Request(query="Mai's tropical makeup tutorial")
    result = engine.search(req)[0]
    assert result.results == engine.search(req)[0].results
    assert [r.id for r in result.results[:2]] == ["s20", "p31"]
    assert result.results[1].via_post == "s20"


@pytest.mark.parametrize("mode", ["lexical", "semantic", "hybrid"])
def test_filtered_results_and_exposed_links_obey_all_constraints(engine, mode):
    for category, price, stock in product(
        [None, "shoes", "jackets"], [None, 1500000], [None, True, False]
    ):
        filters = Filters(category=category, max_price=price, available=stock)
        req = Request(
            query="waterproof walking shoes and jacket", filters=filters, limit=50
        )
        response, _ = engine.search(req, mode)
        for hit in response.results:
            ids = [hit.id] if hit.type == "product" else hit.product_ids
            if filters.active:
                assert ids
            for key in ids:
                p = engine.catalog.products[key]
                assert category is None or p.category == category
                assert price is None or (p.price is not None and p.price <= price)
                assert stock is None or p.available is stock


def test_bad_unknown_and_absent_links():
    c = Catalog.load()
    unlinked = {"s22", "s23", "s24"}
    assert unlinked <= eligible_items(c, Filters())[0]
    assert not (unlinked & eligible_items(c, Filters(available=True))[0])
    assert not any(c.links[key] for key in unlinked)


def test_missing_fields_and_zero_boundary():
    p = Product(id="p", title="Cold start")
    assert matches(p, Filters())
    assert not matches(p, Filters(available=False))
    assert not matches(p, Filters(category="shoes"))
    assert not matches(p, Filters(max_price=0))
    assert matches(Product(id="b", title="Gift", price=0), Filters(max_price=0))


def test_ingestion_rejects_malformed_rows_and_cross_type_id_collision(tmp_path):
    (tmp_path / "posts.json").write_text('[{"id":"s","caption":"Caption"}]')
    for record in [
        {"id": "p", "title": " "},
        {"id": "p", "title": "Book", "price": -1},
        {"id": "p", "title": "Book", "available": "no"},
    ]:
        (tmp_path / "products.json").write_text(json.dumps([record]))
        with pytest.raises(ValidationError):
            Catalog.load(tmp_path)
    (tmp_path / "products.json").write_text('[{"id":"s","title":"Book"}]')
    with pytest.raises(ValueError, match="unique"):
        Catalog.load(tmp_path)


def test_corrupt_model_fallback_never_reported_as_semantic(tmp_path):
    (tmp_path / "tokenizer.json").write_text("bad")
    c = Catalog.load()
    engine = Engine(c, tmp_path)
    response, _ = engine.search(Request(query="Granite"))
    assert response.mode == "lexical" and response.results[0].id == "p07"
    with pytest.raises(RuntimeError):
        evaluate(engine, cases(c))
    with pytest.raises(RuntimeError):
        engine.search(Request(query="Granite"), "semantic")


def test_splits_have_distinct_queries_and_eligible_labels():
    c = Catalog.load()
    rows = [r for split in ("queries", "check", "dev") for r in cases(c, split)]
    assert len({r.query for r in rows}) == len(rows)
