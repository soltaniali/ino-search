from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from search.api import create_app
from search.catalog import Catalog, Filters, Request
from search.config import MODEL
from search.engine import Engine
from search.model import ready
from search.ranking import eligible_items
from search.retrieval import BM25
from search.text import tokens


@pytest.mark.parametrize(
    "equivalents",
    [
        ["كِفش سفيد ٤٢", "کفش سفید ۴۲", "kafsh sefid 42", "shoe white 42"],
        ["ضد آب", "ضدآب", "ضد‌آب", "zed ab", "waterproof"],
        ["500ml", "500 ml", "۵۰۰ میلی‌لیتر", "٥٠٠ml"],
        ["کوله پشتی", "کوله‌پشتی", "kole poshti", "backpack"],
        ["jacket", "jackets", "کت"],
        ["پیاده روی", "پياده‌روي", "piade ravi", "walking"],
    ],
)
def test_spelling_and_script_equivalence(equivalents):
    assert len({tokens(value) for value in equivalents}) == 1


def test_oov_terms_reduce_partial_match_without_changing_bm25_order():
    index = BM25({"x": "face face", "y": "face water"})
    short = index.search("face", {"x", "y"})
    long = index.search("see my face better in online meetings", {"x", "y"})
    assert 0 < long["y"] < long["x"] < short["x"]
    assert short["x"] / short["y"] == pytest.approx(long["x"] / long["y"])


def test_categories_remain_strict_across_languages():
    catalog = Catalog.load()
    expected = eligible_items(catalog, Filters(category="bags"))
    for name in ("کیف", "كيف", "kif", "bag"):
        assert eligible_items(catalog, Filters(category=name)) == expected
    assert not eligible_items(catalog, Filters(category="کیف ارزان"))[0]
    assert not eligible_items(catalog, Filters(category="backpack"))[0]


@pytest.mark.parametrize(
    "query", ["کفش پیاده روی ضدآب", "کفش walking ضد آب", "kafsh zede ab piade ravi"]
)
def test_offline_persian_results(query):
    response, _ = Engine(Catalog.load(), lexical_only=True).search(Request(query=query))
    assert response.results[0].id == "p06"
    assert "کفش" in response.results[0].title


@pytest.mark.skipif(not ready(MODEL), reason="Requires the multilingual encoder")
def test_concurrent_api_preserves_each_queries_results():
    queries = [
        "کتونی نایک سفید سایز ۴۲",
        "zedab walking shoes",
        "کوله‌پشتی برای سفر",
        "red mug test",
    ]
    with TestClient(create_app()) as client:

        def search(query):
            response = client.post("/search", json={"query": query, "limit": 4})
            assert response.status_code == 200
            body = response.json()
            assert body["query"] == query and body["mode"] == "hybrid"
            return [hit["id"] for hit in body["results"]]

        expected = [search(q) for q in queries]
        assert all(expected)
        with ThreadPoolExecutor(max_workers=4) as pool:
            assert list(pool.map(search, queries * 5)) == expected * 5
