import pytest

from search.catalog import Catalog, Post, Request
from search.config import MODEL
from search.engine import Engine
from search.model import ready
from search.ranking import Candidate, caption_terms, propagate, repost
from search.retrieval import BM25


@pytest.fixture(scope="module")
def engine():
    return Engine(Catalog.load())


@pytest.mark.parametrize(
    "word", ["chrome", "blender", "footwear", "knitwear", "rainwear"]
)
def test_english_single_word_is_not_a_route(engine, word):
    assert engine.finglish.resolve(word) is None


def test_retail_phrases_and_exact_variant(engine):
    for query in ("chrome laptop bag", "shale grey jacket"):
        response = engine.search(Request(query=query))[0]
        assert not response.lexical_first
        assert response.results[0].title.isascii()
    if ready(MODEL):

        def search(q):
            return engine.search(Request(query=q))[0].results

        assert search("shale grey jacket")[0].category == "jackets"
        assert search("Nike Air Force 1 white, size 42")[0].id == "p01"
        hits = search("Air Force 1")
        assert hits[0].type == "product" and hits[0].available
        assert all(
            [h.id for h in hits].index(pid) < [h.id for h in hits].index("p03")
            for pid in ("p01", "p02")
        )


@pytest.mark.parametrize(
    "query",
    [
        "adidas shoes white",
        "کتونی آدیداس سفید سایز ۴۲",
        "هدفون سونی مشکی",
        "waterproof camera",
        "white shirt",
        "black leather belt",
    ],
)
def test_attribute_overlap_is_insufficient(engine, query):
    assert not engine.search(Request(query=query))[0].results


def test_negative_phrases(engine):
    for q in ["not waterproof jacket", "non-waterproof shoes"]:
        hits = engine.search(Request(query=q))[0].results
        assert hits
        assert all("waterproof" not in engine.intent.documents[h.id] for h in hits)
    ids = [h.id for h in engine.search(Request(query="کفش بدون بند"))[0].results]
    assert ids[0] == "p40" and "p10" not in ids


def test_translated_term_frequency_and_duplicate_stats(engine):
    a = BM25({"x": "white shoes", "y": "bags"})
    b = BM25({"x": "white shoes", "y": "bags"}, {"x": "کفش سفید"})
    assert a.search("white", {"x"}) == b.search("white", {"x"})
    assert "p01b" not in engine.catalog.products and "s07" not in engine.catalog.posts


def test_repost_requires_nonempty_overlap_in_either_language():
    def view(en, fa):
        return caption_terms(Post(id="a", caption=en, caption_fa=fa))

    assert repost(view("tea", "لیوان چای"), view("coffee", "لیوان چای"))
    assert not repost(view("the", "به"), view("a", "از"))


def test_transfer_keeps_direct_evidence(engine):
    pool = {
        "p27": Candidate(0.1, ["lexical", "title"]),
        "s17": Candidate(1, ["semantic"]),
    }
    propagate(engine.catalog, engine.catalog.links, pool)
    assert pool["p27"].signals == ["lexical", "title", "linked_post"]
    assert pool["p27"].via == "s17"


def test_ambiguity_can_be_resolved_by_context():
    from search.finglish import Finglish

    index = Finglish(["آبشار گلستان", "ابشار مرجان"])
    assert index.resolve("aabshar") is None
    assert index.resolve("aabshar golestaan") == "آبشار گلستان"
