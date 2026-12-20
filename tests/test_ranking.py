import pytest

from search.catalog import Catalog, Filters, Post, Product, Request
from search.ranking import eligible_items, fuse, rank


def test_fusion_preserves_scale_and_signal_provenance():
    pool = fuse(
        {"a": 0.8, "b": 0.2}, {"b": 0.6, "c": 0.9, "a": 0.1, "d": 0.05}, "fusion"
    )
    assert set(pool) == {"a", "b", "c", "d"}
    assert pool["a"].score == pytest.approx(0.45)
    assert pool["a"].signals == ["lexical", "semantic"]
    assert pool["b"].score == pytest.approx(0.4)
    assert pool["b"].signals == ["lexical", "semantic"]
    assert pool["c"].score == pytest.approx(0.45)


def test_weak_evidence_can_abstain_and_rrf_rewards_agreement():
    assert not fuse({"x": 0.04}, {"x": 0.3}, "hybrid")
    assert fuse({"x": 0.04}, {"x": 0.3}, "ungated")
    pool = fuse({"x": 0.6, "y": 0.4}, {"y": 0.7}, "rrf")
    assert pool["y"].score == pytest.approx(1 / 62 + 1 / 61)
    assert pool["y"].score > pool["x"].score


def test_partial_results_require_distinct_terms_on_one_candidate():
    catalog = Catalog.load()
    scores = {"p01": 0.04, "p02": 0.05}
    pool = fuse(scores, scores, "hybrid", catalog=catalog, query="Nike سفید")
    assert list(pool) == ["p01"] and "partial_match" in pool["p01"].signals
    assert not fuse(scores, scores, "hybrid", catalog=catalog, query="nike Nike")
    assert not fuse(scores, scores, "strict", catalog=catalog, query="nike white")


def test_black_alone_cannot_buy_a_fixed_score_increase():
    catalog = Catalog.load()
    _, links = eligible_items(catalog, Filters())
    hits = rank(
        catalog,
        Request(query="black buds"),
        "hybrid",
        links,
        {"p02": 0.10, "s15": 0.25},
        {},
    )
    assert hits[0].id == "s15"
    assert next(hit.score for hit in hits if hit.id == "p02") == pytest.approx(0.053)


@pytest.mark.parametrize("post_id", ["s03", "s18"])
def test_failure_demo_remains_visible_but_cannot_promote_product(post_id):
    catalog = Catalog.load()
    _, links = eligible_items(catalog, Filters())
    hits = rank(catalog, Request(query="تست"), "hybrid", links, {post_id: 0.6}, {})
    assert len(hits) == 1 and hits[0].negative_review and hits[0].product_ids
    assert "content_intent" in hits[0].matched_signals


def test_same_title_prefers_more_matched_attributes():
    products = {
        key: Product(id=key, title="Coast", attributes={"color": "blue", "size": size})
        for key, size in [("a", "38"), ("b", "39")]
    }
    hits = rank(
        Catalog(products, {}, {}),
        Request(query="Coast blue 39"),
        "hybrid",
        {},
        {"a": 0.5, "b": 0.5},
        {},
    )
    assert hits[0].id == "b"
    assert hits[0].score > hits[1].score


def test_category_word_is_a_soft_signal():
    products = {
        key: Product(id=key, title="Coast", category=cat)
        for key, cat in [("a", "belts"), ("b", "bags")]
    }
    hits = rank(
        Catalog(products, {}, {}),
        Request(query="Coast bags"),
        "hybrid",
        {},
        {"a": 0.4, "b": 0.4},
        {},
    )
    assert [h.id for h in hits] == ["b", "a"]
    assert "category" in hits[0].matched_signals


def test_post_cannot_combine_different_products_to_meet_filters():
    c = Catalog.load()
    # s11 has cheaper pants and a more expensive jacket.
    ids, links = eligible_items(c, Filters(category="jackets", max_price=700000))
    assert "s11" not in ids and not links["s11"]
    ids, links = eligible_items(
        c, Filters(category=" Jackets ", max_price=1190000, available=True)
    )
    assert "s11" in ids and links["s11"] == ("p18",)
    hits = rank(c, Request(query="navy outfit"), "hybrid", links, {"s11": 1.0}, {})
    assert [h.id for h in hits] == ["s11", "p18"]
    assert hits[0].product_ids == ["p18"]
    assert hits[1].via_post == "s11"
    assert hits[1].score == pytest.approx(hits[0].score * 0.70 / 2)
    assert hits[1].matched_signals == ["linked_post"]


def test_repeat_evidence_does_not_stack_or_flood():
    product = Product(id="p", title="Tank")
    posts = {
        k: Post(id=k, caption=caption)
        for k, caption in [
            ("a", "dog walking"),
            ("b", "cat sitting"),
            ("c", "car washing"),
        ]
    }
    links = {k: ("p",) for k in posts}
    hits = rank(
        Catalog({"p": product}, posts, links),
        Request(query="video"),
        "hybrid",
        links,
        dict.fromkeys(posts, 1.0),
        {},
    )
    assert [h.id for h in hits] == ["a", "b", "p"]
    assert hits[-1].via_post == "a"
    assert hits[-1].score == pytest.approx(hits[0].score * 0.7)


def test_repost_and_variant_diversity():
    c = Catalog.load()
    _, links = eligible_items(c, Filters())
    candidates = dict.fromkeys(["s06", "s07", "p01", "p01b", "p02", "p03"], 1.0)
    hits = rank(c, Request(query="shoe"), "lexical", links, candidates, {})
    assert [hit.id for hit in hits] == ["p01", "p02", "p03", "s06"]
