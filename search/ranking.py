"""Eligibility, score composition, post evidence and result diversity."""

from dataclasses import dataclass, field
from typing import Literal

from . import config as cfg
from .catalog import Catalog, Filters, Hit, Post, Product, Request
from .intent import Intent
from .text import PERSIAN, category_key, normalize, rewrite, tokens

Mode = Literal["lexical", "semantic", "hybrid"]


def matches(product: Product, filters: Filters) -> bool:
    return (
        (
            filters.category is None
            or category_key(product.category or "") == category_key(filters.category)
        )
        and (
            filters.max_price is None
            or (product.price is not None and product.price <= filters.max_price)
        )
        and (filters.available is None or product.available is filters.available)
    )


def eligible_items(
    catalog: Catalog, filters: Filters
) -> tuple[set[str], dict[str, tuple[str, ...]]]:
    products = {p.id for p in catalog.products.values() if matches(p, filters)}
    links = {
        key: tuple(pid for pid in ids if pid in products)
        for key, ids in catalog.links.items()
    }
    return products | {
        key for key, ids in links.items() if ids or not filters.active
    }, links


@dataclass
class Candidate:
    score: float
    signals: list[str]
    via: str | None = None
    breakdown: dict[str, float] = field(default_factory=dict)


def fuse(
    lexical: dict[str, float],
    dense: dict[str, float],
    mode: Mode,
    *,
    catalog: Catalog | None = None,
    query: str = "",
) -> dict[str, Candidate]:
    if mode == "lexical":
        return {
            key: Candidate(v, ["lexical"], breakdown={"lexical": v})
            for key, v in lexical.items()
        }
    nearest = sorted(dense, key=lambda key: (-dense[key], key))[: cfg.DENSE_DEPTH]
    semantic = {key: dense[key] for key in nearest if dense[key] > 0}
    if mode == "semantic":
        return {
            key: Candidate(v, ["semantic"], breakdown={"semantic": v})
            for key, v in semantic.items()
        }
    # Decide whether to answer once. Do not zero weak cosine evidence on lexical hits.
    weak = (
        max(lexical.values(), default=0) < cfg.MIN_LEXICAL
        and max(dense.values(), default=0) < cfg.MIN_COSINE
    )
    if weak:
        if catalog is None:
            return {}
        # A long request can dilute BM25. Require two different word matches
        # on the very same item that the encoder proposed.
        terms = set(tokens(query))
        shared = set()
        for key in lexical.keys() & semantic.keys():
            record = catalog.products.get(key) or catalog.posts[key]
            if (
                len(terms.intersection(tokens(record.text + " " + record.localized)))
                >= 2
            ):
                shared.add(key)
        lexical = {key: lexical[key] for key in shared}
        semantic = {key: semantic[key] for key in shared}
    semantic.update({key: dense[key] for key in lexical if dense.get(key, 0) > 0})
    out = {}
    for key in lexical.keys() | semantic.keys():
        signals = ["partial_match"] if weak else []
        breakdown = {}
        if key in lexical:
            signals.append("lexical")
            breakdown["lexical"] = cfg.LEXICAL_WEIGHT * lexical[key]
        if key in semantic:
            signals.append("semantic")
            breakdown["semantic"] = (1 - cfg.LEXICAL_WEIGHT) * semantic[key]
        score = sum(breakdown.values())
        out[key] = Candidate(score, signals, breakdown=breakdown)
    return out


def boost_direct(catalog: Catalog, query: str, pool: dict[str, Candidate]) -> None:
    terms = tokens(query)
    content = bool(cfg.CONTENT_CUES.intersection(terms))
    categories = {category_key(term) for term in terms}
    phrase = f" {' '.join(terms)} "

    def contains(value: str) -> bool:
        target = " ".join(tokens(value))
        return bool(target) and f" {target} " in phrase

    for key, candidate in pool.items():
        product = catalog.products.get(key)
        lift = 0.0
        if product:
            if contains(product.title) or (
                product.title_fa
                and tokens(product.title_fa)
                and set(tokens(product.title_fa)) <= set(terms)
            ):
                lift += cfg.TITLE_BONUS
                candidate.signals.append("title")
            if product.category and (
                contains(product.category)
                or category_key(product.category) in categories
            ):
                lift += cfg.FIELD_BONUS
                candidate.signals.append("category")
            values = {tokens(v) for v in product.attributes.values() if contains(v)}
            if values:
                lift += cfg.FIELD_BONUS * min(len(values), cfg.MAX_ATTRIBUTE_MATCHES)
                candidate.signals.append("attribute")
        elif content:
            lift = cfg.INTENT_BONUS
            candidate.signals.append("content_intent")
        if lift:
            before = candidate.score
            candidate.score *= 1 + lift
            candidate.breakdown["direct_boost"] = candidate.score - before


def propagate(
    catalog: Catalog, links: dict[str, tuple[str, ...]], pool: dict[str, Candidate]
) -> None:
    # Never sum engagement or copies. Keep ambiguity even if filters hide some links.
    for post_id in sorted(catalog.posts):
        if (
            post_id not in pool
            or not links[post_id]
            or catalog.posts[post_id].negative_review
        ):
            continue
        score = cfg.LINK_DISCOUNT * pool[post_id].score / len(catalog.links[post_id])
        for pid in links[post_id]:
            if pid not in pool or score > pool[pid].score:
                direct = (
                    [s for s in pool[pid].signals if s != "linked_post"]
                    if pid in pool
                    else []
                )
                pool[pid] = Candidate(
                    score,
                    [*direct, "linked_post"],
                    post_id,
                    breakdown={"linked_post": score},
                )


def caption_terms(post: Post):
    return set(tokens(post.caption)), set(tokens(post.caption_fa or ""))


def repost(left, right):
    return any(
        a and b and len(a & b) >= cfg.REPOST_OVERLAP * len(a | b)
        for a, b in zip(left, right, strict=True)
    )


def product_key(p: Product) -> tuple:
    # Retain sizes and colors. Avoid merging two sparse, unbranded records by title alone.
    if not p.brand or not p.attributes:
        return (p.id,)
    return (
        normalize(p.brand),
        normalize(p.title),
        normalize(p.category or ""),
        tuple(sorted((normalize(k), normalize(v)) for k, v in p.attributes.items())),
    )


def compact(catalog: Catalog) -> Catalog:
    """Collapse duplicate offers and same-source reposts before computing IDF."""
    offers, products, canonical = {}, {}, {}
    for key, product in sorted(catalog.products.items()):
        identity = (
            product_key(product),
            product.price,
            product.available,
            tokens(product.text),
            tokens(product.localized),
        )
        winner = offers.setdefault(identity, key)
        canonical[key] = winner
        if key == winner:
            products[key] = product
    posts, links, groups = {}, {}, {}
    for key, post in sorted(catalog.posts.items()):
        targets = tuple(sorted({canonical[pid] for pid in catalog.links[key]}))
        group = (targets, post.creator, post.seller, post.negative_review)
        seen = groups.setdefault(group, [])
        words = caption_terms(post)
        if any(repost(words, old) for old in seen):
            continue
        seen.append(words)
        links[key] = targets
        posts[key] = post
    return Catalog(products, posts, links)


def rank(
    catalog: Catalog,
    request: Request,
    mode: Mode,
    links: dict[str, tuple[str, ...]],
    lexical: dict[str, float],
    dense: dict[str, float],
    *,
    lexical_first: bool = False,
    intent: Intent | None = None,
) -> list[Hit]:
    pool = fuse(
        lexical,
        dense,
        "lexical" if lexical_first else mode,
        catalog=catalog,
        query=request.query,
    )
    if mode == "hybrid":
        boost_direct(catalog, request.query, pool)
        propagate(catalog, links, pool)
        terms = set(tokens(request.query))
        categories = (
            set().union(*(intent.categories.get(t, ()) for t in terms))
            if intent
            else set()
        )
        stocked = {
            normalize(p.title)
            for p in catalog.products.values()
            if p.id in pool and p.available
        }
        for key, item in pool.items():
            product = catalog.products.get(key)
            if not product:
                continue
            if (
                request.filters.available is None
                and product.available is False
                and normalize(product.title) in stocked
            ):
                before = item.score
                item.score *= 0.85
                item.breakdown["out_of_stock"] = item.score - before
                item.signals.append("out_of_stock")
            if (
                len(categories) == 1
                and product.category
                and product.category not in categories
                and "attribute" in item.signals
                and "title" not in item.signals
            ):
                before = item.score
                item.score *= 0.5
                item.breakdown["category_mismatch"] = item.score - before
                item.signals.append("category_mismatch")
            if "title" in item.signals and not cfg.CONTENT_CUES.intersection(terms):
                # Reward a complete product identity, but never an accessory
                # that only shares the model prefix.
                fields = [
                    product.brand or "",
                    product.title,
                    product.title_fa or "",
                    *product.attributes.keys(),
                    *product.attributes.values(),
                ]
                if terms <= set(tokens(" ".join(fields))) or (
                    product.title_fa and set(tokens(product.title_fa)) <= terms
                ):
                    before = item.score
                    item.score *= 1.25
                    item.breakdown["exact_product"] = item.score - before
                    item.signals.append("exact_product")

    persian = bool(PERSIAN.search(rewrite(request.query)))
    results = []
    products_seen = set()
    captions: list[tuple[set[str], set[str]]] = []
    link_counts: dict[tuple, int] = {}

    def order(key):
        item = pool[key]
        # An aligned product wins ties between siblings of the same post.
        return -item.score, -lexical.get(key, 0) if item.via else 0, key

    for key in sorted(pool, key=order):
        item = pool[key]
        breakdown = {k: round(v, 4) for k, v in item.breakdown.items()}
        if key in catalog.products:
            p = catalog.products[key]
            identity = product_key(p)
            if identity in products_seen:
                continue
            products_seen.add(identity)
            raw_snippet = p.description_fa if persian and p.description_fa else p.description
            snippet = (
                raw_snippet[:157].rstrip() + "..."
                if raw_snippet and len(raw_snippet) > 160
                else raw_snippet
            )
            hit = Hit(
                id=key,
                type="product",
                title=p.title_fa if persian and p.title_fa else p.title,
                price=p.price,
                available=p.available,
                brand=p.brand,
                category=p.category,
                attributes=p.attributes,
                score=item.score,
                matched_signals=item.signals,
                score_breakdown=breakdown,
                snippet=snippet,
                via_post=item.via,
            )
        else:
            post = catalog.posts[key]
            words = caption_terms(post)
            group = tuple(
                sorted({product_key(catalog.products[pid]) for pid in links[key]})
            )
            if group and link_counts.get(group, 0) >= cfg.POSTS_PER_LINK_SET:
                continue
            if any(repost(words, old) for old in captions):
                continue
            captions.append(words)
            link_counts[group] = link_counts.get(group, 0) + 1
            hit = Hit(
                id=key,
                type="post",
                title=post.caption_fa if persian and post.caption_fa else post.caption,
                negative_review=post.negative_review,
                score=item.score,
                matched_signals=item.signals,
                score_breakdown=breakdown,
                creator=post.creator or post.seller,
                source=post.source,
                product_ids=list(links[key]),
            )
        results.append(hit)
        if len(results) >= request.limit:
            break
    return results
