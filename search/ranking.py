"""Eligibility, score composition, post evidence and result diversity."""

from dataclasses import dataclass
from typing import Literal

from . import config as cfg
from .catalog import Catalog, Filters, Hit, Product, Request
from .text import PERSIAN, category_key, normalize, rewrite, tokens

Mode = Literal[
    "lexical",
    "semantic",
    "rrf",
    "fusion",
    "links_only",
    "no_links",
    "ungated",
    "strict",
    "previous",
    "aliases_first",
    "hybrid",
]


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


def reciprocal_ranks(scores: dict[str, float]) -> dict[str, float]:
    ordered = sorted(scores, key=lambda key: (-scores[key], key))
    return {key: 1 / (cfg.RRF_K + position) for position, key in enumerate(ordered, 1)}


def fuse(
    lexical: dict[str, float],
    dense: dict[str, float],
    mode: Mode,
    *,
    catalog: Catalog | None = None,
    query: str = "",
) -> dict[str, Candidate]:
    if mode == "lexical":
        return {key: Candidate(v, ["lexical"]) for key, v in lexical.items()}
    nearest = sorted(dense, key=lambda key: (-dense[key], key))[: cfg.DENSE_DEPTH]
    semantic = {key: dense[key] for key in nearest if dense[key] > 0}
    if mode == "semantic":
        return {key: Candidate(v, ["semantic"]) for key, v in semantic.items()}
    # Decide whether to answer once. Do not zero weak cosine evidence on lexical hits.
    weak = (
        mode != "ungated"
        and max(lexical.values(), default=0) < cfg.MIN_LEXICAL
        and max(dense.values(), default=0) < cfg.MIN_COSINE
    )
    if weak:
        if mode == "strict" or catalog is None:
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
    if mode == "rrf":
        lexical = reciprocal_ranks(lexical)
        semantic = reciprocal_ranks(semantic)
    else:
        semantic.update({key: dense[key] for key in lexical if dense.get(key, 0) > 0})
    out = {}
    for key in lexical.keys() | semantic.keys():
        signals = ["partial_match"] if weak else []
        if key in lexical:
            signals.append("lexical")
        if key in semantic:
            signals.append("semantic")
        if mode == "rrf":
            score = lexical.get(key, 0) + semantic.get(key, 0)
        else:
            score = cfg.LEXICAL_WEIGHT * lexical.get(key, 0) + (
                1 - cfg.LEXICAL_WEIGHT
            ) * semantic.get(key, 0)
        out[key] = Candidate(score, signals)
    return out


def boost_direct(catalog: Catalog, query: str, pool: dict[str, Candidate]) -> None:
    terms = tokens(query)
    content = bool(cfg.CONTENT_CUES.intersection(terms))
    categories = {category_key(term) for term in terms}
    if "backpack" in terms:
        categories.add("bags")
    phrase = f" {' '.join(terms)} "

    def contains(value: str) -> bool:
        target = " ".join(tokens(value))
        return bool(target) and f" {target} " in phrase

    for key, candidate in pool.items():
        product = catalog.products.get(key)
        lift = 0.0
        if product:
            if contains(product.title) or (
                product.title_fa and contains(product.title_fa)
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
        candidate.score *= 1 + lift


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
                pool[pid] = Candidate(score, ["linked_post"], post_id)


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


def rank(
    catalog: Catalog,
    request: Request,
    mode: Mode,
    links: dict[str, tuple[str, ...]],
    lexical: dict[str, float],
    dense: dict[str, float],
    *,
    lexical_first: bool = False,
) -> list[Hit]:
    pool = fuse(
        lexical,
        dense,
        "lexical" if lexical_first else mode,
        catalog=catalog,
        query=request.query,
    )
    if mode in ("no_links", "ungated", "strict", "hybrid"):
        boost_direct(catalog, request.query, pool)
    if mode in ("links_only", "ungated", "strict", "hybrid"):
        propagate(catalog, links, pool)

    persian = bool(PERSIAN.search(rewrite(request.query)))
    results = []
    products_seen = set()
    captions: list[set[str]] = []
    link_counts: dict[tuple, int] = {}
    for key in sorted(pool, key=lambda k: (-pool[k].score, k)):
        item = pool[key]
        if key in catalog.products:
            p = catalog.products[key]
            identity = product_key(p)
            if identity in products_seen:
                continue
            products_seen.add(identity)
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
                via_post=item.via,
            )
        else:
            post = catalog.posts[key]
            words = set(tokens(post.caption))
            group = tuple(
                sorted({product_key(catalog.products[pid]) for pid in links[key]})
            )
            if group and link_counts.get(group, 0) >= cfg.POSTS_PER_LINK_SET:
                continue
            if any(
                len(words & old) >= cfg.REPOST_OVERLAP * len(words | old)
                for old in captions
            ):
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
                creator=post.creator or post.seller,
                source=post.source,
                product_ids=list(links[key]),
            )
        results.append(hit)
        if len(results) >= request.limit:
            break
    return results
