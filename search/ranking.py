"""Eligibility, score composition, post evidence and result diversity."""

from dataclasses import dataclass
from typing import Literal

from . import config as cfg
from .catalog import Catalog, Filters, Hit, Product, Request, normalize
from .retrieval import tokens

Mode = Literal["lexical", "semantic", "fusion", "no_links", "hybrid"]


def matches(product: Product, filters: Filters) -> bool:
    return (
        (
            filters.category is None
            or normalize(product.category or "") == normalize(filters.category)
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


def fuse(
    lexical: dict[str, float], dense: dict[str, float], mode: Mode
) -> dict[str, Candidate]:
    semantic = {key: v for key, v in dense.items() if v >= cfg.COSINE_FLOOR}
    if mode == "semantic":
        return {key: Candidate(v, ["semantic"]) for key, v in semantic.items()}
    if mode == "lexical":
        return {key: Candidate(v, ["lexical"]) for key, v in lexical.items()}
    out = {}
    for key in lexical.keys() | semantic.keys():
        signals = []
        if key in lexical:
            signals.append("lexical")
        if key in semantic:
            signals.append("semantic")
        score = cfg.LEXICAL_WEIGHT * lexical.get(key, 0) + (
            1 - cfg.LEXICAL_WEIGHT
        ) * semantic.get(key, 0)
        out[key] = Candidate(score, signals)
    return out


def boost_direct(catalog: Catalog, query: str, pool: dict[str, Candidate]) -> None:
    terms = tokens(query)
    content = bool(cfg.CONTENT_CUES.intersection(terms))
    phrase = f" {' '.join(terms)} "

    def contains(value: str) -> bool:
        target = " ".join(tokens(value))
        return bool(target) and f" {target} " in phrase

    for key, candidate in pool.items():
        product = catalog.products.get(key)
        if product:
            if contains(product.title):
                candidate.score += cfg.TITLE_BONUS
                candidate.signals.append("title")
            if product.category and contains(product.category):
                candidate.score += cfg.FIELD_BONUS
                candidate.signals.append("category")
            values = {tokens(v) for v in product.attributes.values() if contains(v)}
            if values:
                candidate.score += cfg.FIELD_BONUS * min(
                    len(values), cfg.MAX_ATTRIBUTE_MATCHES
                )
                candidate.signals.append("attribute")
        if content == (product is None):
            candidate.score += cfg.INTENT_BONUS
            candidate.signals.append("content_intent" if content else "product_prior")


def propagate(
    catalog: Catalog, links: dict[str, tuple[str, ...]], pool: dict[str, Candidate]
) -> None:
    # Never sum engagement or copies. Keep ambiguity even if filters hide some links.
    for post_id in sorted(catalog.posts):
        if post_id not in pool or not links[post_id]:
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
) -> list[Hit]:
    pool = fuse(lexical, dense, mode)
    if mode in ("no_links", "hybrid"):
        boost_direct(catalog, request.query, pool)
    if mode == "hybrid":
        propagate(catalog, links, pool)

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
                title=p.title,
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
                title=post.caption,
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
