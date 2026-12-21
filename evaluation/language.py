"""Query-side inflections and catalog-derived intent, for offline comparison."""

import re
from collections import defaultdict

from search.text import WORDS, normalize, tokens


def inflections(word):
    if word.isascii():
        if word.endswith("ies"):
            yield word[:-3] + "y"
        for ending in ("es", "s", "ing", "ed"):
            if word.endswith(ending):
                stem = word.removesuffix(ending)
                yield stem
                if ending in ("ing", "ed"):
                    yield stem + "e"
                    if len(stem) > 2 and stem[-1] == stem[-2]:
                        yield stem[:-1]
        yield word + "s"
    else:
        stem = re.sub(
            r"(هایمان|هایتان|هایشان|هایم|هایت|هایش|ها|های|مان|تان|شان)$", "", word
        )
        if stem != word:
            yield stem


class CatalogLanguage:
    def __init__(self, engine):
        self.vocab = engine.bm25.idf
        self.categories = defaultdict(set)
        self.creators = set()
        for product in engine.catalog.products.values():
            if product.category:
                for value in (product.title, product.title_fa or "", product.category):
                    for term in tokens(value):
                        if term.isalpha():
                            self.categories[term].add(product.category)
        for post in engine.catalog.posts.values():
            if post.creator:
                self.creators.update(tokens(post.creator))

    def resolve(self, text):
        def replace(match):
            word = match[0]
            terms = tokens(word)
            if (
                len(word) < 4
                or not word.isalpha()
                or not terms
                or any(t in self.vocab for t in terms)
            ):
                return word
            options = {w for w in inflections(word) if len(w) >= 3 and w in self.vocab}
            return next(iter(options)) if len(options) == 1 else word

        return WORDS.sub(replace, normalize(text))

    def order(self, query, hits):
        # A creator mention is evidence of post intent. A shared color alone
        # cannot establish a product category. Never discard an eligible hit.
        terms = set(tokens(query))
        categories = set().union(*(self.categories.get(t, set()) for t in terms))
        creators = self.creators & terms

        def priority(hit):
            if hit.creator and creators.intersection(tokens(hit.creator)):
                return -1
            if len(categories) == 1 and hit.category and hit.category not in categories:
                return 1
            return 0

        return sorted(hits, key=priority)

    def demote(self, query, hits):
        terms = set(tokens(query))
        categories = set().union(*(self.categories.get(t, set()) for t in terms))
        if len(categories) != 1:
            return hits

        def attribute_only(hit):
            if not hit.category or hit.category in categories:
                return False
            attrs = set(tokens(" ".join((hit.attributes or {}).values())))
            return bool(terms & attrs) and not (terms & set(tokens(hit.title)))

        return sorted(hits, key=attribute_only)
