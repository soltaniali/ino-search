"""Conservative evidence checks for short shopping phrases and explicit exclusions."""

from collections import defaultdict
from itertools import pairwise

from .catalog import Catalog
from .text import tokens

NEGATORS = {"not", "non", "without", "بدون", "فاقد"}


def exclusions(terms):
    return {term for prev, term in pairwise(terms) if prev in NEGATORS}


class Intent:
    def __init__(self, catalog: Catalog):
        self.categories = defaultdict(set)
        self.attributes = set()
        self.brands = set()
        self.fields = set()
        self.product_classes = set()
        self.measurements = defaultdict(set)
        self.field_values = defaultdict(set)
        for product in catalog.products.values():
            self.brands.update(tokens(product.brand or ""))
            self.product_classes.update(tokens(product.category or ""))
            self.fields.update(tokens(" ".join(product.attributes)))
            self.attributes.update(tokens(" ".join(product.attributes.values())))
            for name, value in product.attributes.items():
                parts = tokens(value)
                for field in tokens(name):
                    self.field_values[field].update(parts)
                for number, unit in pairwise(parts):
                    if number.isdigit() and unit.isalpha():
                        self.measurements[unit].add(number)
            for title in (product.title, product.title_fa or ""):
                parts = tokens(title)
                if product.category:
                    for part in (*parts, *tokens(product.category)):
                        if part.isalpha():
                            self.categories[part].add(product.category)
        self.documents = {
            key: tokens(item.text + " " + item.localized)
            for key, item in (catalog.products | catalog.posts).items()
        }
        self.vocabulary = set().union(*self.documents.values())

    def unsupported(self, terms):
        for left, right in pairwise(terms):
            if (
                left in self.field_values
                and right.isdigit()
                and right not in self.field_values[left]
            ):
                return True
            if (
                right in self.measurements
                and left.isdigit()
                and left not in self.measurements[right]
            ):
                return True
        # Catch short specifications supported only by generic attributes.
        if not 2 <= len(terms) <= 5 or self.brands.intersection(terms):
            return False
        if not self.attributes.intersection(terms):
            return False
        classes = set(terms).intersection(self.categories)
        if len(classes) >= 2:
            return False
        if not classes:
            # Incidental description mentions (e.g. a component) are weak
            # evidence when no product even contains the whole short phrase.
            return len(terms) <= 3 and not any(
                set(terms) <= set(doc) for doc in self.documents.values()
            )
        # Descriptive evidence beyond a category and common attribute values
        # can support a request even when one modifier is unfamiliar.
        if (
            self.vocabulary.intersection(terms)
            - classes
            - self.attributes
            - self.fields
        ):
            return False
        for i, term in enumerate(terms):
            if term in self.vocabulary or not term.isalpha():
                continue
            # An unknown qualifier next to a class may be an absent brand.
            if classes.intersection(terms[max(0, i - 1) : i + 2]):
                return True
        return False

    def restrict(self, query, eligible, links, *, inferred=False):
        terms = tokens(query)
        denied = exclusions(terms)
        if not denied:
            # Do not let a rare inferred modifier in another department
            # outrank the explicit product class on a two-term search.
            if (
                inferred
                and len(terms) == 2
                and self.product_classes.intersection(terms)
                and not any(set(terms) <= set(self.documents[key]) for key in eligible)
            ):
                return set(), links
            if not inferred and self.unsupported(terms):
                return set(), links
            return eligible, links
        # A local negative phrase in the listing can support the request.
        allowed = set()
        for key in eligible:
            doc = self.documents[key]
            if not (denied.intersection(doc) - exclusions(doc)):
                allowed.add(key)
        remaining = {
            k: tuple(pid for pid in ids if pid in allowed) for k, ids in links.items()
        }
        allowed.difference_update(
            k for k, ids in links.items() if ids and not remaining[k]
        )
        return allowed, remaining
