"""Parse the local snapshot. Keep unknown commerce fields unknown."""

import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    field_validator,
)

from .config import DATA

log = logging.getLogger(__name__)
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Money = Annotated[int, Field(ge=0)]


def normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Product(Record):
    id: Text
    title: Text
    category: Text | None = None
    brand: Text | None = None
    description: str | None = None
    attributes: dict[Text, Text] = Field(default_factory=dict)
    price: Money | None = None
    available: bool | None = None

    @property
    def text(self) -> str:
        fields = [
            self.brand,
            self.title,
            self.category,
            *self.attributes.values(),
            self.description,
        ]
        return " ".join(x for x in fields if x)


class Post(Record):
    id: Text
    caption: Text
    creator: Text | None = None
    seller: Text | None = None
    product_ids: list[Text] = Field(default_factory=list)
    verified: bool = False
    source: dict[Text, Text] = Field(default_factory=dict)

    @property
    def text(self) -> str:
        return " ".join(x for x in (self.creator, self.seller, self.caption) if x)


class Filters(Record):
    category: Text | None = None
    max_price: Money | None = None
    available: bool | None = None

    @property
    def active(self) -> bool:
        return any(
            v is not None for v in (self.category, self.max_price, self.available)
        )


class Request(Record):
    query: Text = Field(max_length=256)
    limit: int = Field(default=10, ge=1, le=50)
    filters: Filters = Field(default_factory=Filters)

    @field_validator("query")
    @classmethod
    def meaningful(cls, value: str) -> str:
        if not re.search(r"[^\W_]", value):
            raise ValueError("Include at least one letter or number")
        return value


class Hit(Record):
    id: str
    type: Literal["product", "post"]
    title: str
    score: float
    matched_signals: list[str]
    brand: str | None = None
    category: str | None = None
    price: int | None = None
    available: bool | None = None
    attributes: dict[str, str] | None = None
    creator: str | None = None
    source: dict[str, str] | None = None
    product_ids: list[str] | None = None
    via_post: str | None = None


@dataclass
class Catalog:
    products: dict[str, Product]
    posts: dict[str, Post]
    links: dict[str, tuple[str, ...]]

    @classmethod
    def load(cls, folder: Path = DATA) -> "Catalog":
        products = TypeAdapter(list[Product]).validate_json(
            (folder / "products.json").read_bytes()
        )
        posts = TypeAdapter(list[Post]).validate_json(
            (folder / "posts.json").read_bytes()
        )
        ids = [row.id for row in [*products, *posts]]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Expected a non-empty catalog with globally unique IDs")
        by_id = {p.id: p for p in products}
        links = {}
        for post in posts:
            known = set(post.product_ids) & by_id.keys()
            if set(post.product_ids) - known:
                log.warning("Missing product reference on post %s", post.id)
            links[post.id] = tuple(sorted(known)) if post.verified else ()
        return cls(by_id, {s.id: s for s in posts}, links)
