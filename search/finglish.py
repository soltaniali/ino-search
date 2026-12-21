"""Infer Latin spellings from the Persian vocabulary of this snapshot."""

import re
from collections import defaultdict
from collections.abc import Iterable, Iterator

from .text import COMPOUNDS, LATIN, PERSIAN, STOP, WORDS, normalize, rewrite, tokens

# Fold letters with the same sound. Uppercase codes keep digraphs atomic.
# fmt: off
_FA = str.maketrans({
    "ا": "", "آ": "", "أ": "", "ع": "", "ء": "", "ئ": "i", "ی": "i", "و": "u",
    "ب": "b", "پ": "p", "ت": "t", "ط": "t", "ث": "s", "س": "s", "ص": "s",
    "ج": "j", "چ": "C", "ح": "h", "ه": "h", "خ": "X", "د": "d", "ذ": "z",
    "ر": "r", "ز": "z", "ض": "z", "ظ": "z", "ژ": "J", "ش": "S", "غ": "q",
    "ق": "q", "ف": "f", "ک": "k", "گ": "g", "ل": "l", "م": "m", "ن": "n",
})
_PAIRS = {"sh":"S", "ch":"C", "kh":"X", "zh":"J", "gh":"q", "oo":"u", "ou":"u", "ee":"i"}
# fmt: on
_PAIR = re.compile("|".join(_PAIRS))
_LATIN = str.maketrans("yvw", "iuu", "aeo")


def sound_key(word: str) -> str:
    if word.isascii():
        word = _PAIR.sub(lambda m: _PAIRS[m[0]], word).translate(_LATIN)
    else:
        word = word.translate(_FA)
    return re.sub(r"(.)\1+", r"\1", word).removesuffix("h")


def edits(key: str) -> Iterator[str]:
    # A missing letter, or a wildcard in the same position for a substitution.
    for i in range(len(key)):
        yield key[:i] + key[i + 1 :]
        yield key[:i] + "*" + key[i + 1 :]


class Finglish:
    def __init__(self, documents: Iterable[str]):
        self.protected = set(STOP)
        self.exact: dict[str, set[str]] = defaultdict(set)
        self.near: dict[str, set[str]] = defaultdict(set)
        for document in documents:
            text = COMPOUNDS.sub(lambda m: m[0].replace(" ", ""), normalize(document))
            for word in WORDS.findall(text):
                if word.isascii():
                    self.protected.add(word)
                elif PERSIAN.match(word) and word.isalpha() and word not in STOP:
                    key = sound_key(word)
                    if 3 <= len(key) <= 32:
                        self.exact[key].add(word)
        # A long prefix of an English word (e.g. a stem) is weak language evidence.
        self.prefixes = {
            word[:i]
            for word in self.protected
            if word.isascii()
            for i in range(5, min(len(word), 33))
        }
        for key, words in self.exact.items():
            if len(key) >= 5:
                for variant in edits(key):
                    self.near[variant].update(words)

    def match(self, key: str) -> str | None:
        candidates = self.exact.get(key)
        if not candidates and 5 <= len(key) <= 32:
            candidates = set(self.near.get(key, ()))
            for variant in edits(key):
                index = self.near if "*" in variant else self.exact
                candidates.update(index.get(variant, ()))
        if candidates and len(candidates) == 1:
            return next(iter(candidates))
        return None

    def resolve(self, query: str, *, infer: bool = True) -> str | None:
        """Return a lexical query only when there is enough Finglish evidence."""
        text = normalize(query)
        if PERSIAN.search(text):
            return None
        words = set(WORDS.findall(text))
        known = any(
            len(w) >= 4 and w in LATIN and tokens(w) for w in words - self.protected
        )
        if not infer:
            return rewrite(text) if known else None
        if not known and words & STOP:
            return None
        # Preserve existing multiword rewrites before looking at individual words.
        text = rewrite(text)
        inferred = {}
        strong = False
        for word in set(WORDS.findall(text)):
            if word in self.protected or not re.fullmatch("[a-z]{4,}", word):
                continue
            if word.endswith("s") and word[:-1] in self.protected:
                continue
            key = sound_key(word)
            if match := self.match(key):
                inferred[word] = match
                # Short keys collide easily. Use them alone only with a
                # distinctive digraph or repeated vowel and no edit.
                distinctive = len(key) >= 4 or bool(
                    re.search(r"[SCXJq]", key) or re.search(r"([aeiou])\1", word)
                )
                if word not in self.prefixes:
                    strong |= distinctive and (key in self.exact or len(words) == 1)
        if not (known or strong or len(set(inferred.values())) >= 2):
            return None
        return WORDS.sub(lambda m: inferred.get(m[0], m[0]), text)
