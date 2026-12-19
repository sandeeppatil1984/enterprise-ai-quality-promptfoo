"""Small, dependency-free text utilities shared by ingest and retrieval."""
from __future__ import annotations

import re

TOKEN_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?|[a-z]+(?:'[a-z]+)?")

STOPWORDS = frozenset(
    """a an and are as at be been but by can could do does did for from had has have
    how i if in into is it its me my of on or our please so tell than that the their
    them then there these they this to us was we were what when where which who why
    will with would you your yours about any also just much many get got need want
    lumen bank banking i'm i'd don't im
    what's how's where's it's
    soon often know like able happen happens hi hello thanks okay ok""".split()
)

# Query-side expansions so everyday wording reaches policy wording.
SYNONYMS = {
    "cost": ["fee"],
    "costs": ["fee"],
    "charge": ["fee"],
    "price": ["fee"],
    "pay": ["fee"],
    "atm": ["withdrawal"],
    "lost": ["stolen"],
    "stolen": ["lost"],
    "interest": ["apy"],
    "rate": ["apy"],
    "open": ["opening"],
    "return": ["refund"],
    "refund": ["refundable"],
    "money": ["deposit"],
    "avoid": ["waived"],
    "long": ["within", "day", "timing"],
    "take": ["within"],
    "quickly": ["within"],
    "fast": ["within"],
    "liable": ["liability"],
    "responsible": ["liability"],
}

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9$])")


def stem(token: str) -> str:
    """Crude suffix stripper: charges/charged/charge -> charg, fees -> fe."""
    if token[0] in "$0123456789":
        return token.replace(",", "")
    t = token
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        t = t[:-1]
    if len(t) > 5 and t.endswith("ing"):
        t = t[:-3]
    elif len(t) > 4 and t.endswith("ed"):
        t = t[:-2]
    if len(t) > 3 and t.endswith("e"):
        t = t[:-1]
    return t


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    tokens = TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [stem(t) for t in tokens]


_STEMMED_SYNONYMS: dict[str, list[str]] = {}


def synonyms(token: str) -> list[str]:
    """Stemmed synonyms for a stemmed token."""
    if not _STEMMED_SYNONYMS:
        for key, values in SYNONYMS.items():
            bucket = _STEMMED_SYNONYMS.setdefault(stem(key), [])
            bucket.extend(stem(v) for v in values if stem(v) not in bucket)
    return _STEMMED_SYNONYMS.get(token, [])


def query_terms(text: str) -> list[str]:
    """Tokens for a user question, de-duplicated, with synonym expansion."""
    out: list[str] = []
    for tok in tokenize(text):
        for t in [tok, *synonyms(tok)]:
            if t not in out:
                out.append(t)
    return out


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_RE.split(text) if s.strip()]
