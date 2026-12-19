"""BM25 retrieval over the index built by rag/ingest.py."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache

from bankbot.config import DOCS_DIR, INDEX_PATH, TOP_K
from bankbot.text import query_terms

K1, B = 1.5, 0.75


@dataclass
class Chunk:
    id: str
    source: str
    section: str
    text: str
    sentences: list[str]
    tokens: list[str] = field(repr=False)
    score: float = 0.0


@lru_cache(maxsize=1)
def load_index() -> dict:
    if not INDEX_PATH.exists():
        from rag.ingest import build_index  # build on first use

        INDEX_PATH.write_text(json.dumps(build_index(DOCS_DIR)), encoding="utf-8")
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))


def idf(term: str) -> float:
    return load_index()["idf"].get(term, 0.0)


def retrieve(question: str, k: int = TOP_K) -> list[Chunk]:
    index = load_index()
    terms = query_terms(question)
    scored: list[Chunk] = []
    for c in index["chunks"]:
        tf = {}
        for t in c["tokens"]:
            tf[t] = tf.get(t, 0) + 1
        length_norm = 1 - B + B * len(c["tokens"]) / index["avg_len"]
        score = sum(
            idf(t) * tf[t] * (K1 + 1) / (tf[t] + K1 * length_norm) for t in terms if t in tf
        )
        if score > 0:
            scored.append(
                Chunk(c["id"], c["source"], c["section"], c["text"], c["sentences"], c["tokens"], score)
            )
    scored.sort(key=lambda ch: ch.score, reverse=True)
    return scored[:k]


def format_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{c.source} | {c.section}]\n{c.text}" for c in chunks)
