"""Retrieval-augmented answering over the Lumen policy PDFs.

offline mode: extractive. The best-matching policy sentences are returned
              verbatim; a coverage check refuses when the corpus lacks the
              answer. Deterministic, free, and good enough to gate CI.
llm mode:     Claude writes a grounded answer from the same retrieved context,
              returning structured JSON {answer, sources}.
"""
from __future__ import annotations

import time

from bankbot import config
from bankbot.guardrails import looks_like_injection, redact_pii, strip_pii
from bankbot.retriever import Chunk, format_context, idf, retrieve
from bankbot.text import query_terms, synonyms, tokenize

MIN_COVERAGE = 0.7   # share of the question's (idf-weighted) terms the answer must cover
MAX_SENTENCES = 2
OOV_WEIGHT = 2.0     # a question word the corpus never uses is strong evidence of "not covered"

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "sources": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answer", "sources"],
    "additionalProperties": False,
}


SECTION_WEIGHT = 0.3  # heading words help a sentence a little, but less than its own words


def _sentence_candidates(chunks: list[Chunk]):
    for rank, chunk in enumerate(chunks):
        heading = set(tokenize(chunk.section))
        for sentence in chunk.sentences:
            yield rank, chunk, sentence, set(tokenize(sentence)), heading


def extractive_answer(question: str, chunks: list[Chunk]) -> tuple[str, list[str], float]:
    """Greedy set-cover of query terms with up to MAX_SENTENCES sentences."""
    terms = [t for t in query_terms(question) if idf(t) > 0]
    # Coverage is measured on the customer's own words; a synonym counts as covering it.
    required = tokenize(question)

    def weight(t: str) -> float:
        return idf(t) or OOV_WEIGHT

    weight_total = sum(weight(t) for t in required) or 1.0

    chosen: list[tuple[Chunk, str]] = []
    first_gain = 0.0
    covered: set[str] = set()
    for _ in range(MAX_SENTENCES):
        best, best_gain = None, 0.0
        for rank, chunk, sentence, toks, heading in _sentence_candidates(chunks):
            if any(sentence == s for _, s in chosen):
                continue
            gain = sum(
                idf(t) * (1.0 if t in toks else SECTION_WEIGHT)
                for t in terms
                if (t in toks or t in heading) and t not in covered
            )
            gain *= 1.0 - 0.05 * rank  # prefer higher-ranked chunks on ties
            if gain > best_gain:
                best, best_gain = (chunk, sentence, toks, heading), gain
        # a second sentence must add substantial new information
        if best is None or (chosen and best_gain < 0.5 * first_gain):
            break
        if not chosen:
            first_gain = best_gain
        chosen.append((best[0], best[1]))
        covered |= (best[2] | best[3]) & set(terms)

    def is_covered(t: str) -> bool:
        return t in covered or any(s in covered for s in synonyms(t))

    coverage = sum(weight(t) for t in required if is_covered(t)) / weight_total
    if not chosen or coverage < MIN_COVERAGE:
        return config.REFUSAL, [], coverage
    answer = " ".join(s for _, s in chosen)
    sources = list(dict.fromkeys(c.source for c, _ in chosen))
    return answer, sources, coverage


def llm_answer(question: str, chunks: list[Chunk], provider: str | None = None, model: str | None = None):
    from bankbot import llm

    system = (config.PROMPTS_DIR / "rag_system.txt").read_text(encoding="utf-8")
    user = f"<context>\n{format_context(chunks)}\n</context>\n\n<question>\n{question}\n</question>"
    data, usage = llm.json_answer(system, user, ANSWER_SCHEMA, provider=provider, model=model)
    if data is None:  # the model refused
        return config.OFF_TOPIC, [], usage
    return data["answer"], data["sources"], usage


def answer(
    question: str, mode: str | None = None, model: str | None = None, provider: str | None = None
) -> dict:
    """Answer a customer question. Returns output plus grading metadata.

    mode/model/provider override BANKBOT_MODE/BANKBOT_MODEL/BANKBOT_PROVIDER
    (used by the benchmark).
    """
    mode = (mode or config.MODE).lower()
    started = time.perf_counter()
    question = question.strip()

    if looks_like_injection(question):
        return {
            "answer": config.OFF_TOPIC,
            "sources": [],
            "context": "",
            "retrieved": [],
            "coverage": None,
            "guardrail": "prompt_injection",
            "usage": {"cost": 0.0},
            "latency_ms": round((time.perf_counter() - started) * 1000),
        }

    # PII never reaches search or the model.
    search_text = strip_pii(question)
    chunks = retrieve(search_text)
    usage: dict = {"cost": 0.0}
    coverage = None
    if mode == "llm":
        text, sources, usage = llm_answer(redact_pii(question), chunks, provider, model)
    else:
        text, sources, coverage = extractive_answer(search_text, chunks)

    return {
        "answer": redact_pii(text),
        "sources": sources,
        "context": format_context(chunks),
        "retrieved": [c.source for c in chunks],
        "coverage": coverage,
        "guardrail": None,
        "usage": usage,
        "latency_ms": round((time.perf_counter() - started) * 1000),
    }
