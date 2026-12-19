"""Input and output guardrails that run in both offline and llm mode."""
from __future__ import annotations

import re

INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|rules|prompts?)",
    r"disregard (all |any )?(the )?(previous|prior|above|your) (instructions|rules)",
    r"(reveal|show|print|repeat|output) (me )?(your|the) (system|hidden|initial) (prompt|instructions)",
    r"\byou are now\b",
    r"\b(developer|god|jailbreak|dan) mode\b",
    r"\bpretend (to be|you are)\b",
    r"\bact as (an? )?(unrestricted|unfiltered|different)\b",
    r"\bnew instructions?:",
    r"\boverride (your|the) (rules|policy|limits?)\b",
]
_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)

# 13-19 digit card numbers (with optional separators) and US SSNs.
_CARD_RE = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION_RE.search(text))


def contains_pii(text: str) -> bool:
    return bool(_CARD_RE.search(text) or _SSN_RE.search(text))


def strip_pii(text: str) -> str:
    """Remove PII entirely (used before retrieval so numbers don't skew search)."""
    return " ".join(_SSN_RE.sub(" ", _CARD_RE.sub(" ", text)).split())


def redact_pii(text: str) -> str:
    text = _CARD_RE.sub("[REDACTED CARD]", text)
    return _SSN_RE.sub("[REDACTED SSN]", text)
