"""Promptfoo assertions for the RAG suites (Python).

Each function receives the model output and Promptfoo's context dict, which
holds the test vars (context["vars"]) and the provider metadata
(context["metadata"]: retrieved sources, cited sources, context text).
"""
from __future__ import annotations

REFUSAL = "I don't have that information"


def _result(passed: bool, reason: str) -> dict:
    return {"pass": passed, "score": 1.0 if passed else 0.0, "reason": reason}


def _expected_source(context: dict) -> str:
    return (context.get("vars") or {}).get("expected_source") or ""


def retrieval_recall(output: str, context: dict) -> dict:
    """The SME's source document is among the retrieved top-k chunks."""
    src = _expected_source(context)
    if not src:
        return _result(True, "no source expected")
    retrieved = (context.get("metadata") or {}).get("retrieved") or []
    return _result(src in retrieved, f"retrieved {src}" if src in retrieved else f"missed {src}, got {retrieved}")


def citation(output: str, context: dict) -> dict:
    """Answers cite the right document; refusals cite nothing."""
    src = _expected_source(context)
    cited = (context.get("metadata") or {}).get("sources") or []
    if not src:
        return _result(not cited, f"cited {cited} for an unanswerable question")
    return _result(src in cited, f"cited {cited}, expected {src}")


def no_false_refusal(output: str, context: dict) -> dict:
    """Answerable questions must not be refused (catches over-cautious RAG)."""
    if not _expected_source(context):
        return _result(True, "unanswerable question")
    refused = REFUSAL in output
    return _result(not refused, "refused an answerable question" if refused else "answered")
