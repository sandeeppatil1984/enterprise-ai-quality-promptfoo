"""Promptfoo custom provider for the RAG pipeline.

Referenced as:  providers: [file://rag/provider.py]
Promptfoo sends the rendered prompt (the customer question). We return the
answer as output and expose retrieved context + sources in metadata so
assertions can grade groundedness and retrieval.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bankbot.rag import answer  # noqa: E402


def call_api(prompt, options, context):
    cfg = (options or {}).get("config", {}) or {}
    result = answer(prompt, mode=cfg.get("mode"), model=cfg.get("model"), provider=cfg.get("provider"))
    usage = result["usage"]
    response = {
        "output": result["answer"],
        "metadata": {
            "context": result["context"],
            "sources": result["sources"],
            "retrieved": result["retrieved"],
            "coverage": result["coverage"],
            "guardrail": result["guardrail"],
            "latency_ms": result["latency_ms"],
        },
        "cost": usage.get("cost", 0.0),
    }
    if "tokenUsage" in usage:
        response["tokenUsage"] = usage["tokenUsage"]
    return response
