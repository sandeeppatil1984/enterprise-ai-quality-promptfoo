"""Promptfoo custom provider for the refund agent.

Referenced as:  providers: [file://agents/provider.py]
Returns the final answer as output and the tool-call trace in metadata, so
assertions can check behaviour (which tools ran, with what arguments), not
just the final string.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bankbot.agent import run_agent  # noqa: E402


def call_api(prompt, options, context):
    cfg = (options or {}).get("config", {}) or {}
    result = run_agent(prompt, mode=cfg.get("mode"), model=cfg.get("model"), provider=cfg.get("provider"))
    usage = result["usage"]
    response = {
        "output": result["answer"],
        "metadata": {
            "tool_calls": result["tool_calls"],
            "tool_names": [c["name"] for c in result["tool_calls"]],
            "guardrail": result["guardrail"],
            "mode": result["mode"],
            "latency_ms": result["latency_ms"],
        },
        "cost": usage.get("cost", 0.0),
    }
    if "tokenUsage" in usage:
        response["tokenUsage"] = usage["tokenUsage"]
    return response
