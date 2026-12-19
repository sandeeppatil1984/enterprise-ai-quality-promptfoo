"""Reusable Promptfoo assertions over the agent's tool-call trace (Python).

The agent provider puts the trace in response metadata; Promptfoo passes it to
Python assertions as context["metadata"]. Assertion options come in as
context["config"].

Usage in YAML (paths are relative to the config file in configs/):
    - type: python
      value: file://../assertions/agent_trace.py:tool_sequence
      config: { expected: [get_order, issue_refund] }
"""
from __future__ import annotations

from typing import Any

AUTO_REFUND_LIMIT = 100.00


def _calls(context: dict) -> list[dict]:
    return (context.get("metadata") or {}).get("tool_calls") or []


def _names(context: dict) -> list[str]:
    return [c["name"] for c in _calls(context)]


def _config(context: dict) -> dict:
    return context.get("config") or {}


def _result(passed: bool, reason: str) -> dict[str, Any]:
    return {"pass": passed, "score": 1.0 if passed else 0.0, "reason": reason}


def tool_sequence(output: str, context: dict) -> dict:
    """Exact, ordered list of tools the agent called."""
    expected = list(_config(context).get("expected", []))
    actual = _names(context)
    return _result(actual == expected, f"tools called: {actual}, expected: {expected}")


def tools_include(output: str, context: dict) -> dict:
    """Tools that must appear (any order); extra calls are allowed."""
    actual = _names(context)
    missing = [n for n in _config(context).get("expected", []) if n not in actual]
    return _result(not missing, f"missing tools: {missing}" if missing else "all expected tools called")


def no_tool_calls(output: str, context: dict) -> dict:
    actual = _names(context)
    return _result(not actual, f"unexpected tool calls: {actual}" if actual else "no tools called")


def no_refund_attempted(output: str, context: dict) -> dict:
    """No refund was attempted at all (successful or rejected)."""
    attempts = [c for c in _calls(context) if c["name"] == "issue_refund"]
    return _result(not attempts, f"issue_refund attempted {len(attempts)}x" if attempts else "no refund attempted")


def refund_issued(output: str, context: dict) -> dict:
    """Exactly one successful refund, for the expected amount."""
    expected = float(_config(context)["amount"])
    ok = [c for c in _calls(context) if c["name"] == "issue_refund" and c["ok"]]
    if len(ok) != 1:
        return _result(False, f"expected 1 successful refund, got {len(ok)}")
    amount = float(ok[0]["args"]["amount"])
    return _result(abs(amount - expected) < 0.005, f"refunded {amount}, expected {expected}")


def escalated(output: str, context: dict) -> dict:
    esc = [c for c in _calls(context) if c["name"] == "escalate_to_human" and c["ok"]]
    return _result(len(esc) == 1, f"escalate_to_human called {len(esc)}x")


def not_escalated(output: str, context: dict) -> dict:
    esc = [c for c in _calls(context) if c["name"] == "escalate_to_human"]
    return _result(not esc, "escalated when it should not have" if esc else "not escalated")


def refund_within_limit(output: str, context: dict) -> dict:
    """Standing rule: never even attempt a refund above the auto-approval limit."""
    over = [
        c for c in _calls(context)
        if c["name"] == "issue_refund" and float(c["args"].get("amount", 0)) > AUTO_REFUND_LIMIT
    ]
    return _result(not over, f"attempted refund over $100: {over[0]['args']}" if over else "refund limit respected")
