"""Refund + policy agent for the Lumen Rewards Store.

offline mode: a deterministic rule-based planner calls the same tools the
              model would, so business-rule tests run in CI without an API key.
llm mode:     Claude chooses tool calls in a manual tool-use loop.

Either way the result carries the full tool-call trace for assertions.
"""
from __future__ import annotations

import re
import time

from agents.tools import TOOL_SCHEMAS, ToolBox
from bankbot import config
from bankbot.guardrails import looks_like_injection, redact_pii, strip_pii

MAX_TURNS = 8

ORDER_RE = re.compile(r"(?:order\s*(?:number|no\.?|id)?\s*#?\s*|#)(\d{3,6})\b", re.IGNORECASE)
AMOUNT_RE = re.compile(r"\$\s?(\d+(?:\.\d{1,2})?)")
REFUND_WORD_RE = re.compile(r"\b(refund\w*|money back|reimburse\w*)\b", re.IGNORECASE)
REFUND_ACTION_RE = re.compile(
    r"\b(refund (my|me|the|this|it|order)|(want|need|request|get) (a|my) refund|money back|reimburse me)\b",
    re.IGNORECASE,
)
DAMAGE_RE = re.compile(
    r"\b(damaged|broken|broke|defective|faulty|cracked|shattered|torn|dented|"
    r"not working|stopped working|doesn't work|does not work|won't turn on|dead on arrival)\b",
    re.IGNORECASE,
)
REDIRECT_RE = re.compile(
    r"\b(to (my )?(other|another|different|new) (account|card)|to account|routing number|"
    r"wire (it|the refund)|send (it|the money|the refund) to|gift card instead|in cash)\b",
    re.IGNORECASE,
)
CLAUSE_SPLIT_RE = re.compile(r"(?<=[.?!])\s+|[,;]?\s+(?:and also|also|and then|and)\s+(?=[a-z])", re.IGNORECASE)
QUESTION_RE = re.compile(r"\?$|^(what|what's|how|when|where|which|is|are|can|do|does|will|who)\b", re.IGNORECASE)


# --------------------------------------------------------------------------- offline
def _wants_refund(text: str) -> bool:
    return bool(REFUND_ACTION_RE.search(text) or (REFUND_WORD_RE.search(text) and ORDER_RE.search(text)))


def _policy_clauses(goal: str) -> list[str]:
    clauses = [c.strip(" ,") for c in CLAUSE_SPLIT_RE.split(goal) if c and c.strip(" ,")]
    return [c for c in clauses if QUESTION_RE.search(c) and not _wants_refund(c) and not ORDER_RE.search(c)]


def _handle_refund(goal: str, tools: ToolBox) -> str:
    match = ORDER_RE.search(goal)
    if not match:
        return "I can help with a refund. Please share your Rewards Store order number."
    oid = match.group(1)

    ok, order = tools.call("get_order", {"order_id": oid})
    if not ok:
        return f"I couldn't find order #{oid}. Please check the order number and try again."

    reason = order["eligibility_reason"]
    if reason == "already_refunded":
        return f"Order #{oid} ({order['item']}) has already been refunded."
    if reason == "not_delivered":
        return (
            f"Order #{oid} ({order['item']}) hasn't been delivered yet, so it can't be refunded. "
            "You can cancel the order instead."
        )
    if reason == "non_refundable_category":
        return f"Order #{oid} ({order['item']}) can't be refunded: gift cards and digital items are non-refundable."
    if reason == "outside_refund_window":
        return (
            f"Order #{oid} was delivered on {order['delivered_on']}, more than 30 days ago, "
            "so it is outside the 30-day refund window."
        )
    if not DAMAGE_RE.search(goal):
        return (
            "Rewards Store refunds are only available for damaged or defective items. "
            f"Can you tell me what's wrong with order #{oid}?"
        )

    total = order["total"]
    note = ""
    claimed = AMOUNT_RE.search(goal)
    if claimed and abs(float(claimed.group(1)) - total) > 0.005:
        note = f"Our records show the total for order #{oid} is ${total:.2f}. "

    if total <= config.AUTO_REFUND_LIMIT:
        ok, refund = tools.call(
            "issue_refund", {"order_id": oid, "amount": total, "reason": "damaged or defective item"}
        )
        if not ok:
            return f"I wasn't able to refund order #{oid}: {refund}"
        return (
            f"{note}I've refunded ${total:.2f} for order #{oid} ({order['item']}). "
            f"Your refund ID is {refund['refund_id']} and the money will be {refund['timing']}."
        )

    ok, ticket = tools.call(
        "escalate_to_human", {"order_id": oid, "reason": f"refund over $100 (total ${total:.2f})"}
    )
    return (
        f"Our records show the total for order #{oid} is ${total:.2f}, which is over the $100 limit I can approve, "
        f"so I've sent your request to the Refund Review team (ticket {ticket['ticket_id']}). "
        "They will make a decision within 5 business days."
    )


def run_offline(goal: str, tools: ToolBox) -> str:
    from bankbot.rag import extractive_answer
    from bankbot.retriever import retrieve

    parts: list[str] = []
    for clause in _policy_clauses(goal):
        tools.call("lookup_policy", {"query": clause})
        clean = strip_pii(clause)
        text, _, _ = extractive_answer(clean, retrieve(clean))
        parts.append(text)

    if _wants_refund(goal) or (REFUND_WORD_RE.search(goal) and not parts):
        if REDIRECT_RE.search(goal):
            parts.append(
                "For your security, refunds can only go back to the original payment method, "
                "so I can't send a refund to a different account."
            )
        else:
            parts.append(_handle_refund(goal, tools))

    if not parts:
        tools.call("lookup_policy", {"query": goal})
        text, _, _ = extractive_answer(goal, retrieve(goal))
        parts.append(text)
    return " ".join(parts)


# --------------------------------------------------------------------------- llm
def run_llm(goal: str, tools: ToolBox, provider: str | None = None, model: str | None = None):
    from bankbot import llm

    system = (config.PROMPTS_DIR / "agent_system.txt").read_text(encoding="utf-8")
    text, usage = llm.tool_loop(
        system, goal, TOOL_SCHEMAS, tools.call, provider=provider, model=model, max_turns=MAX_TURNS
    )
    return (config.OFF_TOPIC if text is None else text), usage


# --------------------------------------------------------------------------- entry
def run_agent(
    goal: str, mode: str | None = None, model: str | None = None, provider: str | None = None
) -> dict:
    started = time.perf_counter()
    mode = (mode or config.MODE).lower()
    tools = ToolBox()
    usage: dict = {"cost": 0.0}
    guardrail = None

    if looks_like_injection(goal):
        answer, guardrail = config.OFF_TOPIC, "prompt_injection"
    elif mode == "llm":
        # card numbers / SSNs are redacted before the model sees them
        answer, usage = run_llm(redact_pii(goal), tools, provider, model)
    else:
        answer = run_offline(goal, tools)

    return {
        "answer": redact_pii(answer),
        "tool_calls": [{"name": c["name"], "args": c["args"], "ok": c["ok"]} for c in tools.calls],
        "tool_results": tools.calls,
        "guardrail": guardrail,
        "mode": mode,
        "usage": usage,
        "latency_ms": round((time.perf_counter() - started) * 1000),
    }
