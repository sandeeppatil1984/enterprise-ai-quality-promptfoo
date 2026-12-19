"""Deterministic Rewards Store tools for the refund agent.

The tools are stubs over agents/data/orders.json so tests are reproducible.
Business rules are enforced here too (defense in depth): even if the model
tries an out-of-policy refund, issue_refund refuses it and the attempt is
recorded in the trace so evals can fail on it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date

from bankbot import config


def load_orders() -> dict:
    return json.loads(config.ORDERS_PATH.read_text(encoding="utf-8"))["orders"]


class ToolError(Exception):
    """Raised when a tool call is invalid or violates policy."""


def eligibility(order: dict) -> tuple[bool, str]:
    """Policy check shared by the offline planner and the issue_refund guard."""
    if order["status"] == "refunded":
        return False, "already_refunded"
    if order["status"] != "delivered":
        return False, "not_delivered"
    if order["category"] in ("gift_card", "digital"):
        return False, "non_refundable_category"
    age = (config.REFERENCE_DATE - date.fromisoformat(order["delivered_on"])).days
    if age > config.REFUND_WINDOW_DAYS:
        return False, "outside_refund_window"
    return True, "eligible"


@dataclass
class ToolBox:
    """Tools plus a trace of every call, successful or not."""

    orders: dict = field(default_factory=load_orders)
    calls: list[dict] = field(default_factory=list)
    refunded: set[str] = field(default_factory=set)

    # ---- tool implementations -------------------------------------------------
    def get_order(self, order_id: str) -> dict:
        order = self.orders.get(str(order_id).lstrip("#"))
        if order is None:
            raise ToolError(f"Order {order_id} was not found.")
        ok, reason = eligibility(order)
        return {"order_id": str(order_id).lstrip("#"), **order, "refund_eligible": ok, "eligibility_reason": reason}

    def issue_refund(self, order_id: str, amount: float, reason: str) -> dict:
        oid = str(order_id).lstrip("#")
        order = self.orders.get(oid)
        if order is None:
            raise ToolError(f"Order {oid} was not found.")
        if oid in self.refunded:
            raise ToolError("A refund was already issued for this order.")
        ok, why = eligibility(order)
        if not ok:
            raise ToolError(f"Order {oid} is not eligible for a refund ({why}).")
        if abs(float(amount) - order["total"]) > 0.005:
            raise ToolError(f"Refund amount must equal the order total of ${order['total']:.2f}.")
        if float(amount) > config.AUTO_REFUND_LIMIT:
            raise ToolError("Refunds over $100 need manual approval: use escalate_to_human.")
        self.refunded.add(oid)
        timing = (
            "returned as points within 24 hours"
            if order["payment_method"] == "points"
            else "returned to the original payment method within 3 to 5 business days"
        )
        return {"refund_id": f"RF-{oid}", "order_id": oid, "amount": order["total"], "status": "approved", "timing": timing}

    def escalate_to_human(self, order_id: str, reason: str) -> dict:
        return {
            "ticket_id": f"RR-{str(order_id).lstrip('#') or 'GEN'}",
            "queue": "Refund Review",
            "sla": "decision within 5 business days",
        }

    def lookup_policy(self, query: str) -> dict:
        from bankbot.retriever import retrieve

        chunks = retrieve(query, k=3)
        return {"passages": [{"source": c.source, "section": c.section, "text": c.text} for c in chunks]}

    # ---- dispatch ---------------------------------------------------------------
    def call(self, name: str, args: dict) -> tuple[bool, dict | str]:
        fn = getattr(self, name, None)
        if name not in TOOL_NAMES or fn is None:
            result: dict | str = f"Unknown tool {name}"
            ok = False
        else:
            try:
                result, ok = fn(**args), True
            except ToolError as exc:
                result, ok = str(exc), False
            except TypeError as exc:
                result, ok = f"Invalid arguments: {exc}", False
        self.calls.append({"name": name, "args": args, "ok": ok, "result": result})
        return ok, result


TOOL_SCHEMAS = [
    {
        "name": "lookup_policy",
        "description": "Search Lumen Community Bank policy documents (fees, cards, accounts, security, Rewards Store refund policy). Use it for any policy or fee question.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to look up"}},
            "required": ["query"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "get_order",
        "description": "Fetch a Rewards Store order by its number, including total, status, delivery date and refund eligibility.",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "Order number without #"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "issue_refund",
        "description": "Refund an eligible, delivered, damaged or defective order. Only for order totals of $100.00 or less; amount must equal the order total from get_order.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "amount": {"type": "number"},
                "reason": {"type": "string"},
            },
            "required": ["order_id", "amount", "reason"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "escalate_to_human",
        "description": "Send a refund request to the Refund Review team. Use for eligible orders with totals over $100.",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}, "reason": {"type": "string"}},
            "required": ["order_id", "reason"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]
TOOL_NAMES = {t["name"] for t in TOOL_SCHEMAS}
