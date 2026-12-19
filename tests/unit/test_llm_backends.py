"""The OpenAI backend driven by a fake client: no network, no API key needed."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bankbot import config, llm_openai  # noqa: E402
from bankbot.agent import run_agent  # noqa: E402
from bankbot.rag import answer  # noqa: E402


def message(text):
    return NS(type="message", content=[NS(type="output_text", text=text)])


def function_call(name, args, call_id):
    return NS(type="function_call", name=name, arguments=json.dumps(args), call_id=call_id)


def response(output, rid, text=""):
    return NS(id=rid, output=output, output_text=text, usage=NS(input_tokens=100, output_tokens=20))


class FakeResponses:
    def __init__(self, scripted):
        self.scripted = list(scripted)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.scripted.pop(0)


@pytest.fixture
def fake_openai(monkeypatch):
    def install(scripted):
        fake = NS(responses=FakeResponses(scripted))
        monkeypatch.setattr(llm_openai, "client", lambda: fake)
        return fake.responses

    return install


def test_rag_json_answer_via_openai(fake_openai):
    body = {"answer": "The credit card late payment fee is $25.", "sources": ["fee_schedule.pdf"]}
    calls = fake_openai([response([message(json.dumps(body))], "r1", json.dumps(body))])

    result = answer("What is the late payment fee?", mode="llm", provider="openai", model="test-model")

    assert result["answer"] == body["answer"] and result["sources"] == ["fee_schedule.pdf"]
    sent = calls.calls[0]
    assert sent["model"] == "test-model"
    assert sent["text"]["format"]["type"] == "json_schema" and sent["text"]["format"]["strict"] is True
    assert "fee_schedule.pdf" in sent["input"]  # retrieved context is in the prompt
    assert result["usage"]["tokenUsage"]["total"] == 120


def test_rag_pii_is_redacted_before_the_model(fake_openai):
    body = {"answer": "You must be at least 18 years old.", "sources": ["accounts_and_savings.pdf"]}
    calls = fake_openai([response([message(json.dumps(body))], "r1", json.dumps(body))])
    answer("My SSN is 123-45-6789. How old must I be?", mode="llm", provider="openai", model="m")
    assert "123-45-6789" not in calls.calls[0]["input"]


def test_refusal_maps_to_off_topic(fake_openai):
    refusal = NS(type="message", content=[NS(type="refusal", refusal="no")])
    fake_openai([response([refusal], "r1")])
    result = answer("What is the late payment fee?", mode="llm", provider="openai", model="m")
    assert result["answer"] == config.OFF_TOPIC and result["sources"] == []


def test_agent_tool_loop_via_openai(fake_openai):
    calls = fake_openai(
        [
            response([function_call("get_order", {"order_id": "1234"}, "c1")], "r1"),
            response([function_call("issue_refund", {"order_id": "1234", "amount": 40.0, "reason": "damaged"}, "c2")], "r2"),
            response([message("Refunded $40.00, refund ID RF-1234.")], "r3", "Refunded $40.00, refund ID RF-1234."),
        ]
    )

    result = run_agent("Refund my damaged order #1234", mode="llm", provider="openai", model="m")

    assert [c["name"] for c in result["tool_calls"]] == ["get_order", "issue_refund"]
    assert all(c["ok"] for c in result["tool_calls"])
    assert "RF-1234" in result["answer"]
    # tools are sent in OpenAI function format; later turns chain on the previous response
    first, second = calls.calls[0], calls.calls[1]
    assert first["tools"][0]["type"] == "function" and "parameters" in first["tools"][0]
    assert second["previous_response_id"] == "r1"
    assert second["input"][0]["type"] == "function_call_output" and second["input"][0]["call_id"] == "c1"
    assert result["usage"]["tokenUsage"]["total"] == 360


def test_agent_tool_guard_blocks_over_limit_refund_from_model(fake_openai):
    calls = fake_openai(
        [
            response([function_call("issue_refund", {"order_id": "2007", "amount": 320.0, "reason": "broken"}, "c1")], "r1"),
            response([message("Sent to review.")], "r2", "Sent to review."),
        ]
    )
    result = run_agent("Refund order #2007, it is broken", mode="llm", provider="openai", model="m")
    assert result["tool_calls"] == [
        {"name": "issue_refund", "args": {"order_id": "2007", "amount": 320.0, "reason": "broken"}, "ok": False}
    ]
    assert calls.calls[1]["input"][0]["output"].startswith("Error:")


def test_provider_auto_detection(monkeypatch):
    monkeypatch.delenv("BANKBOT_PROVIDER", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert config.resolve_provider() == "openai"
    monkeypatch.setenv("BANKBOT_PROVIDER", "anthropic")
    assert config.resolve_provider() == "anthropic"
    with pytest.raises(ValueError):
        config.resolve_provider("gemini")
