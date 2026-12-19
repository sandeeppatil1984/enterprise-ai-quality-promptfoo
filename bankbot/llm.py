"""Provider-neutral LLM interface used in llm mode.

Two operations cover the whole app:
    json_answer(...)  one structured-output call (RAG answers)
    tool_loop(...)    a tool-calling loop (refund agent)

The backend is chosen per call: BANKBOT_PROVIDER=openai|anthropic, or
automatically from whichever API key is set (see config.resolve_provider).
"""
from __future__ import annotations

from typing import Callable

from bankbot import config

# execute(name, args) -> (ok, result) ; result is a dict or an error string
Executor = Callable[[str, dict], tuple[bool, "dict | str"]]


def _backend(provider: str):
    if provider == "openai":
        from bankbot import llm_openai as backend
    else:
        from bankbot import llm_anthropic as backend
    return backend


def usage_dict(model: str, input_tokens: int, output_tokens: int) -> dict:
    return {
        "tokenUsage": {
            "prompt": input_tokens,
            "completion": output_tokens,
            "total": input_tokens + output_tokens,
        },
        "cost": config.cost_usd(model, input_tokens, output_tokens),
    }


def json_answer(
    system: str, user: str, schema: dict, provider: str | None = None, model: str | None = None
) -> tuple[dict | None, dict]:
    """Return (parsed JSON, usage). Parsed JSON is None when the model refused."""
    provider = config.resolve_provider(provider)
    model = config.resolve_model(provider, model)
    return _backend(provider).json_answer(system, user, schema, model)


def tool_loop(
    system: str,
    user: str,
    tools: list[dict],
    execute: Executor,
    provider: str | None = None,
    model: str | None = None,
    max_turns: int = 8,
) -> tuple[str | None, dict]:
    """Run the model with tools until it answers. Returns (text, usage); text None = refused.

    `tools` use the neutral schema in agents/tools.py: name, description,
    input_schema (JSON Schema), strict.
    """
    provider = config.resolve_provider(provider)
    model = config.resolve_model(provider, model)
    return _backend(provider).tool_loop(system, user, tools, execute, model, max_turns)


GIVE_UP = "I'm sorry, I couldn't complete that request. A team member will follow up."
