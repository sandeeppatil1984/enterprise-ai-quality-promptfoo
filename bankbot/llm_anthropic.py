"""Claude backend (Anthropic Python SDK)."""
from __future__ import annotations

import json
from functools import lru_cache

from bankbot import config

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@lru_cache(maxsize=1)
def client():
    import anthropic  # imported lazily so other modes need no SDK

    # Resolves ANTHROPIC_API_KEY, or an `ant auth login` profile.
    return anthropic.Anthropic()


def _create(model: str, **kwargs):
    """messages.create with project defaults.

    Uses the server-side refusal fallback (beta) so a safety-classifier decline
    is retried on a fallback model instead of failing the eval outright.
    """
    output_config = {"effort": config.EFFORT, **kwargs.pop("output_config", {})}
    return client().beta.messages.create(
        model=model,
        max_tokens=8000,
        output_config=output_config,
        betas=[FALLBACK_BETA],
        fallbacks="default",
        **kwargs,
    )


def _text(response) -> str:
    return "".join(b.text for b in response.content if b.type == "text").strip()


def _usage(responses, model: str) -> dict:
    from bankbot.llm import usage_dict

    return usage_dict(
        model,
        sum(r.usage.input_tokens for r in responses),
        sum(r.usage.output_tokens for r in responses),
    )


def json_answer(system: str, user: str, schema: dict, model: str):
    response = _create(
        model,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"format": {"type": "json_schema", "schema": schema}},
    )
    if response.stop_reason == "refusal":
        return None, _usage([response], model)
    return json.loads(_text(response)), _usage([response], model)


def tool_loop(system: str, user: str, tools: list[dict], execute, model: str, max_turns: int):
    from bankbot.llm import GIVE_UP

    messages = [{"role": "user", "content": user}]
    responses = []
    for _ in range(max_turns):
        response = _create(model, system=system, tools=tools, messages=messages)
        responses.append(response)
        if response.stop_reason == "refusal":
            return None, _usage(responses, model)
        if response.stop_reason != "tool_use":
            return _text(response), _usage(responses, model)

        messages.append({"role": "assistant", "content": response.content})
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            ok, result = execute(block.name, dict(block.input))
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result if isinstance(result, str) else json.dumps(result),
                    "is_error": not ok,
                }
            )
        messages.append({"role": "user", "content": results})
    return GIVE_UP, _usage(responses, model)
