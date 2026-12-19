"""OpenAI backend (official `openai` Python SDK, Responses API).

The client reads OPENAI_API_KEY from the environment (or .env).
"""
from __future__ import annotations

import json
from functools import lru_cache


@lru_cache(maxsize=1)
def client():
    from openai import OpenAI  # imported lazily so other modes need no SDK

    return OpenAI()


def _refused(response) -> bool:
    for item in response.output or []:
        if getattr(item, "type", None) == "message":
            for part in getattr(item, "content", None) or []:
                if getattr(part, "type", None) == "refusal":
                    return True
    return False


def _usage(responses, model: str) -> dict:
    from bankbot.llm import usage_dict

    def tokens(r, field):
        return getattr(r.usage, field, 0) if r.usage else 0

    return usage_dict(
        model,
        sum(tokens(r, "input_tokens") for r in responses),
        sum(tokens(r, "output_tokens") for r in responses),
    )


def _to_openai_tool(tool: dict) -> dict:
    return {
        "type": "function",
        "name": tool["name"],
        "description": tool["description"],
        "parameters": tool["input_schema"],
        "strict": bool(tool.get("strict", True)),
    }


def json_answer(system: str, user: str, schema: dict, model: str):
    response = client().responses.create(
        model=model,
        instructions=system,
        input=user,
        text={"format": {"type": "json_schema", "name": "bank_answer", "schema": schema, "strict": True}},
    )
    if _refused(response):
        return None, _usage([response], model)
    return json.loads(response.output_text), _usage([response], model)


def tool_loop(system: str, user: str, tools: list[dict], execute, model: str, max_turns: int):
    from bankbot.llm import GIVE_UP

    oa_tools = [_to_openai_tool(t) for t in tools]
    responses = []
    kwargs: dict = {"input": [{"role": "user", "content": user}]}
    for _ in range(max_turns):
        response = client().responses.create(model=model, instructions=system, tools=oa_tools, **kwargs)
        responses.append(response)
        if _refused(response):
            return None, _usage(responses, model)

        calls = [item for item in response.output or [] if getattr(item, "type", None) == "function_call"]
        if not calls:
            return (response.output_text or "").strip(), _usage(responses, model)

        outputs = []
        for call in calls:
            try:
                args = json.loads(call.arguments or "{}")
            except json.JSONDecodeError:
                outputs.append({"type": "function_call_output", "call_id": call.call_id, "output": "Error: arguments were not valid JSON."})
                continue
            ok, result = execute(call.name, args)
            text = result if isinstance(result, str) else json.dumps(result)
            outputs.append({"type": "function_call_output", "call_id": call.call_id, "output": text if ok else f"Error: {text}"})
        # Continue the same conversation server-side; send only the tool results.
        kwargs = {"previous_response_id": response.id, "input": outputs}
    return GIVE_UP, _usage(responses, model)
