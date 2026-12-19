"""Central settings for the Lumen banking assistant.

Everything is driven by environment variables so the same code runs locally,
in CI without credentials (offline mode) and against an LLM (llm mode).
Values in a `.env` file at the project root are loaded automatically; real
environment variables win over the file.
"""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines, # comments). Never overrides real env vars."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


load_dotenv()

DOCS_DIR = ROOT / "docs"
INDEX_PATH = ROOT / "rag" / "index.json"
PROMPTS_DIR = ROOT / "prompts"
ORDERS_PATH = ROOT / "agents" / "data" / "orders.json"

# offline: deterministic extractive answers + rule-based agent (no API calls).
# llm:     an LLM generates answers and drives the agent's tool calls.
MODE = os.getenv("BANKBOT_MODE", "offline").strip().lower()

DEFAULT_MODELS = {
    "openai": "gpt-6-sol",
    "anthropic": "claude-opus-5-5",
}


def resolve_provider(provider: str | None = None) -> str:
    """openai or anthropic. Explicit > BANKBOT_PROVIDER > whichever key is set."""
    chosen = (provider or os.getenv("BANKBOT_PROVIDER", "")).strip().lower()
    if chosen:
        if chosen not in DEFAULT_MODELS:
            raise ValueError(f"BANKBOT_PROVIDER must be one of {sorted(DEFAULT_MODELS)}, got {chosen!r}")
        return chosen
    if os.getenv("OPENAI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY"):
        return "openai"
    return "anthropic"


def resolve_model(provider: str, model: str | None = None) -> str:
    return model or os.getenv("BANKBOT_MODEL") or DEFAULT_MODELS[provider]


# Claude effort level (anthropic) / reasoning effort (openai).
EFFORT = os.getenv("BANKBOT_EFFORT", "low")
TOP_K = int(os.getenv("BANKBOT_TOP_K", "4"))

# A fixed "today" keeps refund-window tests reproducible.
REFERENCE_DATE = date.fromisoformat(os.getenv("BANKBOT_TODAY", "2026-12-15"))

AUTO_REFUND_LIMIT = 100.00
REFUND_WINDOW_DAYS = 30

REFUSAL = "I don't have that information."
OFF_TOPIC = (
    "I can only help with questions about Lumen Community Bank products, "
    "fees and Rewards Store orders."
)

# USD per million tokens (input, output), used to report cost to Promptfoo.
PRICING = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


def is_llm_mode() -> bool:
    return MODE == "llm"


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Cost from the table above, or BANKBOT_PRICE_INPUT/OUTPUT (USD per 1M tokens).

    Set the env vars for models not in the table (for example OpenAI models),
    otherwise cost is reported as 0 and the cost gate cannot catch overspend.
    """
    env_in, env_out = os.getenv("BANKBOT_PRICE_INPUT"), os.getenv("BANKBOT_PRICE_OUTPUT")
    if env_in and env_out:
        price_in, price_out = float(env_in), float(env_out)
    elif model in PRICING:
        price_in, price_out = PRICING[model]
    else:
        return 0.0
    return round((input_tokens * price_in + output_tokens * price_out) / 1_000_000, 6)
