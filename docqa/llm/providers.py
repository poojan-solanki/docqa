"""Provider chains and limits, read from the environment / .env (see .env.example).

A chain is "provider:model,provider:model" in fallback order. Per-provider settings are
<PROVIDER>_API_KEY, _BASE_URL, _RPM, _TPM, _RPD, _TPD (0 = no limit). Providers without a key
are left out of the chain.
"""

import os
from dataclasses import dataclass
from functools import cache

from dotenv import dotenv_values  # ships with pydantic-settings

from docqa.config import settings


@dataclass(frozen=True)
class Provider:
    name: str  # "groq"
    model: str  # "openai/gpt-oss-120b"
    base_url: str
    api_key: str
    rpm: int = 0  # requests per minute
    tpm: int = 0  # tokens per minute
    rpd: int = 0  # requests per day
    tpd: int = 0  # tokens per day


def parse_chain(chain: str) -> list[tuple[str, str]]:
    """'groq:a/b,openrouter:x/y:free' -> [('groq', 'a/b'), ('openrouter', 'x/y:free')].

    Split on the FIRST ':' only: OpenRouter model slugs contain ':' themselves.
    """
    pairs = []
    for item in chain.split(","):
        item = item.strip()
        if item:
            name, _, model = item.partition(":")
            pairs.append((name.strip().lower(), model.strip()))
    return pairs


def build_chain(chain: str, env: dict) -> list[Provider]:
    """Turn a chain string into Provider objects, skipping providers with no API key."""
    providers = []
    for name, model in parse_chain(chain):
        prefix = name.upper()
        key = (env.get(f"{prefix}_API_KEY") or "").strip()
        if not key:
            continue
        rpm, tpm, rpd, tpd = (int(env.get(f"{prefix}_{k}") or 0) for k in ("RPM", "TPM", "RPD", "TPD"))
        providers.append(Provider(name, model, env.get(f"{prefix}_BASE_URL") or "", key, rpm, tpm, rpd, tpd))
    return providers


@cache
def get_chain(kind: str) -> list[Provider]:
    """'chat' or 'vision' chain for this process. Real environment variables beat .env."""
    env = {**dotenv_values(".env"), **os.environ}
    chain = settings.llm_chat_chain if kind == "chat" else settings.llm_vision_chain
    return build_chain(chain, env)
