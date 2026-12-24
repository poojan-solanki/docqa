"""Chain parsing and provider env reading."""

from docqa.llm.providers import build_chain, parse_chain


def test_parse_chain_splits_on_first_colon_only():
    chain = "cerebras:qwen-3.8-27b, groq:openai/gpt-oss-120b,openrouter:google/gemma-4-31b-it:free,"
    assert parse_chain(chain) == [
        ("cerebras", "qwen-3.8-27b"),
        ("groq", "openai/gpt-oss-120b"),
        ("openrouter", "google/gemma-4-31b-it:free"),
    ]


def test_build_chain_skips_providers_without_key_and_reads_limits():
    env = {
        "GROQ_API_KEY": "k1", "GROQ_BASE_URL": "https://g/v1", "GROQ_RPM": "8", "GROQ_TPD": "160000",
        "CEREBRAS_API_KEY": "",  # empty key: skipped
    }
    chain = build_chain("cerebras:qwen,groq:openai/gpt-oss-120b,gemini:flash", env)
    assert [(p.name, p.model) for p in chain] == [("groq", "openai/gpt-oss-120b")]
    p = chain[0]
    assert (p.base_url, p.rpm, p.tpm, p.rpd, p.tpd) == ("https://g/v1", 8, 0, 0, 160000)
