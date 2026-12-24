"""Fallback decisions in the LLM client, using fake OpenAI clients (no network, no DB)."""

from datetime import timedelta
from types import SimpleNamespace

import httpx
import openai
import pytest

from docqa.llm import client, limiter
from docqa.llm.providers import Provider

A = Provider("a", "model-a", "http://a", "k")
B = Provider("b", "model-b", "http://b", "k")


def err(cls, status, msg, headers=None):
    response = httpx.Response(status, headers=headers or {}, request=httpx.Request("POST", "http://x"))
    return cls(msg, response=response, body=None)


def ok(text="hello"):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                           usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2))


class FakeOpenAI:
    """Mimics client.chat.completions.create: returns or raises the queued outcomes in order."""

    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def wire(monkeypatch, fakes, reserve=None):
    """Replace network, DB and sleep with recorders. Returns the event list."""
    events = []
    monkeypatch.setattr(client, "get_chain", lambda kind: [A, B])
    monkeypatch.setattr(client, "_client", lambda p: fakes[p.name])
    monkeypatch.setattr(client, "_log", lambda prov, model, purpose, status, ids, *a, **k: events.append((status, prov)))
    monkeypatch.setattr(limiter, "reserve", reserve or (lambda p, est: (limiter.Reservation(p.name, p.model, None, None, est), None)))
    monkeypatch.setattr(limiter, "settle", lambda r, tokens: None)
    monkeypatch.setattr(limiter, "set_cooldown", lambda prov, until, note: events.append(("cooldown", prov)))
    monkeypatch.setattr(limiter, "set_exhausted", lambda prov, until, note: events.append(("exhausted", prov)))
    monkeypatch.setattr(limiter, "disable", lambda prov, note: events.append(("disabled", prov)))
    monkeypatch.setattr(client.time, "sleep", lambda s: events.append(("sleep", s)))
    return events


MSG = [{"role": "user", "content": "hi"}]


def test_short_429_sleeps_and_retries_same_provider(monkeypatch):
    events = wire(monkeypatch, {"a": FakeOpenAI(err(openai.RateLimitError, 429, "slow down", {"retry-after": "2"}), ok())})
    r = client.chat(MSG, purpose="answer")
    assert (r.provider, r.text, r.prompt_tokens, r.completion_tokens) == ("a", "hello", 5, 2)
    assert events == [("rate_limited", "a"), ("sleep", 2.0), ("ok", "a")]


def test_long_429_cools_down_and_falls_back(monkeypatch):
    events = wire(monkeypatch, {"a": FakeOpenAI(err(openai.RateLimitError, 429, "Please try again in 2m0s.")),
                                "b": FakeOpenAI(ok())})
    assert client.chat(MSG, purpose="answer").provider == "b"
    assert events == [("rate_limited", "a"), ("cooldown", "a"), ("ok", "b")]


def test_daily_429_marks_exhausted(monkeypatch):
    msg = "Rate limit reached on requests per day (RPD): Limit 1000, Used 1000"
    events = wire(monkeypatch, {"a": FakeOpenAI(err(openai.RateLimitError, 429, msg)), "b": FakeOpenAI(ok())})
    assert client.chat(MSG, purpose="answer").provider == "b"
    assert events == [("quota_exhausted", "a"), ("exhausted", "a"), ("ok", "b")]


def test_402_disables_provider(monkeypatch):
    events = wire(monkeypatch, {"a": FakeOpenAI(err(openai.APIStatusError, 402, "negative balance")), "b": FakeOpenAI(ok())})
    assert client.chat(MSG, purpose="answer").provider == "b"
    assert events == [("error", "a"), ("disabled", "a"), ("ok", "b")]


def test_server_errors_retry_with_backoff(monkeypatch):
    boom = err(openai.InternalServerError, 503, "overloaded")
    events = wire(monkeypatch, {"a": FakeOpenAI(boom, boom, ok())})
    assert client.chat(MSG, purpose="answer").provider == "a"
    assert events == [("error", "a"), ("sleep", 2), ("error", "a"), ("sleep", 4), ("ok", "a")]


def test_json_mode_rejected_retries_without_response_format(monkeypatch):
    fake = FakeOpenAI(err(openai.BadRequestError, 400, "response_format json_object is not supported"), ok("{}"))
    wire(monkeypatch, {"a": fake})
    assert client.chat(MSG, purpose="answer", json_mode=True).text == "{}"
    assert "response_format" in fake.calls[0] and "response_format" not in fake.calls[1]


def test_all_providers_blocked_raises_quota_exhausted(monkeypatch):
    far = limiter.now() + timedelta(hours=5)
    soon = limiter.now() + timedelta(hours=2)
    wire(monkeypatch, {}, reserve=lambda p, est: (None, far if p.name == "a" else soon))
    with pytest.raises(client.QuotaExhausted) as info:
        client.chat(MSG, purpose="answer")
    assert info.value.resume_after == soon


def test_short_limiter_wait_sleeps_then_succeeds(monkeypatch):
    calls = []

    def reserve(p, est):  # first pass: both providers full for ~1s; then free
        calls.append(p.name)
        if len(calls) <= 2:
            return None, limiter.now() + timedelta(seconds=1)
        return limiter.Reservation(p.name, p.model, None, None, est), None

    events = wire(monkeypatch, {"a": FakeOpenAI(ok())}, reserve=reserve)
    assert client.chat(MSG, purpose="answer").provider == "a"
    assert events[0][0] == "sleep" and events[-1] == ("ok", "a")


def test_hard_failures_raise_llm_error_not_quota(monkeypatch):
    wire(monkeypatch, {"a": FakeOpenAI(err(openai.AuthenticationError, 401, "bad key")),
                       "b": FakeOpenAI(err(openai.NotFoundError, 404, "no such model"))})
    with pytest.raises(client.LLMError) as info:
        client.chat(MSG, purpose="answer")
    assert not isinstance(info.value, client.QuotaExhausted)


def test_stream_yields_deltas_then_result(monkeypatch):
    def chunk(text=None, usage=None):
        choices = [SimpleNamespace(delta=SimpleNamespace(content=text))] if text else []
        return SimpleNamespace(choices=choices, usage=usage)

    stream = [chunk("Hel"), chunk("lo"), chunk(usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3))]
    events = wire(monkeypatch, {"a": FakeOpenAI(iter(stream))})
    s = client.chat_stream(MSG, purpose="answer")
    assert list(s) == ["Hel", "lo"]
    assert (s.result.text, s.result.prompt_tokens, s.result.completion_tokens) == ("Hello", 7, 3)
    assert events == [("ok", "a")]


def test_stream_closed_early_settles_reservation_and_closes(monkeypatch):
    def chunk(text):
        return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))], usage=None)

    class Response(list):
        closed = False

        def close(self):
            self.closed = True

    response = Response([chunk("Hel"), chunk("lo")])
    settled = []
    wire(monkeypatch, {"a": FakeOpenAI(response)})
    monkeypatch.setattr(client.limiter, "settle", lambda r, tokens: settled.append(tokens))
    s = client.chat_stream(MSG, purpose="answer")
    stream = iter(s)
    assert next(stream) == "Hel"
    stream.close()                        # client disconnected after the first token
    assert response.closed and len(settled) == 1 and s.result is None


def test_parse_wait_seconds():
    assert client.parse_wait_seconds({"retry-after": "12"}, "") == 12
    assert client.parse_wait_seconds({}, '{"retryDelay": "34s"}') == 34
    assert client.parse_wait_seconds({}, "Please try again in 1m26.4s.") == pytest.approx(86.4)
    assert client.parse_wait_seconds({}, "try again in 860ms") == pytest.approx(0.86)
    assert client.parse_wait_seconds({}, "no hint") is None


def test_estimate_tokens_counts_text_and_images():
    msgs = [{"role": "user", "content": [{"type": "text", "text": "x" * 40}, {"type": "image_url", "image_url": {}}]}]
    assert client.estimate_tokens(msgs) == 10 + client.IMAGE_TOKENS
