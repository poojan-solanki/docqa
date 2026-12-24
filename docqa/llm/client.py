"""LLM calls over OpenAI-compatible free tiers, with shared rate limits and fallback.

    chat(messages, purpose, ...)        -> LLMResult
    chat_stream(messages, purpose, ...) -> ChatStream (iterate for text deltas, then .result)
    vision(prompt, png_bytes, purpose)  -> LLMResult

Each call walks the provider chain in order (see providers.py). Per provider:
- the Postgres limiter must grant a reservation, otherwise we note when it frees up and move on;
- 429 with a short wait: sleep and retry once; longer: cooldown; "per day" / very long: exhausted;
- 402 (OpenRouter negative balance): disable the provider;
- timeouts / 5xx: a couple of retries with backoff, then the next provider;
- 400 about response_format / stream_options: drop that option and retry.
If no provider can serve the call, wait when the earliest one frees up soon, else raise
QuotaExhausted. Every HTTP attempt writes one `llm_calls` row.
"""

import base64
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from functools import cache

import openai
from openai import OpenAI

from docqa import db
from docqa.config import settings
from docqa.llm import limiter
from docqa.llm.providers import Provider, get_chain

IMAGE_TOKENS = 1000  # rough token cost of one image, for the reservation estimate
MAX_ROUNDS = 5  # passes over the chain while waiting for short rate-limit windows
SERVER_RETRIES = 2  # extra attempts on timeouts / 5xx before trying the next provider
UNKNOWN_WAIT_SECONDS = 60  # cooldown after a 429 that does not say how long to wait

DAILY = re.compile(r"per.?day|daily|\bRPD\b|\bTPD\b", re.IGNORECASE)


class LLMError(RuntimeError):
    """No provider in the chain could answer."""


class QuotaExhausted(LLMError):
    """Every provider is cooling down, out of daily quota, or unconfigured."""

    def __init__(self, resume_after: datetime | None, message: str = ""):
        self.resume_after = resume_after  # earliest time a provider should be usable again
        super().__init__(message or f"all LLM providers exhausted until {resume_after}")


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int


def is_configured(kind: str = "chat") -> bool:
    """True if the 'chat' or 'vision' chain has at least one provider with a key."""
    return bool(get_chain(kind))


@cache
def _client(p: Provider) -> OpenAI:
    # max_retries=0: retries and fallback are handled here, with the shared limiter.
    return OpenAI(base_url=p.base_url, api_key=p.api_key,
                  timeout=settings.llm_request_timeout_seconds, max_retries=0)


def estimate_tokens(messages: list[dict]) -> int:
    """~4 characters per token; images count as IMAGE_TOKENS."""
    total = 0
    for m in messages:
        content = m.get("content") or ""
        if isinstance(content, str):
            total += len(content) // 4
        else:  # multimodal list of parts
            for part in content:
                total += len(part.get("text", "")) // 4 if part.get("type") == "text" else IMAGE_TOKENS
    return total


def _duration(text: str) -> float:
    """'1m26.4s' -> 86.4, '860ms' -> 0.86, '34s' -> 34."""
    units = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}
    return sum(float(n) * units[u] for n, u in re.findall(r"([\d.]+)(ms|h|m|s)", text))


def parse_wait_seconds(headers, text: str) -> float | None:
    """How long a 429 asks us to wait: Retry-After header, Gemini retryDelay, or 'try again in'."""
    retry_after = headers.get("retry-after")
    if retry_after:
        try:
            return float(retry_after)
        except ValueError:
            try:  # HTTP-date form
                return max((parsedate_to_datetime(retry_after) - limiter.now()).total_seconds(), 0)
            except (TypeError, ValueError):
                pass
    m = re.search(r"retryDelay\W+([\d.]+s)", text) or re.search(r"try again in ([\d.hms]+)", text, re.IGNORECASE)
    return _duration(m.group(1)) if m else None


def _log(provider: str, model: str, purpose: str, status: str, ids: tuple, prompt_tokens=None,
         completion_tokens=None, latency_ms=None, error: str | None = None) -> None:
    query_id, doc_id = ids
    db.execute(
        """INSERT INTO llm_calls (doc_id, query_id, purpose, provider, model, prompt_tokens,
                                  completion_tokens, latency_ms, status, error)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
        (doc_id, query_id, purpose, provider, model, prompt_tokens, completion_tokens,
         latency_ms, status, error[:1000] if error else None),
    )


@dataclass
class _Opened:
    """A successful HTTP response (or open stream) plus what is needed to log it."""
    provider: Provider
    reservation: limiter.Reservation
    response: object
    started: float  # time.perf_counter() at request start


def _try(p: Provider, purpose: str, kwargs: dict, est: int, ids: tuple):
    """Call one provider. Returns (opened, None), or (None, usable_again_at), or (None, None)
    when the provider failed and should not be retried during this call."""
    short_retry_used = False
    server_errors = 0
    while True:
        reservation, until = limiter.reserve(p, est)
        if not reservation:
            return None, until
        started = time.perf_counter()
        try:
            if kwargs.get("stream") and p.name == "gemini" and p.model.startswith("gemini-3"):
                kwargs["reasoning_effort"] = "minimal"
            if kwargs.get("stream") and p.name == "groq" and "gpt-oss" in p.model:
                kwargs["reasoning_effort"] = "low"
            return _Opened(p, reservation, _client(p).chat.completions.create(model=p.model, **kwargs), started), None
        except openai.OpenAIError as e:
            limiter.settle(reservation, 0)  # failed request: give the estimated tokens back
            ms = int((time.perf_counter() - started) * 1000)
            info = {"latency_ms": ms, "error": str(e)}  # same details on every llm_calls row below

            if isinstance(e, openai.RateLimitError):  # 429
                text = f"{e.message} {e.body}"
                wait = parse_wait_seconds(e.response.headers, text)
                daily = bool(DAILY.search(text))
                if daily and (wait is None or p.name == "gemini"):
                    # Gemini's retryDelay is unreliable for daily quotas; trust the calendar.
                    until = limiter.next_day_reset(p.name, limiter.now())
                else:
                    until = limiter.now() + timedelta(seconds=wait or UNKNOWN_WAIT_SECONDS)
                if daily or (wait or 0) > settings.llm_daily_exhausted_threshold_seconds:
                    _log(p.name, p.model, purpose, "quota_exhausted", ids, **info)
                    limiter.set_exhausted(p.name, until, str(e))
                    return None, until
                _log(p.name, p.model, purpose, "rate_limited", ids, **info)
                if not kwargs.get("stream") and wait is not None and wait <= settings.llm_max_short_retry_seconds and not short_retry_used:
                    short_retry_used = True
                    time.sleep(wait)
                    continue
                limiter.set_cooldown(p.name, until, str(e))
                return None, until

            if isinstance(e, openai.APIStatusError) and e.status_code == 402:
                _log(p.name, p.model, purpose, "error", ids, **info)
                limiter.disable(p.name, f"402 payment required: {e}")
                return None, None

            if isinstance(e, openai.BadRequestError):
                # Some providers reject optional features; drop the one named in the error and retry.
                msg = str(e).lower()
                dropped = [k for k, words in (("response_format", ("response_format", "json")),
                                              ("stream_options", ("stream_options", "include_usage")))
                           if k in kwargs and any(w in msg for w in words)]
                _log(p.name, p.model, purpose, "error", ids, **info)
                if not dropped:
                    return None, None
                for k in dropped:
                    kwargs.pop(k)
                continue

            _log(p.name, p.model, purpose, "error", ids, **info)
            if isinstance(e, (openai.APIConnectionError, openai.InternalServerError)):  # timeouts, 5xx
                server_errors += 1
                if not kwargs.get("stream") and server_errors <= SERVER_RETRIES:
                    time.sleep(2 ** server_errors)
                    continue
            return None, None  # auth errors, 404 model, 413 too large, retries used up, ...


def _open(kind: str, purpose: str, kwargs: dict, est: int, ids: tuple) -> _Opened:
    """Walk the chain until one provider returns a response."""
    chain = get_chain(kind)
    if not chain:
        raise QuotaExhausted(None, f"no {kind} provider has an API key (see .env.example)")
    failed: set[Provider] = set()
    waits: list[datetime] = []
    for _ in range(MAX_ROUNDS):
        waits = []
        for p in chain:
            if p in failed:
                continue
            opened, until = _try(p, purpose, dict(kwargs), est, ids)
            if opened:
                return opened
            if until:
                waits.append(until)
            else:
                failed.add(p)
        if not waits:
            break  # every provider hard-failed
        delay = (min(waits) - limiter.now()).total_seconds()
        if kwargs.get("stream") or delay > settings.llm_max_short_retry_seconds:
            break
        time.sleep(max(delay, 0) + 0.5)  # earliest window frees up soon: wait for it
    if waits:
        _log("all", kind, purpose, "quota_exhausted", ids, error=f"resume after {min(waits)}")
        raise QuotaExhausted(min(waits))
    raise LLMError(f"every {kind} provider failed for purpose={purpose}")


def _finish(o: _Opened, purpose: str, ids: tuple, text: str, prompt_tokens: int,
            completion_tokens: int) -> LLMResult:
    ms = int((time.perf_counter() - o.started) * 1000)
    limiter.settle(o.reservation, prompt_tokens + completion_tokens)
    _log(o.provider.name, o.provider.model, purpose, "ok", ids, prompt_tokens, completion_tokens, ms)
    return LLMResult(text, o.provider.name, o.provider.model, prompt_tokens, completion_tokens, ms)


def _complete(kind, messages, purpose, query_id, doc_id, json_mode, max_tokens, temperature) -> LLMResult:
    kwargs = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    ids = (query_id, doc_id)
    prompt_est = estimate_tokens(messages)
    o = _open(kind, purpose, kwargs, prompt_est + max_tokens, ids)
    r = o.response
    text = (r.choices[0].message.content or "") if r.choices else ""
    text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)  # some reasoning models inline thoughts
    if r.usage:
        return _finish(o, purpose, ids, text, r.usage.prompt_tokens, r.usage.completion_tokens)
    return _finish(o, purpose, ids, text, prompt_est, len(text) // 4)


def chat(messages: list[dict], purpose: str, query_id=None, doc_id=None, json_mode: bool = False,
         max_tokens: int = 1500, temperature: float = 0) -> LLMResult:
    """One chat completion with fallback. Raises QuotaExhausted / LLMError."""
    return _complete("chat", messages, purpose, query_id, doc_id, json_mode, max_tokens, temperature)


def vision(prompt: str, image_png_bytes: bytes, purpose: str, doc_id=None,
           max_tokens: int = 1500) -> LLMResult:
    """Ask a vision model about one PNG image (sent inline as a data URI)."""
    url = "data:image/png;base64," + base64.b64encode(image_png_bytes).decode()
    messages = [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": url}},
    ]}]
    return _complete("vision", messages, purpose, None, doc_id, False, max_tokens, 0)


class ChatStream:
    """Iterate for text deltas. After iteration ends, `.result` holds the LLMResult.

    Fallback only happens before the first token (when the request is opened). A stream
    that breaks midway logs an error row and raises LLMError.
    """

    def __init__(self, opened: _Opened, purpose: str, ids: tuple, prompt_est: int):
        self._opened, self._purpose, self._ids, self._prompt_est = opened, purpose, ids, prompt_est
        self.result: LLMResult | None = None

    def __iter__(self):
        o, parts, usage, finished = self._opened, [], None, False
        try:
            for chunk in o.response:
                if getattr(chunk, "usage", None):
                    usage = chunk.usage  # final chunk when stream_options.include_usage is honoured
                if chunk.choices and chunk.choices[0].delta.content:
                    parts.append(chunk.choices[0].delta.content)
                    yield parts[-1]
            finished = True
        except openai.OpenAIError as e:
            ms = int((time.perf_counter() - o.started) * 1000)
            _log(o.provider.name, o.provider.model, self._purpose, "error", self._ids,
                 latency_ms=ms, error=f"stream broke: {e}")
            raise LLMError(f"{o.provider.name} stream failed: {e}") from e
        finally:
            if not finished:
                # Broken stream or client disconnect (generator closed early): replace the reservation's
                # worst-case estimate with what was actually sent so far, and release the HTTP connection.
                limiter.settle(o.reservation, self._prompt_est + len("".join(parts)) // 4)
                close = getattr(o.response, "close", None)
                if close:
                    close()
        text = "".join(parts)
        if usage:
            self.result = _finish(o, self._purpose, self._ids, text, usage.prompt_tokens, usage.completion_tokens)
        else:
            self.result = _finish(o, self._purpose, self._ids, text, self._prompt_est, len(text) // 4)


def chat_stream(messages: list[dict], purpose: str, query_id=None, doc_id=None, json_mode: bool = False,
                max_tokens: int = 1500, temperature: float = 0) -> ChatStream:
    """Open a streaming completion with fallback (raises QuotaExhausted here, before any token)."""
    kwargs = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature,
              "stream": True, "stream_options": {"include_usage": True}}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    ids = (query_id, doc_id)
    prompt_est = estimate_tokens(messages)
    return ChatStream(_open("chat", purpose, kwargs, prompt_est + max_tokens, ids), purpose, ids, prompt_est)


if __name__ == "__main__":
    # Smoke test: one tiny request per configured provider. `uv run python -m docqa.llm.client`
    for kind in ("chat", "vision"):
        for p in get_chain(kind):
            started = time.perf_counter()
            try:
                r = _client(p).chat.completions.create(
                    model=p.model, max_tokens=200, messages=[{"role": "user", "content": "Reply with: OK"}])
                text = (r.choices[0].message.content or "").strip()[:40] if r.choices else ""
                print(f"{kind:6} {p.name}:{p.model} ok {time.perf_counter() - started:.1f}s -> {text!r}")
            except openai.OpenAIError as e:
                print(f"{kind:6} {p.name}:{p.model} FAILED {type(e).__name__}: {str(e)[:200]}")
