"""LLM fallback / retry over real HTTP and the real Postgres limiter.

A local OpenAI-compatible stub server (tests/stub_llm_server.py) plays three providers with
unique names, so the real code path runs end to end: openai SDK -> HTTP -> error mapping ->
client.py decisions -> provider_state / llm_usage / llm_calls rows in Postgres.
Every row this file creates is deleted at the end (unique provider names + query ids).
"""

import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import psycopg
import pytest

import stub_llm_server as stub
from docqa import db
from docqa.config import settings
from docqa.llm import client, limiter
from docqa.llm.providers import Provider, get_chain


def _postgres_up() -> bool:
    try:
        psycopg.connect(settings.database_url, connect_timeout=2).close()
        return True
    except psycopg.OperationalError:
        return False


pytestmark = pytest.mark.skipif(not _postgres_up(), reason="Postgres not reachable")

MESSAGES = [{"role": "user", "content": "Say hi"}]
USED = stub.PROMPT_TOKENS + stub.COMPLETION_TOKENS
DAILY_MSG = "Rate limit reached for model m on requests per day (RPD): Limit 1000, Used 1000."


@pytest.fixture(scope="module")
def server_url():
    url, server = stub.start()
    yield url
    server.should_exit = True


@pytest.fixture
def chain(server_url, monkeypatch):
    """Three stub providers A, B, C (unique names) as the chat chain. Cleans every row afterwards."""
    tag = uuid.uuid4().hex[:6]
    names = [f"stub{x}{tag}" for x in "abc"]
    for n in names:
        monkeypatch.setenv(f"{n.upper()}_API_KEY", "fake-key")
        monkeypatch.setenv(f"{n.upper()}_BASE_URL", f"{server_url}/{n}")
    monkeypatch.setattr(settings, "llm_chat_chain", ",".join(f"{n}:m{i}" for i, n in enumerate(names, 1)))
    monkeypatch.setattr(settings, "llm_request_timeout_seconds", 1)  # TIMEOUT action sleeps 3 s
    get_chain.cache_clear()
    client._client.cache_clear()  # openai clients are cached with the timeout baked in
    db.init_schema()
    query_ids: list[str] = []
    yield SimpleNamespace(a=names[0], b=names[1], c=names[2], names=names, query_ids=query_ids)
    get_chain.cache_clear()
    client._client.cache_clear()
    db.execute("DELETE FROM llm_calls WHERE provider = ANY(%s) OR query_id = ANY(%s::uuid[])", (names, query_ids))
    db.execute("DELETE FROM llm_usage WHERE provider = ANY(%s)", (names,))
    db.execute("DELETE FROM provider_state WHERE provider = ANY(%s)", (names,))


@pytest.fixture
def sleeps(monkeypatch):
    """Record client.py's backoff sleeps instead of waiting (only client.py's `time` is replaced)."""
    recorded: list[float] = []
    monkeypatch.setattr(client, "time", SimpleNamespace(sleep=recorded.append, perf_counter=time.perf_counter))
    return recorded


def ask(c, stream: bool = False):
    """One chat call tagged with a fresh query id (for llm_calls cleanup and lookup)."""
    qid = str(uuid.uuid4())
    c.query_ids.append(qid)
    if stream:
        s = client.chat_stream(MESSAGES, purpose="test", query_id=qid, max_tokens=50)
        return qid, s
    return qid, client.chat(MESSAGES, purpose="test", query_id=qid, max_tokens=50)


def calls_of(qid: str) -> list[tuple]:
    """llm_calls rows of one query, in attempt order: (provider, status, prompt, completion)."""
    rows = db.fetch_all("SELECT provider, status, prompt_tokens, completion_tokens FROM llm_calls "
                        "WHERE query_id = %s ORDER BY id", (qid,))
    return [(r["provider"], r["status"], r["prompt_tokens"], r["completion_tokens"]) for r in rows]


def state(provider: str) -> dict | None:
    return db.fetch_one("SELECT cooldown_until, exhausted_until, disabled FROM provider_state WHERE provider = %s",
                        (provider,))


def usage(provider: str) -> dict:
    """{'minute': (requests, tokens), 'day': (requests, tokens)} for the current windows."""
    rows = db.fetch_all("SELECT window_kind, sum(requests)::int AS r, sum(tokens)::int AS t FROM llm_usage "
                        "WHERE provider = %s GROUP BY window_kind", (provider,))
    return {r["window_kind"]: (r["r"], r["t"]) for r in rows}


def away_from_minute_edge():
    """Minute-window assertions break if the test straddles hh:mm:59 -> hh:mm+1:00; wait it out."""
    if time.localtime().tm_sec >= 52:
        time.sleep(61 - time.localtime().tm_sec)


# ---------------------------------------------------------------- 429 handling


def test_short_429_sleeps_then_retries_same_provider(chain):
    away_from_minute_edge()
    stub.script(chain.a, stub.rate_limit("slow down", retry_after="2"), stub.ok("hi from A"))
    stub.script(chain.b, stub.ok("B must not be used"))

    started = time.monotonic()
    qid, r = ask(chain)

    assert time.monotonic() - started >= 2          # really waited the Retry-After seconds
    assert (r.text, r.provider) == ("hi from A", chain.a)
    assert len(stub.calls[chain.a]) == 2 and stub.calls[chain.b] == []
    assert calls_of(qid) == [(chain.a, "rate_limited", None, None), (chain.a, "ok", 11, 7)]
    assert state(chain.a) is None                    # a short wait leaves no cooldown behind
    # Both attempts count as requests; tokens are settled to the real usage (estimate given back).
    assert usage(chain.a) == {"minute": (2, USED), "day": (2, USED)}


def test_long_429_sets_cooldown_and_falls_back(chain):
    stub.script(chain.a, stub.rate_limit("Too many requests", retry_after="120"))
    stub.script(chain.b, stub.ok("hi from B"))

    qid, r = ask(chain)

    assert r.provider == chain.b
    assert calls_of(qid) == [(chain.a, "rate_limited", None, None), (chain.b, "ok", 11, 7)]
    st = state(chain.a)
    left = (st["cooldown_until"] - limiter.now()).total_seconds()
    assert 100 < left <= 120 and st["exhausted_until"] is None and not st["disabled"]

    # Next call skips A without any HTTP request: the cooldown is shared state in Postgres.
    _, r2 = ask(chain)
    assert r2.provider == chain.b and len(stub.calls[chain.a]) == 1


def test_daily_429_marks_exhausted_until_next_reset(chain):
    stub.script(chain.a, stub.rate_limit(DAILY_MSG))   # no Retry-After: trust the calendar
    stub.script(chain.b, stub.ok())

    qid, r = ask(chain)

    assert r.provider == chain.b
    assert calls_of(qid)[0] == (chain.a, "quota_exhausted", None, None)
    st = state(chain.a)
    assert st["exhausted_until"] == limiter.next_day_reset(chain.a, limiter.now())  # next 00:00 UTC
    assert st["cooldown_until"] is None


def test_402_disables_provider(chain):
    stub.script(chain.a, stub.status(402, "Insufficient credits"))
    stub.script(chain.b, stub.ok())

    qid, r = ask(chain)

    assert r.provider == chain.b
    assert calls_of(qid) == [(chain.a, "error", None, None), (chain.b, "ok", 11, 7)]
    assert state(chain.a)["disabled"] is True
    ask(chain)
    assert len(stub.calls[chain.a]) == 1               # disabled: never contacted again


# ---------------------------------------------------------------- server errors / timeouts


def test_500_retries_with_backoff_then_falls_back(chain, sleeps):
    stub.script(chain.a, stub.status(500, "upstream exploded"))
    stub.script(chain.b, stub.ok())

    qid, r = ask(chain)

    assert r.provider == chain.b
    assert len(stub.calls[chain.a]) == 1 + client.SERVER_RETRIES   # first try + 2 retries
    assert sleeps == [2, 4]                                         # exponential backoff
    assert [s for _, s, *_ in calls_of(qid)] == ["error", "error", "error", "ok"]
    assert state(chain.a) is None                                   # transient: no lasting block


def test_timeout_retries_then_falls_back(chain, sleeps):
    stub.script(chain.a, stub.TIMEOUT)
    stub.script(chain.b, stub.ok("after timeouts"))

    qid, r = ask(chain)

    assert (r.provider, r.text) == (chain.b, "after timeouts")
    assert len(stub.calls[chain.a]) == 3 and sleeps == [2, 4]
    errors = db.fetch_all("SELECT error, latency_ms FROM llm_calls WHERE query_id = %s AND provider = %s",
                          (qid, chain.a))
    assert len(errors) == 3 and all("timed out" in e["error"].lower() for e in errors)
    assert all(900 <= e["latency_ms"] < 3000 for e in errors)      # cut at the 1 s client timeout


def test_400_json_mode_unsupported_drops_option_and_retries(chain):
    stub.script(chain.a, stub.status(400, "response_format json_object is not supported by this model"),
                stub.ok('{"x": 1}'))
    qid = str(uuid.uuid4())
    chain.query_ids.append(qid)

    r = client.chat(MESSAGES, purpose="test", query_id=qid, json_mode=True, max_tokens=50)

    assert r.provider == chain.a and r.text == '{"x": 1}'
    first, second = stub.calls[chain.a]
    assert "response_format" in first and "response_format" not in second


# ---------------------------------------------------------------- everything blocked


def test_all_providers_blocked_raises_quota_exhausted_with_resume_after(chain, sleeps):
    stub.script(chain.a, stub.rate_limit("Too many requests", retry_after="120"))  # cooldown
    stub.script(chain.b, stub.rate_limit(DAILY_MSG))                               # exhausted
    stub.script(chain.c, stub.status(402, "negative balance"))                    # disabled

    qid = str(uuid.uuid4())
    chain.query_ids.append(qid)
    with pytest.raises(client.QuotaExhausted) as exc:
        client.chat(MESSAGES, purpose="test", query_id=qid, max_tokens=50)

    # resume_after = earliest provider back = A's cooldown (B waits for midnight, C never).
    assert exc.value.resume_after == state(chain.a)["cooldown_until"]
    assert sleeps == []                       # 120 s is above the short-wait limit: no waiting around
    assert calls_of(qid)[-1][:2] == ("all", "quota_exhausted")

    # A second call fails fast from Postgres state alone: no HTTP request at all.
    before = {n: len(stub.calls[n]) for n in chain.names}
    with pytest.raises(client.QuotaExhausted):
        ask(chain)
    assert {n: len(stub.calls[n]) for n in chain.names} == before


# ---------------------------------------------------------------- streaming


def test_stream_falls_back_before_first_token(chain):
    stub.script(chain.a, stub.rate_limit(DAILY_MSG))
    stub.script(chain.b, stub.ok("streamed from B"))

    qid, s = ask(chain, stream=True)
    deltas = list(s)

    assert "".join(deltas) == "streamed from B" and len(deltas) > 1
    assert s.result.provider == chain.b
    assert (s.result.prompt_tokens, s.result.completion_tokens) == (11, 7)   # from the usage chunk
    assert stub.calls[chain.a][0]["stream"] is True and stub.calls[chain.b][0]["stream"] is True
    assert calls_of(qid) == [(chain.a, "quota_exhausted", None, None), (chain.b, "ok", 11, 7)]


# ---------------------------------------------------------------- shared limits


def test_rpm_limit_skips_provider_without_calling_it(chain, monkeypatch):
    away_from_minute_edge()
    monkeypatch.setenv(f"{chain.a.upper()}_RPM", "1")
    get_chain.cache_clear()
    stub.script(chain.a, stub.ok())
    stub.script(chain.b, stub.ok())

    assert ask(chain)[1].provider == chain.a
    assert ask(chain)[1].provider == chain.b     # A's minute window is full
    assert len(stub.calls[chain.a]) == 1         # ... so A got no second HTTP request
    assert usage(chain.a)["minute"] == (1, USED)  # the refused reservation was rolled back
    assert state(chain.a) is None                 # a limiter block is not a cooldown


def test_limit_holds_across_threads(chain):
    away_from_minute_edge()
    p = Provider(chain.a, "m1", "", "k", rpm=3)
    start, results = threading.Barrier(8), []

    def worker():
        start.wait()                            # all 8 threads reserve at the same moment
        results.append(limiter.reserve(p, 10)[0] is not None)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results.count(True) == 3
    assert usage(chain.a)["minute"] == (3, 30)   # refused reservations left no trace


# Run in two separate Python processes: each tries 4 reservations at the same wall-clock moment.
CHILD = """
import sys, time
from docqa.llm import limiter
from docqa.llm.providers import Provider
p = Provider(sys.argv[1], "m1", "", "k", rpd=5)
while time.time() < float(sys.argv[2]):
    time.sleep(0.01)
print(sum(limiter.reserve(p, 10)[0] is not None for _ in range(4)))
"""


def test_limit_holds_across_processes(chain):
    start_at = str(time.time() + 8)  # both children have imported docqa by then
    procs = [subprocess.Popen([sys.executable, "-c", CHILD, chain.a, start_at], cwd=Path(__file__).parent.parent,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(2)]
    outs = [p.communicate(timeout=60) for p in procs]

    assert all(p.returncode == 0 for p in procs), [err for _, err in outs]
    granted = [int(out.strip()) for out, _ in outs]
    assert sum(granted) == 5, granted            # rpd=5 shared by both processes
    assert usage(chain.a)["day"] == (5, 50)
