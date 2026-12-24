"""Window math (pure) and the atomic Postgres counter (needs docker compose Postgres)."""

import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import psycopg
import pytest

from docqa import db
from docqa.config import settings
from docqa.llm import limiter
from docqa.llm.providers import Provider


def test_day_windows_follow_provider_timezone():
    t = datetime(2026, 12, 24, 5, 30, tzinfo=UTC)  # 21:30 on Dec 23 in Los Angeles
    assert limiter.day_start("groq", t) == datetime(2026, 12, 24, tzinfo=UTC)
    assert limiter.day_start("gemini", t).astimezone(UTC) == datetime(2026, 12, 23, 8, tzinfo=UTC)
    assert limiter.next_day_reset("gemini", t).astimezone(UTC) == datetime(2026, 12, 24, 8, tzinfo=UTC)
    # DST change (Mar 8 2026, US): next Pacific midnight is 07:00 UTC, not 08:00.
    t = datetime(2026, 3, 8, 12, tzinfo=UTC)
    assert limiter.next_day_reset("gemini", t).astimezone(UTC) == datetime(2026, 3, 9, 7, tzinfo=UTC)
    assert limiter.minute_start(datetime(2026, 1, 1, 10, 7, 42, 9, tzinfo=UTC)) == datetime(2026, 1, 1, 10, 7, tzinfo=UTC)


def test_over_limit():
    assert not limiter.over_limit(8, 100, 8, 1000)
    assert limiter.over_limit(9, 100, 8, 1000)
    assert limiter.over_limit(2, 1001, 8, 1000)
    assert not limiter.over_limit(1, 5000, 8, 1000)  # one oversized call into an empty window is allowed
    assert not limiter.over_limit(10**6, 10**9, 0, 0)  # 0 = unlimited


def _postgres_up() -> bool:
    try:
        psycopg.connect(settings.database_url, connect_timeout=3).close()
        return True
    except psycopg.OperationalError:
        return False


@pytest.mark.skipif(not _postgres_up(), reason="Postgres not reachable")
def test_reserve_is_atomic_across_threads():
    db.init_schema()
    name = f"test-{uuid.uuid4().hex[:8]}"
    p = Provider(name, "m", "", "k", rpm=5, tpm=0, rpd=0, tpd=0)
    if limiter.now().second > 54:  # keep all reservations inside one minute window
        time.sleep(7)
    try:
        with ThreadPoolExecutor(10) as ex:
            results = list(ex.map(lambda _: limiter.reserve(p, 10), range(10)))
        granted = [r for r, _ in results if r]
        blocked = [until for r, until in results if not r]
        assert len(granted) == 5 and len(blocked) == 5
        assert all((u - granted[0].minute).total_seconds() == 60 for u in blocked)

        row = db.fetch_one("SELECT requests, tokens FROM llm_usage WHERE provider=%s AND window_kind='minute'",
                           (name,))
        assert row == {"requests": 5, "tokens": 50}  # rolled-back reservations left no trace

        limiter.settle(granted[0], 3)  # real usage 3 instead of the estimated 10
        row = db.fetch_one("SELECT tokens FROM llm_usage WHERE provider=%s AND window_kind='day'", (name,))
        assert row["tokens"] == 43

        far = datetime(2100, 1, 1, tzinfo=UTC)
        limiter.set_cooldown(name, far, "test")
        assert limiter.reserve(p, 1) == (None, far)
        limiter.disable(name, "test")
        assert limiter.reserve(p, 1) == (None, None)
    finally:
        db.execute("DELETE FROM llm_usage WHERE provider=%s", (name,))
        db.execute("DELETE FROM provider_state WHERE provider=%s", (name,))
