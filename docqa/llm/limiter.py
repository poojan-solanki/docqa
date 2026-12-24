"""Rate limits shared by every process, stored in Postgres.

Each call first reserves one request + estimated tokens in a minute window and a day window
(`llm_usage`, atomic upsert). If a window would overflow, the reservation is rolled back and
the caller learns when the provider is usable again. After the call, `settle()` swaps the
estimate for the real token count. `provider_state` holds 429 cooldowns, daily exhaustion
and disabled providers.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import psycopg

from docqa import db
from docqa.llm.providers import Provider

PACIFIC = ZoneInfo("America/Los_Angeles")  # Gemini free-tier daily quotas reset at Pacific midnight


def now() -> datetime:
    return datetime.now(UTC)


def minute_start(t: datetime) -> datetime:
    return t.replace(second=0, microsecond=0)


def day_start(provider: str, t: datetime) -> datetime:
    """Start of the provider's quota day: midnight Pacific for Gemini, 00:00 UTC otherwise."""
    local = t.astimezone(PACIFIC if provider == "gemini" else UTC)
    return local.replace(hour=0, minute=0, second=0, microsecond=0)


def next_day_reset(provider: str, t: datetime) -> datetime:
    # Same-tz aware arithmetic is wall-clock, so this stays at local midnight across DST.
    return day_start(provider, t) + timedelta(days=1)


def over_limit(requests: int, tokens: int, max_requests: int, max_tokens: int) -> bool:
    """True if the window counts (after adding this call) break a limit. 0 = unlimited.

    A single call bigger than the token limit is still allowed into an empty window,
    otherwise it could never run.
    """
    if max_requests and requests > max_requests:
        return True
    return bool(max_tokens and tokens > max_tokens and requests > 1)


@dataclass
class Reservation:
    provider: str
    model: str
    minute: datetime
    day: datetime
    tokens: int  # tokens added at reserve time; settle() corrects it


_UPSERT = """
INSERT INTO llm_usage (provider, model, window_kind, window_start, requests, tokens)
VALUES (%s, %s, %s, %s, 1, %s)
ON CONFLICT (provider, model, window_kind, window_start)
DO UPDATE SET requests = llm_usage.requests + 1, tokens = llm_usage.tokens + EXCLUDED.tokens
RETURNING requests, tokens
"""


def reserve(p: Provider, est_tokens: int) -> tuple[Reservation | None, datetime | None]:
    """Try to book one call. Returns (reservation, None) on success, else (None, usable_again_at).

    usable_again_at is None when the provider is disabled for good.
    """
    t = now()
    minute, day = minute_start(t), day_start(p.name, t)
    blocked_until = None
    db.pool.open()
    with db.pool.connection() as conn, conn.transaction():
        state = conn.execute(
            "SELECT cooldown_until, exhausted_until, disabled FROM provider_state WHERE provider = %s",
            (p.name,),
        ).fetchone()
        if state and state["disabled"]:
            return None, None
        if state:
            # Latest future block wins (exhausted usually outlasts a cooldown).
            blocks = [x for x in (state["cooldown_until"], state["exhausted_until"]) if x and x > t]
            if blocks:
                return None, max(blocks)

        # Row locks from the upserts serialize concurrent callers on the same window.
        m = conn.execute(_UPSERT, (p.name, p.model, "minute", minute, est_tokens)).fetchone()
        d = conn.execute(_UPSERT, (p.name, p.model, "day", day, est_tokens)).fetchone()
        if over_limit(d["requests"], d["tokens"], p.rpd, p.tpd):
            blocked_until = next_day_reset(p.name, t)
        elif over_limit(m["requests"], m["tokens"], p.rpm, p.tpm):
            blocked_until = minute + timedelta(minutes=1)
        if blocked_until:
            raise psycopg.Rollback()  # undo both increments; the transaction block swallows this
    if blocked_until:
        return None, blocked_until
    return Reservation(p.name, p.model, minute, day, est_tokens), None


def settle(r: Reservation, actual_tokens: int) -> None:
    """Replace the reserved token estimate with what the provider actually reported."""
    delta = actual_tokens - r.tokens
    if delta:
        db.execute(
            """UPDATE llm_usage SET tokens = GREATEST(tokens + %s, 0)
               WHERE provider = %s AND model = %s
                 AND ((window_kind = 'minute' AND window_start = %s)
                   OR (window_kind = 'day' AND window_start = %s))""",
            (delta, r.provider, r.model, r.minute, r.day),
        )


def _set_state(provider: str, column: str, value, note: str) -> None:
    # column is one of our own constants, never user input.
    db.execute(
        f"""INSERT INTO provider_state (provider, {column}, note) VALUES (%s, %s, %s)
            ON CONFLICT (provider) DO UPDATE SET {column} = EXCLUDED.{column}, note = EXCLUDED.note""",
        (provider, value, note[:500]),
    )


def set_cooldown(provider: str, until: datetime, note: str) -> None:
    _set_state(provider, "cooldown_until", until, note)


def set_exhausted(provider: str, until: datetime, note: str) -> None:
    _set_state(provider, "exhausted_until", until, note)


def disable(provider: str, note: str) -> None:
    _set_state(provider, "disabled", True, note)
