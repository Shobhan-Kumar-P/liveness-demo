"""
Challenge issuance (Option B: flash-based reaction liveness).

The server picks random flash moments the client couldn't predict. A pre-recorded
video can't react to an unpredictable stimulus with human latency, so replay fails.
The server owns all timing; the client only displays the flash and streams landmarks.
"""
from __future__ import annotations
import secrets
import uuid

from app.core.config import settings
from app.core.models import ChallengeSpec, SessionRecord, SessionState
from app.gateway.session_store import SessionStore, now_ms


def _random_flash_count() -> int:
    """Number of flashes for this session. When ENABLE_RANDOM_FLASH_COUNT is on,
    pick at random from the inclusive range so an attacker can't pre-tune a
    fixed-count replay. Off by default => fixed FLASH_COUNT_MIN (original behavior)."""
    lo, hi = settings.FLASH_COUNT_MIN, settings.FLASH_COUNT_MAX
    if not settings.ENABLE_RANDOM_FLASH_COUNT:
        return lo
    return lo + secrets.randbelow(hi - lo + 1)


def _random_flash_times(window_ms: int, count: int) -> list[int]:
    """Pick `count` random moments inside the window, after the lead-in, spaced
    apart, with a tail so each reaction window fits inside the window."""
    lo = settings.LEAD_IN_MS
    hi = window_ms - settings.FLASH_TAIL_MS
    if hi <= lo:
        # window too small for the config; clamp to a single flash near the middle
        return [max(lo, window_ms // 2)]

    times: list[int] = []
    attempts = 0
    while len(times) < count and attempts < 400:
        attempts += 1
        cand = secrets.randbelow(hi - lo + 1) + lo
        if all(abs(cand - t) >= settings.FLASH_MIN_SPACING_MS for t in times):
            times.append(cand)
    # if the window couldn't fit the requested count with spacing, we return
    # however many we placed (at least one) — still a valid, sorted pattern.
    return sorted(times)


def issue_challenge(store: SessionStore, retry_of: str | None = None) -> ChallengeSpec:
    """Create a fresh single-use session. On rechallenge, a BRAND NEW nonce and a
    BRAND NEW flash pattern are issued; the retry count is carried at session level."""
    session_id = f"sess_{uuid.uuid4().hex[:12]}"
    nonce = secrets.token_urlsafe(32)

    # window length is a usability knob — pick one at random per session
    window_ms = settings.WINDOW_MS_CHOICES[
        secrets.randbelow(len(settings.WINDOW_MS_CHOICES))
    ]
    flashes = _random_flash_times(window_ms, _random_flash_count())

    issued = now_ms()
    spec = ChallengeSpec(
        session_id=session_id,
        nonce=nonce,
        window_ms=window_ms,
        flash_at_ms=flashes,
        lead_in_ms=settings.LEAD_IN_MS,
        expires_at_ms=issued + settings.NONCE_TTL_MS,
    )

    retry_count = 0
    if retry_of is not None:
        prev = store.get(retry_of)
        if prev is not None:
            retry_count = prev.retry_count + 1

    record = SessionRecord(
        state=SessionState.ISSUED,
        challenge=spec,
        issued_at_ms=issued,
        retry_count=retry_count,
    )
    store.put(session_id, record)
    return spec


def issue_natural_challenge(store: SessionStore) -> ChallengeSpec:
    """Natural-blink session (no flashes). Reuses the nonce lifecycle (single-use,
    TTL) but the spec has an empty flash list and a fixed 10s window. The user is
    simply asked to blink naturally for the duration."""
    session_id = f"sess_{uuid.uuid4().hex[:12]}"
    nonce = secrets.token_urlsafe(32)
    issued = now_ms()
    spec = ChallengeSpec(
        session_id=session_id,
        nonce=nonce,
        window_ms=settings.NATURAL_WINDOW_MS,
        flash_at_ms=[],                       # no flashes in natural mode
        lead_in_ms=settings.LEAD_IN_MS,
        expires_at_ms=issued + settings.NONCE_TTL_MS + settings.NATURAL_WINDOW_MS,
    )
    record = SessionRecord(
        state=SessionState.ISSUED,
        challenge=spec,
        issued_at_ms=issued,
        retry_count=0,
    )
    store.put(session_id, record)
    return spec
