"""
SessionStore abstraction.

The interface is what protects you: gateway logic talks to store.consume(nonce),
never to a dict or a Redis client directly. Swapping backends is then a one-file
change that never touches the gateway.

Atomic consume semantics are baked in from day one — even the in-memory dev impl
consumes-and-returns in a single locked operation, so Redis (GETDEL / Lua) is a
drop-in rather than a semantics change.
"""
from __future__ import annotations
import threading
import time
from typing import Protocol

from app.core.models import SessionRecord, SessionState


def now_ms() -> int:
    return int(time.time() * 1000)


class SessionStore(Protocol):
    def put(self, session_id: str, record: SessionRecord) -> None: ...
    def get(self, session_id: str) -> SessionRecord | None: ...
    def consume(self, session_id: str) -> SessionRecord | None:
        """Atomically fetch the ISSUED record and flip it to SUBMITTED.
        Returns None if missing, expired, or already consumed. Single-use guarantee."""
        ...
    def update(self, session_id: str, record: SessionRecord) -> None: ...


class InMemorySessionStore:
    """Dev-only. Single process. Breaks across multiple workers — see README.
    Thread-safe atomic consume so the logic matches Redis semantics."""

    def __init__(self) -> None:
        self._data: dict[str, SessionRecord] = {}
        self._lock = threading.Lock()

    def put(self, session_id: str, record: SessionRecord) -> None:
        with self._lock:
            self._data[session_id] = record

    def get(self, session_id: str) -> SessionRecord | None:
        with self._lock:
            return self._data.get(session_id)

    def consume(self, session_id: str) -> SessionRecord | None:
        with self._lock:
            rec = self._data.get(session_id)
            if rec is None:
                return None
            # expiry check
            if now_ms() > rec.challenge.expires_at_ms:
                rec.state = SessionState.EXPIRED
                return None
            # single-use: only an ISSUED record can be consumed
            if rec.state != SessionState.ISSUED:
                return None
            rec.state = SessionState.SUBMITTED
            return rec

    def update(self, session_id: str, record: SessionRecord) -> None:
        with self._lock:
            self._data[session_id] = record


# ---------------------------------------------------------------------------
# RedisSessionStore — production target for multi-worker / air-gapped on-prem.
# Left as a documented stub: same interface, atomic consume via GETDEL/Lua,
# native TTL via SET ... PX. Uncomment and `pip install redis` when you scale.
# ---------------------------------------------------------------------------
#
# import json, redis
# class RedisSessionStore:
#     def __init__(self, url="redis://localhost:6379/0"):
#         self._r = redis.Redis.from_url(url, decode_responses=True)
#     def put(self, session_id, record):
#         ttl = max(1, record.challenge.expires_at_ms - now_ms())
#         self._r.set(f"sess:{session_id}", _dumps(record), px=ttl)
#     def get(self, session_id):
#         raw = self._r.get(f"sess:{session_id}")
#         return _loads(raw) if raw else None
#     def consume(self, session_id):
#         # Lua script: GET, check state==ISSUED and not expired, set SUBMITTED, return.
#         # Atomic under concurrency — no two workers can consume the same nonce.
#         ...
#     def update(self, session_id, record):
#         self.put(session_id, record)
