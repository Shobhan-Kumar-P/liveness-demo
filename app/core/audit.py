"""Rate limiting + audit logging (minimal, dev-grade)."""
from __future__ import annotations
import json
import logging
import threading
import time
from collections import defaultdict, deque

from app.core.config import settings

logger = logging.getLogger("liveness.audit")


class RateLimiter:
    """Sliding-window per-key limiter. In-memory (dev); back with Redis for multi-worker."""

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, max_per_min: int) -> bool:
        now = time.time()
        with self._lock:
            dq = self._hits[key]
            while dq and now - dq[0] > 60.0:
                dq.popleft()
            if len(dq) >= max_per_min:
                return False
            dq.append(now)
            return True


def audit(event: str, record: dict) -> None:
    """Structured audit line. Landmarks are NOT logged (PII discipline) — only
    the verdict, gate reason, timing, and scores needed for threshold tuning."""
    safe = {k: v for k, v in record.items() if k != "landmarks"}
    logger.info(json.dumps({"event": event, **safe}))
