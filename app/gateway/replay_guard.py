"""
Cross-session replay fingerprinting.

A fresh nonce per session stops *intra*-session replay: you can't resubmit the
exact same (session_id, nonce) twice. But it does nothing against an attacker who
records ONE landmark capture and replays it across many DIFFERENT fresh sessions
— each submission carries a valid, unused nonce, so the gateway waves it through.

The tell: two genuine human captures are never bit-for-bit identical (natural
micro-variation in blink timing, head sway, EAR values). A replayed recording, by
contrast, produces a near-identical landmark trajectory every time. So we compute
a coarse, quantized SIGNATURE of the motion (EAR series + head-pose trajectory),
remember recently-seen signatures with a TTL, and reject an exact repeat.

Design notes:
  - We quantize aggressively so trivial re-encoding noise doesn't change the
    signature, but a genuinely different capture does. This trades a little
    sensitivity for robustness — tune REPLAY_FP_QUANT from real logs.
  - We store only a hash, never landmarks (PII discipline, matches audit.py).
  - In-memory + TTL here for dev; back it with Redis (SET key val PX ttl, then
    SETNX-style check) in multi-worker / air-gapped prod, same as the session
    store. The interface is deliberately tiny so that swap is one file.
"""
from __future__ import annotations

import hashlib
import threading

from app.core.config import settings
from app.core.models import Frame
from app.active_lane.ear import compute_ear
from app.active_lane.quality import estimate_head_pose
from app.gateway.session_store import now_ms


def compute_signature(frames: list[Frame]) -> str:
    """Build a quantized, order-preserving signature of the capture's motion.

    We sample the EAR value and the yaw/pitch proxies per frame, quantize each to
    REPLAY_FP_QUANT buckets, and hash the resulting integer sequence. Two runs of
    the same recording quantize to the same sequence; two different live captures
    do not.
    """
    q = settings.REPLAY_FP_QUANT
    tokens: list[str] = []
    for f in frames:
        ear = compute_ear(f.landmarks)
        yaw, pitch, _ = estimate_head_pose(f.landmarks)
        # EAR is ~[0, 0.5]; yaw/pitch are ~[-1.5, 1.5] proxies. Map each to an
        # integer bucket. Clamp defensively so out-of-range values still hash.
        e = _bucket(ear, 0.0, 0.6, q)
        yb = _bucket(yaw, -1.5, 1.5, q)
        pb = _bucket(pitch, -1.5, 1.5, q)
        tokens.append(f"{e},{yb},{pb}")
    payload = "|".join(tokens).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _bucket(value: float, lo: float, hi: float, q: int) -> int:
    if hi <= lo:
        return 0
    frac = (value - lo) / (hi - lo)
    frac = min(1.0, max(0.0, frac))
    return int(frac * (q - 1))


class ReplayGuard:
    """Remembers recently-seen signatures with a TTL. seen_before() both checks
    and records atomically, so a concurrent double-submit can't slip through."""

    def __init__(self) -> None:
        self._seen: dict[str, int] = {}   # signature -> first-seen ms
        self._lock = threading.Lock()

    def _evict_expired(self, now: int) -> None:
        ttl = settings.REPLAY_FP_TTL_MS
        stale = [sig for sig, ts in self._seen.items() if now - ts > ttl]
        for sig in stale:
            del self._seen[sig]

    def seen_before(self, signature: str) -> bool:
        """Return True if this signature was already seen within the TTL (=> a
        replay of the same recording). Records it either way."""
        now = now_ms()
        with self._lock:
            self._evict_expired(now)
            if signature in self._seen:
                return True
            self._seen[signature] = now
            return False
