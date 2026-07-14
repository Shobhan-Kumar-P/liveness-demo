"""
Fusion seam.

Today this just passes the active verdict through. When the passive lane arrives,
fusion slots in HERE without touching the gateway or the FSM — that's the whole
point of building the seam now.

The two rules the seam enforces:
  1. Security VETO first: if gate_passed is False, it's a categorical reject — no
     passive score can rescue it.
  2. Biometric scores WEIGH: active_score (and later passive_score) combine on a
     calibrated curve. Security and biometrics stay on separate channels.
"""
from __future__ import annotations

from app.core.models import ActiveLaneResult, Decision
from app.core.config import settings


def fuse(active: ActiveLaneResult, passive=None, *, natural_mode: bool = False) -> Decision:
    """passive is None today. When present it will carry passive_score + trust
    metadata, and this function will do calibrated active-vetoes-passive gating."""
    # Rule 1: security veto is categorical.
    if not active.gate_passed:
        return Decision.NOT_LIVE

    # Rule 1b: same-recording replay across sessions (only when the flag is on).
    if settings.ENABLE_CROSS_SESSION_REPLAY and active.replay_fingerprint_hit:
        return Decision.NOT_LIVE

    # --- passive not integrated yet ---
    if passive is None:
        # Natural mode alone can't grant LIVE — but only downgrade when the flag
        # is on. Off by default so the natural endpoint behaves as before.
        if (settings.ENABLE_NATURAL_MODE_GATING and natural_mode
                and active.active_decision == Decision.LIVE):
            return Decision.RECHALLENGE
        return active.active_decision

    # --- future: calibrated fusion (sketch, not active today) ---
    # w_active = 1.0 - active.occluded_frame_ratio          # trust-weighted
    # w_passive = passive.quality
    # fused = (w_active * active.active_score +
    #          w_passive * passive.passive_score) / (w_active + w_passive)
    # if active.challenge_satisfied is False and active.occluded_frame_ratio < 0.1:
    #     return Decision.NOT_LIVE   # confident active veto over a passive LIVE
    # return threshold_to_decision(fused)   # per-tier APCER/BPCER thresholds
    return active.active_decision
