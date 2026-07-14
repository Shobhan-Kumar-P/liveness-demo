"""
Data models and enums.

The ActiveLaneResult is the fusion-ready seam: it separates the security VETO
channel (gate_passed) from the biometric WEIGH channel (active_score). Fusion
later reads active_score + trust metadata; a failed gate is a categorical reject
no passive score can override.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class SessionState(str, Enum):
    ISSUED = "ISSUED"
    SUBMITTED = "SUBMITTED"
    VERIFIED = "VERIFIED"
    FAILED = "FAILED"
    EXPIRED = "EXPIRED"


class Decision(str, Enum):
    LIVE = "LIVE"
    NOT_LIVE = "NOT_LIVE"
    RECHALLENGE = "RECHALLENGE"


class GateFailure(str, Enum):
    NONE = "NONE"
    NONCE_INVALID = "NONCE_INVALID"
    NONCE_EXPIRED = "NONCE_EXPIRED"
    NONCE_REUSED = "NONCE_REUSED"
    CONTRACT_INVALID = "CONTRACT_INVALID"
    TIMING_IMPLAUSIBLE = "TIMING_IMPLAUSIBLE"
    QUALITY_FAILED = "QUALITY_FAILED"
    CHALLENGE_MISMATCH = "CHALLENGE_MISMATCH"


@dataclass
class ChallengeSpec:
    """What the server generates and sends. Client displays flashes, streams landmarks.
    Client does NOT receive reaction bounds or the matching rule — server checks those."""
    session_id: str
    nonce: str
    window_ms: int
    # The unpredictable stimulus moments (relative to capture start). THE lock.
    flash_at_ms: list[int]
    lead_in_ms: int
    expires_at_ms: int

    def client_view(self) -> dict[str, Any]:
        """Only what the client needs to render. Reaction bounds stay server-side."""
        return {
            "session_id": self.session_id,
            "nonce": self.nonce,
            "window_ms": self.window_ms,
            "flash_at_ms": self.flash_at_ms,
            "lead_in_ms": self.lead_in_ms,
            "expires_at_ms": self.expires_at_ms,
        }


@dataclass
class SessionRecord:
    state: SessionState
    challenge: ChallengeSpec
    issued_at_ms: int
    retry_count: int = 0


@dataclass
class Landmark:
    x: float
    y: float
    z: float
    # Optional MediaPipe visibility/presence score, if the client forwards it.
    # Used by the face-completeness check as a direct occlusion signal. Older
    # clients that don't send it leave this None and the check is skipped.
    visibility: float | None = None


@dataclass
class Frame:
    frame_index: int
    timestamp_ms: int
    landmarks: list[Landmark]
    # ---- optional client-supplied occlusion signals (pixel-domain) ----
    # The server can't see pixels (thin-client sends only landmarks), so these
    # are the ONLY way to catch a hand-over-face that MediaPipe hallucinates a
    # clean mesh for. All optional; older clients omit them and the veto is
    # simply skipped (graceful degradation).
    no_face: bool = False                 # client's detector found NO face this frame
    occlusion_score: float | None = None  # client pixel check: 1.0 = fully visible, 0.0 = occluded


@dataclass
class ActiveLaneResult:
    """The fusion-ready output contract."""
    # ---- consumed by the active-only decision today ----
    active_decision: Decision
    gate_passed: bool                       # VETO channel (categorical)
    gate_failure_reason: GateFailure        # internal only — never sent to client
    challenge_satisfied: bool
    reactions_matched: int
    reactions_required: int
    response_latency_ms: int | None

    # ---- emit now, consumed by fusion later ----
    active_score: float                     # [0,1] the value fusion combines
    occluded_frame_ratio: float
    landmark_confidence_mean: float
    usable_frame_count: int
    fps_observed: float
    head_pose_ok: bool

    # ---- provenance (audit, not math) ----
    session_id: str
    nonce: str
    challenge_spec_issued: dict[str, Any]
    timestamp_ms: int

    # ---- new liveness signals (audit + score inputs); defaulted so they can
    #      trail the required provenance fields without breaking the dataclass ----
    planarity_flat_ratio: float = 0.0       # fraction of clean frames that looked planar
    latency_spread_ms: int | None = None    # reflex-latency spread across matched flashes
    replay_fingerprint_hit: bool = False    # same recording seen in a recent session
    face_incomplete_ratio: float = 0.0      # fraction of clean frames missing a key region
    bilateral_blink: bool = False           # whether bilateral (both-eyes) blink logic was used

    def client_response(self) -> dict[str, Any]:
        """What actually goes back to the client: the decision, nothing else.
        No scores, no thresholds, no gate_failure_reason (that would help attackers tune)."""
        return {"decision": self.active_decision.value}

    def audit_record(self) -> dict[str, Any]:
        """Full internal record for logs and threshold tuning."""
        d = asdict(self)
        d["active_decision"] = self.active_decision.value
        d["gate_failure_reason"] = self.gate_failure_reason.value
        return d
