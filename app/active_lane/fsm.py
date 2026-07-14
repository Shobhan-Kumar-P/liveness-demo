"""
Blink FSM.

Per-frame state machine: OPEN -> CLOSING -> CLOSED -> OPENING -> OPEN.
Each completed, physiologically-plausible cycle emits a blink event with the
timestamp it completed (used later for reaction-window matching).

Two design decisions are wired in here:
  - Occlusion branch: confidence < CONF_MIN => drop the frame and reset to OPEN,
    so an occlusion-driven EAR dip can NEVER be tallied as a blink.
  - Adaptive thresholds: close/open thresholds are fractions of the user's own
    open-eye baseline (computed from the gated lead-in frames).
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum

from app.core.config import settings


class BlinkState(str, Enum):
    OPEN = "OPEN"
    CLOSING = "CLOSING"
    CLOSED = "CLOSED"
    OPENING = "OPENING"


@dataclass
class BlinkEvent:
    completed_at_ms: int
    closed_duration_ms: int


class BlinkFSM:
    def __init__(self, baseline_ear: float):
        self.close_thresh = baseline_ear * settings.EAR_CLOSE_FRACTION
        self.open_thresh = baseline_ear * settings.EAR_OPEN_FRACTION
        self.state = BlinkState.OPEN
        self.closed_start_ms: int | None = None
        self.occluded_frames = 0
        self.total_frames = 0
        # consecutive occluded frames seen since the last clean frame; lets a
        # single spurious dropout be tolerated mid-blink instead of resetting.
        self._occl_run = 0

    def step(self, ear: float, confidence: float, t_ms: int) -> BlinkEvent | None:
        self.total_frames += 1

        # --- occlusion branch: an occluded frame is NOT a valid observation ---
        if confidence < settings.CONF_MIN:
            self.occluded_frames += 1
            self._occl_run += 1
            # Tolerate a short occlusion run mid-blink: hold state, don't tally
            # the frame as evidence and don't reset. Only a run LONGER than the
            # tolerance forces a reset to OPEN (a real loss of the eye region).
            if self._occl_run > settings.OCCLUSION_TOLERANCE_FRAMES:
                self.state = BlinkState.OPEN
                self.closed_start_ms = None
            return None

        # clean frame — clear the occlusion run counter
        self._occl_run = 0

        if self.state == BlinkState.OPEN:
            if ear < self.close_thresh:
                self.state = BlinkState.CLOSING
                self.closed_start_ms = t_ms

        elif self.state == BlinkState.CLOSING:
            if ear < self.close_thresh:
                self.state = BlinkState.CLOSED
            else:
                self.state = BlinkState.OPEN
                self.closed_start_ms = None

        elif self.state == BlinkState.CLOSED:
            if ear > self.open_thresh:
                self.state = BlinkState.OPENING

        elif self.state == BlinkState.OPENING:
            if ear > self.open_thresh:
                self.state = BlinkState.OPEN
                dur = t_ms - (self.closed_start_ms or t_ms)
                self.closed_start_ms = None
                if settings.MIN_CLOSED_MS <= dur <= settings.MAX_CLOSED_MS:
                    return BlinkEvent(completed_at_ms=t_ms, closed_duration_ms=dur)
        return None

    def occluded_ratio(self) -> float:
        return self.occluded_frames / max(1, self.total_frames)


class _SingleEyeFSM:
    """A minimal blink FSM for ONE eye. No occlusion handling here — the outer
    BilateralBlinkFSM owns occlusion (it's a whole-face signal, not per-eye).
    Emits the completion timestamp of each physiologically-plausible blink."""

    def __init__(self, baseline_ear: float):
        self.close_thresh = baseline_ear * settings.EAR_CLOSE_FRACTION
        self.open_thresh = baseline_ear * settings.EAR_OPEN_FRACTION
        self.state = BlinkState.OPEN
        self.closed_start_ms: int | None = None

    def step(self, ear: float, t_ms: int) -> int | None:
        if self.state == BlinkState.OPEN:
            if ear < self.close_thresh:
                self.state = BlinkState.CLOSING
                self.closed_start_ms = t_ms
        elif self.state == BlinkState.CLOSING:
            self.state = BlinkState.CLOSED if ear < self.close_thresh else BlinkState.OPEN
            if self.state == BlinkState.OPEN:
                self.closed_start_ms = None
        elif self.state == BlinkState.CLOSED:
            if ear > self.open_thresh:
                self.state = BlinkState.OPENING
        elif self.state == BlinkState.OPENING:
            if ear > self.open_thresh:
                self.state = BlinkState.OPEN
                dur = t_ms - (self.closed_start_ms or t_ms)
                self.closed_start_ms = None
                if settings.MIN_CLOSED_MS <= dur <= settings.MAX_CLOSED_MS:
                    return t_ms   # completion timestamp
        return None


class BilateralBlinkFSM:
    """Runs one FSM per eye and only emits a blink when BOTH eyes complete a
    blink within BILATERAL_SYNC_MS of each other — i.e. a genuine symmetric
    blink. A wink (one eye only) never produces a paired completion, so it's
    rejected. Occlusion is still handled here (whole-face signal): an occluded
    frame is dropped for both eyes and resets both, same as the mono FSM.

    Drop-in shape-compatible with BlinkFSM: same step() signature and
    occluded_ratio(), so the verifier can swap based on the feature flag."""

    def __init__(self, baseline_left: float, baseline_right: float):
        self.left = _SingleEyeFSM(baseline_left)
        self.right = _SingleEyeFSM(baseline_right)
        self.state = BlinkState.OPEN          # kept for interface parity
        self.occluded_frames = 0
        self.total_frames = 0
        self._occl_run = 0
        # last unpaired completion per eye, awaiting the other eye
        self._pending_left: int | None = None
        self._pending_right: int | None = None

    def step_bilateral(self, ear_left: float, ear_right: float,
                       confidence: float, t_ms: int) -> BlinkEvent | None:
        self.total_frames += 1

        if confidence < settings.CONF_MIN:
            self.occluded_frames += 1
            self._occl_run += 1
            if self._occl_run > settings.OCCLUSION_TOLERANCE_FRAMES:
                # reset both eyes on a real occlusion run
                self.left.state = BlinkState.OPEN
                self.right.state = BlinkState.OPEN
                self.left.closed_start_ms = None
                self.right.closed_start_ms = None
                self._pending_left = None
                self._pending_right = None
            return None
        self._occl_run = 0

        lc = self.left.step(ear_left, t_ms)
        rc = self.right.step(ear_right, t_ms)
        if lc is not None:
            self._pending_left = lc
        if rc is not None:
            self._pending_right = rc

        # if both eyes have a recent completion within the sync window => a real,
        # symmetric blink. Emit once and clear both pendings.
        if self._pending_left is not None and self._pending_right is not None:
            if abs(self._pending_left - self._pending_right) <= settings.BILATERAL_SYNC_MS:
                completed = max(self._pending_left, self._pending_right)
                self._pending_left = None
                self._pending_right = None
                return BlinkEvent(completed_at_ms=completed, closed_duration_ms=0)

        # expire a stale pending: if one eye completed but the other hasn't within
        # the sync window, it was a wink — drop it so it can't pair later.
        for attr in ("_pending_left", "_pending_right"):
            val = getattr(self, attr)
            if val is not None and (t_ms - val) > settings.BILATERAL_SYNC_MS:
                setattr(self, attr, None)
        return None

    def occluded_ratio(self) -> float:
        return self.occluded_frames / max(1, self.total_frames)
