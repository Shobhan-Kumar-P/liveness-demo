"""
Frame-contract validation + temporal plausibility (anti-injection).

The trust boundary: everything from the client is untrusted. We enforce the
478-landmark schema strictly and reject captures whose timing couldn't come from
a real camera (a tell of virtual-camera / API injection). Malformed => reject,
never repair.
"""
from __future__ import annotations
from typing import Any

from app.core.config import settings
from app.core.models import Frame, Landmark, GateFailure


class ContractError(Exception):
    def __init__(self, reason: GateFailure, detail: str):
        self.reason = reason
        self.detail = detail
        super().__init__(detail)


def parse_and_validate_frames(payload: dict[str, Any]) -> list[Frame]:
    """Parse the raw JSON payload into Frame objects, enforcing the schema.
    Raises ContractError(CONTRACT_INVALID) on any structural violation."""
    raw_frames = payload.get("frames")
    if not isinstance(raw_frames, list) or not raw_frames:
        raise ContractError(GateFailure.CONTRACT_INVALID, "frames missing or empty")

    frames: list[Frame] = []
    for i, rf in enumerate(raw_frames):
        if not isinstance(rf, dict):
            raise ContractError(GateFailure.CONTRACT_INVALID, f"frame {i} not an object")
        idx = rf.get("frame_index")
        ts = rf.get("timestamp_ms")
        lms = rf.get("landmarks")
        # optional per-frame face count reported by the client's detector.
        # If present, enforce exactly one face — >1 is a contract violation
        # (multiple faces in frame = ambiguous / possible presentation attack).
        face_count = rf.get("face_count")
        if face_count is not None:
            if not isinstance(face_count, int) or face_count < 1:
                raise ContractError(GateFailure.CONTRACT_INVALID, f"frame {i} bad face_count")
            if face_count > 1:
                raise ContractError(GateFailure.QUALITY_FAILED,
                                    f"frame {i}: {face_count} faces (exactly one required)")
        if not isinstance(idx, int) or not isinstance(ts, (int, float)):
            raise ContractError(GateFailure.CONTRACT_INVALID, f"frame {i} bad index/timestamp")
        if not isinstance(lms, list) or len(lms) != settings.EXPECTED_LANDMARKS:
            raise ContractError(
                GateFailure.CONTRACT_INVALID,
                f"frame {i} expected {settings.EXPECTED_LANDMARKS} landmarks, got "
                f"{len(lms) if isinstance(lms, list) else 'n/a'}",
            )
        parsed: list[Landmark] = []
        for lm in lms:
            try:
                x, y, z = float(lm["x"]), float(lm["y"]), float(lm["z"])
            except (KeyError, TypeError, ValueError):
                raise ContractError(GateFailure.CONTRACT_INVALID, f"frame {i} bad landmark")
            if not (settings.COORD_MIN <= x <= settings.COORD_MAX and
                    settings.COORD_MIN <= y <= settings.COORD_MAX):
                raise ContractError(GateFailure.CONTRACT_INVALID, f"frame {i} coord out of range")
            # optional visibility/presence score (MediaPipe can emit it)
            vis = None
            if isinstance(lm, dict) and "visibility" in lm:
                try:
                    vis = float(lm["visibility"])
                except (TypeError, ValueError):
                    vis = None
            parsed.append(Landmark(x, y, z, visibility=vis))
        # optional pixel-domain occlusion signals from the client
        no_face = bool(rf.get("no_face", False))
        occ_score = rf.get("occlusion_score")
        if occ_score is not None:
            try:
                occ_score = float(occ_score)
            except (TypeError, ValueError):
                occ_score = None
        frames.append(Frame(frame_index=int(idx), timestamp_ms=int(ts), landmarks=parsed,
                            no_face=no_face, occlusion_score=occ_score))

    return frames


def check_temporal_plausibility(frames: list[Frame], window_ms: int) -> tuple[float, int]:
    """Verify the capture timing looks like a real camera. Returns (fps_observed,
    duration_ms). Raises ContractError(TIMING_IMPLAUSIBLE) on injection tells."""
    if len(frames) < 2:
        raise ContractError(GateFailure.TIMING_IMPLAUSIBLE, "too few frames")

    # monotonic, strictly increasing timestamps and frame indices
    for a, b in zip(frames, frames[1:]):
        if b.timestamp_ms <= a.timestamp_ms:
            raise ContractError(GateFailure.TIMING_IMPLAUSIBLE, "non-monotonic timestamps")
        if b.frame_index <= a.frame_index:
            raise ContractError(GateFailure.TIMING_IMPLAUSIBLE, "non-monotonic frame index")

    duration = frames[-1].timestamp_ms - frames[0].timestamp_ms
    if duration <= 0:
        raise ContractError(GateFailure.TIMING_IMPLAUSIBLE, "zero duration")

    fps = (len(frames) - 1) / (duration / 1000.0)
    if not (settings.FPS_MIN <= fps <= settings.FPS_MAX):
        raise ContractError(GateFailure.TIMING_IMPLAUSIBLE, f"implausible fps {fps:.1f}")

    # duration must be broadly consistent with the issued window (not absurdly longer)
    if duration > window_ms * 1.5:
        raise ContractError(GateFailure.TIMING_IMPLAUSIBLE, "duration exceeds window")

    gaps = [b.timestamp_ms - a.timestamp_ms for a, b in zip(frames, frames[1:])]

    # Baseline check (always on, original behavior): perfectly uniform gaps are a
    # synthetic tell. Trivially defeated by jitter, but harmless and never rejects
    # a real capture.
    if len(gaps) >= 10 and len(set(gaps)) == 1:
        raise ContractError(GateFailure.TIMING_IMPLAUSIBLE, "perfectly uniform frame timing")

    # Stronger gap-DISTRIBUTION check, OFF by default. Looks at the shape of the
    # gap distribution (CoV band + sub-sensor-floor cluster) to catch jittered
    # injection. Enable once you've confirmed your real device's gap CoV via logs
    # — a low-jitter camera could otherwise trip GAP_COV_MIN.
    if settings.ENABLE_GAP_DISTRIBUTION and len(gaps) >= 10:
        mean_gap = sum(gaps) / len(gaps)
        if mean_gap <= 0:
            raise ContractError(GateFailure.TIMING_IMPLAUSIBLE, "non-positive mean gap")
        var = sum((g - mean_gap) ** 2 for g in gaps) / len(gaps)
        std = var ** 0.5
        cov = std / mean_gap  # coefficient of variation: jitter relative to period

        if cov < settings.GAP_COV_MIN:
            raise ContractError(GateFailure.TIMING_IMPLAUSIBLE,
                                f"gap timing too regular (cov={cov:.4f})")
        if cov > settings.GAP_COV_MAX:
            raise ContractError(GateFailure.TIMING_IMPLAUSIBLE,
                                f"gap timing too erratic (cov={cov:.4f})")
        tight = sum(1 for g in gaps if g < settings.GAP_MIN_MS)
        if tight > 0:
            raise ContractError(GateFailure.TIMING_IMPLAUSIBLE,
                                f"{tight} inter-frame gaps below sensor floor")

    return fps, duration
