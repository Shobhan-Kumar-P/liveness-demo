"""
Occlusion veto (pixel-domain, client-sourced).

WHY THIS EXISTS
---------------
The server is thin-client: it receives only 478 landmarks, never pixels. When a
user covers their face, MediaPipe frequently HALLUCINATES a clean, confident,
complete mesh — so every landmark-domain check (EAR, occlusion-from-geometry,
face-completeness) sees "a perfect face" and passes. This was proven with a real
capture: occluded_frame_ratio=0.000, landmark_confidence_mean=1.000 with the face
fully covered.

No landmark-only check can fix that — the "this is occluded" signal exists only in
the pixels, which live at the CLIENT. So the client computes a lightweight
per-frame occlusion signal and forwards it; this module turns that signal into a
veto. It is deliberately simple and OPTIONAL: clients that send nothing degrade
gracefully (no veto), clients that send either signal get protection.

TWO SIGNALS (either or both may be present per frame):
  - no_face:          the client's face detector found NO face this frame. With
                      MediaPipe's detection confidence raised, a covered face
                      produces many such frames. This is the strongest signal.
  - occlusion_score:  a 0..1 pixel-domain score from the client (1.0 = clearly a
                      visible face, 0.0 = occluded / not a face). Even a crude
                      score (skin-ratio, detector confidence, a tiny CNN) works.

The gate fails the capture when too high a fraction of frames are no-face, or the
mean occlusion score is too low. A failed gate is categorical (NOT_LIVE via
fuse()); the caller may instead map it to RECHALLENGE while retries remain.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.core.config import settings
from app.core.models import Frame


@dataclass
class OcclusionVerdict:
    ok: bool
    reason: str
    no_face_ratio: float
    mean_occlusion_score: float | None
    signal_present: bool          # did the client send ANY occlusion signal?


def evaluate_occlusion(frames: list[Frame]) -> OcclusionVerdict:
    """Fold the client's per-frame occlusion signals into a single verdict.

    Returns ok=True (pass) when signals are absent (graceful degradation) or when
    they indicate a visible face throughout. Returns ok=False when the client
    reported enough no-face frames or a low enough mean occlusion score."""
    if not settings.ENABLE_OCCLUSION_GATE or not frames:
        return OcclusionVerdict(True, "gate disabled", 0.0, None, False)

    n = len(frames)
    no_face_count = sum(1 for f in frames if f.no_face)
    no_face_ratio = no_face_count / n

    scores = [f.occlusion_score for f in frames if f.occlusion_score is not None]
    mean_score = (sum(scores) / len(scores)) if scores else None

    signal_present = (no_face_count > 0) or (len(scores) > 0)
    if not signal_present:
        # client sent neither signal — we have nothing to judge, so don't veto.
        # (This is the safe default; the landmark lane still runs as before.)
        return OcclusionVerdict(True, "no client occlusion signal", 0.0, None, False)

    # (1) too many no-face frames => the client's detector kept losing the face
    if no_face_ratio > settings.OCCLUSION_NO_FACE_RATIO_MAX:
        return OcclusionVerdict(
            False, f"no-face frames {no_face_ratio:.2f} exceed limit",
            round(no_face_ratio, 3), mean_score, True,
        )

    # (2) mean pixel-domain occlusion score too low => face not clearly visible
    if mean_score is not None and mean_score < settings.OCCLUSION_SCORE_MIN:
        return OcclusionVerdict(
            False, f"mean occlusion score {mean_score:.2f} below min",
            round(no_face_ratio, 3), round(mean_score, 3), True,
        )

    return OcclusionVerdict(
        True, "face visible", round(no_face_ratio, 3),
        round(mean_score, 3) if mean_score is not None else None, True,
    )
