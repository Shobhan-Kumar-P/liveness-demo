"""
Quality + occlusion, DERIVED server-side.

MediaPipe FaceLandmarker's per-landmark visibility is unreliable (it hallucinates
occluded points), so we do NOT trust it. Instead we derive a per-frame confidence
from signals we can trust:
  - geometric plausibility of the eye region,
  - temporal stability (occluded points jitter/jump between frames),
  - head pose (extreme yaw/pitch self-occludes an eye).

confidence < CONF_MIN  => frame treated as occluded (dropped by the FSM).
"""
from __future__ import annotations
import math

from app.core.config import settings
from app.core.models import Frame, Landmark
from app.active_lane.ear import eye_points, LEFT_EYE, RIGHT_EYE


def _centroid(pts: list[Landmark]) -> tuple[float, float]:
    return (sum(p.x for p in pts) / len(pts), sum(p.y for p in pts) / len(pts))


def estimate_head_pose(landmarks: list[Landmark]) -> tuple[float, float, bool]:
    """Cheap yaw/pitch proxy from facial landmark geometry.
    Returns (yaw_proxy, pitch_proxy, ok). Not calibrated degrees — a relative gate."""
    nose = landmarks[1]
    left_face = landmarks[234]
    right_face = landmarks[454]
    top = landmarks[10]
    chin = landmarks[152]

    # yaw: nose horizontal offset relative to face-width midpoint
    mid_x = (left_face.x + right_face.x) / 2.0
    half_w = max(1e-6, abs(right_face.x - left_face.x) / 2.0)
    yaw = (nose.x - mid_x) / half_w

    # pitch: nose vertical offset relative to face-height midpoint
    mid_y = (top.y + chin.y) / 2.0
    half_h = max(1e-6, abs(chin.y - top.y) / 2.0)
    pitch = (nose.y - mid_y) / half_h

    ok = abs(yaw) <= settings.YAW_MAX and abs(pitch) <= settings.PITCH_MAX
    return yaw, pitch, ok


# Representative landmark indices per face region (MediaPipe 478-point mesh).
# A few points per region are enough to measure that the region is present and
# occupies a plausible span — we don't need the full contour.
_REGION_IDX = {
    "left_eye":  [33, 133, 159, 145],     # corners + upper/lower lid
    "right_eye": [362, 263, 386, 374],
    "nose":      [1, 2, 98, 327],          # tip + bridge + nostrils
    "mouth":     [61, 291, 13, 14],        # corners + upper/lower lip
    "jaw":       [234, 454, 152],          # left, right, chin
}


def _span(pts: list[Landmark]) -> float:
    """Normalized bounding-box span (width + height) of a set of points."""
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    return (max(xs) - min(xs)) + (max(ys) - min(ys))


def face_region_complete(landmarks: list[Landmark]) -> tuple[bool, str]:
    """Verify every key face region is PRESENT and plausibly positioned.

    The frame contract only guarantees 478 well-formed points exist — but
    MediaPipe hallucinates points for occluded regions, so "present" there does
    not mean "visible". This check adds structure:
      1. each region's landmarks occupy a non-collapsed span (a covered region
         tends to collapse toward a point), and
      2. the regions are arranged like a real face (mouth below the eyes, nose
         horizontally between the eyes), and
      3. inter-region PROPORTIONS are face-like (eye separation, eye->mouth
         distance relative to face width) — a hand displacing or flattening a
         region distorts these even when its raw span is nonzero, and
      4. per-landmark visibility/presence, IF the client forwarded it, must be
         high across the sampled regions.
    A hand over part of the face fails one of these even though 478 points were
    returned. Returns (ok, reason)."""
    face_w = max(1e-6, abs(landmarks[454].x - landmarks[234].x))
    face_h = max(1e-6, abs(landmarks[152].y - landmarks[10].y))
    min_span = settings.FACE_REGION_MIN_SPAN * face_w * 2.0  # span is w+h, scale a bit

    # (1) each region must occupy a plausible span
    for name, idxs in _REGION_IDX.items():
        pts = [landmarks[i] for i in idxs]
        if _span(pts) < min_span:
            return False, f"region '{name}' collapsed/occluded"

    # (2) arrangement sanity: mouth clearly below eye line
    eye_y = (landmarks[159].y + landmarks[386].y) / 2.0     # upper lids
    mouth_y = (landmarks[13].y + landmarks[14].y) / 2.0     # lips
    if (mouth_y - eye_y) < settings.FACE_MOUTH_BELOW_EYES_MIN:
        return False, "mouth not plausibly below eyes"

    # (3) nose horizontally between the eyes (guards a swapped/occluded region)
    lx, rx = landmarks[33].x, landmarks[263].x
    nose_x = landmarks[1].x
    lo, hi = (lx, rx) if lx <= rx else (rx, lx)
    if not (lo - 0.10 <= nose_x <= hi + 0.10):
        return False, "nose not between eyes"

    # (4) inter-region proportions relative to face width. OFF by default: these
    #     bounds need calibration against real captures, and an over-tight bound
    #     false-rejects live faces. Enable via ENABLE_FACE_PROPORTIONS once tuned.
    if settings.ENABLE_FACE_PROPORTIONS:
        eye_sep = abs(landmarks[263].x - landmarks[33].x)       # outer-eye separation
        if not (settings.FACE_EYE_SEP_MIN * face_w <= eye_sep <= settings.FACE_EYE_SEP_MAX * face_w):
            return False, "eye separation implausible"
        eye_to_mouth = abs(mouth_y - eye_y)
        if not (settings.FACE_EYE_MOUTH_MIN * face_h <= eye_to_mouth <= settings.FACE_EYE_MOUTH_MAX * face_h):
            return False, "eye-to-mouth distance implausible"

    # (5) per-landmark visibility, IF present. MediaPipe FaceLandmarker can emit a
    #     visibility/presence score per point; if the client forwards it (via the
    #     Landmark.visibility field), require the sampled region points to be
    #     confidently visible. Absent => skipped (older clients).
    vis_vals = []
    for idxs in _REGION_IDX.values():
        for i in idxs:
            v = getattr(landmarks[i], "visibility", None)
            if v is not None:
                vis_vals.append(v)
    if vis_vals:
        mean_vis = sum(vis_vals) / len(vis_vals)
        if mean_vis < settings.FACE_MIN_VISIBILITY:
            return False, f"landmark visibility low ({mean_vis:.2f})"

    return True, ""


def _geometric_plausibility(landmarks: list[Landmark]) -> float:
    """1.0 if the eye region has sane geometry, lower if collapsed/contorted
    (a common occlusion signature). Uses eye width vs face width ratio."""
    left_w = abs(landmarks[133].x - landmarks[33].x)
    right_w = abs(landmarks[263].x - landmarks[362].x)
    face_w = max(1e-6, abs(landmarks[454].x - landmarks[234].x))
    ratio = (left_w + right_w) / (2.0 * face_w)
    # a healthy eye width is a modest fraction of face width; near-zero => collapsed
    if ratio < 0.05:
        return 0.0
    if ratio < 0.10:
        return 0.5
    return 1.0


def planarity_residual(landmarks: list[Landmark]) -> float:
    """Fit a best-fit plane to the (x, y, z) landmark cloud and return the RMS
    residual, normalized by the face's xy-extent so it's scale-invariant.

    A flat presentation (screen / printed photo) collapses toward a plane, so its
    residual is near zero. A real 3D face has nose/brow/cheek relief, giving a
    larger residual. This is a WEAK, easily-noisy signal (MediaPipe's z is
    relative and imperfect), so callers use it only to erode the score or flip
    a borderline verdict — never as a standalone gate.

    Plane fit: least-squares z = a*x + b*y + c (closed form via normal equations),
    which is robust for a roughly frontal face and needs no external deps.
    """
    n = len(landmarks)
    if n < 4:
        return 0.0

    # accumulate normal-equation sums for z ~ a*x + b*y + c
    sx = sy = sz = sxx = syy = sxy = sxz = syz = 0.0
    xs = []
    ys = []
    for lm in landmarks:
        x, y, z = lm.x, lm.y, lm.z
        xs.append(x)
        ys.append(y)
        sx += x; sy += y; sz += z
        sxx += x * x; syy += y * y; sxy += x * y
        sxz += x * z; syz += y * z

    # 3x3 symmetric system  M * [a, b, c]^T = v
    m = [
        [sxx, sxy, sx],
        [sxy, syy, sy],
        [sx,  sy,  float(n)],
    ]
    v = [sxz, syz, sz]

    coeffs = _solve3(m, v)
    if coeffs is None:
        # degenerate geometry (all points collinear in xy) — treat as flat
        return 0.0
    a, b, c = coeffs

    # RMS residual of z against the fitted plane
    ss = 0.0
    for lm in landmarks:
        pred = a * lm.x + b * lm.y + c
        d = lm.z - pred
        ss += d * d
    rms = math.sqrt(ss / n)

    # normalize by face xy-extent so the residual is scale-free
    extent = max(1e-6, (max(xs) - min(xs)) + (max(ys) - min(ys)))
    return rms / extent


def _solve3(m: list[list[float]], v: list[float]) -> tuple[float, float, float] | None:
    """Solve a 3x3 linear system by Cramer's rule. Returns None if singular."""
    def det3(a):
        return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))

    d = det3(m)
    if abs(d) < 1e-12:
        return None

    def replace_col(mat, col, vec):
        return [[vec[r] if ci == col else mat[r][ci] for ci in range(3)] for r in range(3)]

    a = det3(replace_col(m, 0, v)) / d
    b = det3(replace_col(m, 1, v)) / d
    c = det3(replace_col(m, 2, v)) / d
    return a, b, c


def per_frame_confidence(
    frame: Frame, prev_eye_pts: list[Landmark] | None
) -> tuple[float, list[Landmark]]:
    """Derive a [0,1] confidence for this frame. Also returns current eye points
    so the caller can pass them as prev on the next frame (temporal stability)."""
    lms = frame.landmarks
    ep = eye_points(lms)

    geom = _geometric_plausibility(lms)
    _, _, pose_ok = estimate_head_pose(lms)
    pose_factor = 1.0 if pose_ok else 0.3

    # face-completeness folded into occlusion: if a key region (eyes/nose/mouth/
    # jaw) is collapsed or implausibly arranged this frame — e.g. a hand over
    # part of the face — treat the frame as occluded by zeroing its confidence.
    # Off unless the flag is set, so it can't change baseline behaviour.
    region_factor = 1.0
    if settings.ENABLE_FACE_COMPLETENESS:
        ok, _reason = face_region_complete(lms)
        if not ok:
            region_factor = 0.0

    # temporal stability: mean movement of eye points vs previous frame
    stability = 1.0
    if prev_eye_pts is not None and len(prev_eye_pts) == len(ep):
        moves = [math.hypot(a.x - b.x, a.y - b.y) for a, b in zip(ep, prev_eye_pts)]
        mean_move = sum(moves) / len(moves)
        if mean_move > settings.JITTER_MAX:
            # scale down toward 0 as jitter exceeds the cap
            stability = max(0.0, 1.0 - (mean_move - settings.JITTER_MAX) / settings.JITTER_MAX)

    confidence = geom * pose_factor * stability * region_factor
    return confidence, ep
