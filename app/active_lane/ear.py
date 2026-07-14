"""
Eye Aspect Ratio (EAR) computation.

EAR = (vertical eye openings) / (horizontal eye width). A 2D ratio, so x,y suffice.
Landmark indices below are MediaPipe FaceLandmarker (478-point) eye contour points.
EAR falls toward 0 as the eye closes.
"""
from __future__ import annotations
import math

from app.core.models import Landmark

# MediaPipe FaceLandmarker eye landmark indices (6-point EAR per eye).
# Horizontal corners + two vertical pairs, mirroring the classic dlib EAR formula.
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


def _dist(a: Landmark, b: Landmark) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _eye_ear(pts: list[Landmark]) -> float:
    # pts order: [p1 (corner), p2, p3, p4 (corner), p5, p6]
    p1, p2, p3, p4, p5, p6 = pts
    vertical = _dist(p2, p6) + _dist(p3, p5)
    horizontal = 2.0 * _dist(p1, p4)
    if horizontal <= 1e-9:
        return 0.0
    return vertical / horizontal


def compute_ear(landmarks: list[Landmark]) -> float:
    """Average EAR across both eyes for one frame."""
    left = _eye_ear([landmarks[i] for i in LEFT_EYE])
    right = _eye_ear([landmarks[i] for i in RIGHT_EYE])
    return (left + right) / 2.0


def compute_ear_per_eye(landmarks: list[Landmark]) -> tuple[float, float]:
    """EAR for the left and right eye separately (for bilateral-symmetry blink
    detection). Averaging the two — as compute_ear does — masks a wink; keeping
    them separate lets the caller require BOTH eyes to blink together."""
    left = _eye_ear([landmarks[i] for i in LEFT_EYE])
    right = _eye_ear([landmarks[i] for i in RIGHT_EYE])
    return left, right


def eye_points(landmarks: list[Landmark]) -> list[Landmark]:
    """The eye-region points, used by the quality module for stability/occlusion."""
    return [landmarks[i] for i in (LEFT_EYE + RIGHT_EYE)]
