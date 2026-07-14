"""
Focused tests for the two new toggleable checks:
  - ENABLE_BILATERAL_BLINK  : a wink (one eye) must NOT count as a blink
  - ENABLE_FACE_COMPLETENESS : a covered mouth / missing region must be rejected

Run: python -m tests.test_new_checks
"""
from __future__ import annotations
import random
from dataclasses import replace

import app.core.config as cfg
from app.core.models import Landmark


def _mutate_settings(**kw):
    cfg.settings = replace(cfg.settings, **kw)
    # reload modules that captured `settings` at import time
    import importlib
    import app.active_lane.verifier as v
    import app.active_lane.fsm as fsm
    import app.active_lane.quality as q
    import app.gateway.challenge as ch
    importlib.reload(fsm); importlib.reload(q); importlib.reload(v); importlib.reload(ch)
    return v, ch


def _base_face():
    rng = random.Random(1234)
    pts = []
    for _ in range(478):
        x = 0.5 + (rng.random() - 0.5) * 0.3
        y = 0.5 + (rng.random() - 0.5) * 0.4
        pts.append({"x": x, "y": y, "z": 0.0})
    # face anchors
    pts[1]  = {"x": 0.50, "y": 0.50, "z": 0.06}   # nose tip
    pts[2]  = {"x": 0.50, "y": 0.52, "z": 0.05}
    pts[98] = {"x": 0.47, "y": 0.55, "z": 0.03}
    pts[327]= {"x": 0.53, "y": 0.55, "z": 0.03}
    pts[10] = {"x": 0.50, "y": 0.30, "z": -0.02}
    pts[152]= {"x": 0.50, "y": 0.78, "z": -0.02}  # chin
    pts[234]= {"x": 0.34, "y": 0.50, "z": -0.04}
    pts[454]= {"x": 0.66, "y": 0.50, "z": -0.04}
    # mouth region (below eyes)
    pts[61] = {"x": 0.43, "y": 0.66, "z": 0.0}
    pts[291]= {"x": 0.57, "y": 0.66, "z": 0.0}
    pts[13] = {"x": 0.50, "y": 0.64, "z": 0.0}
    pts[14] = {"x": 0.50, "y": 0.68, "z": 0.0}
    return pts


def _set_one_eye(pts, eye_idx, cx, openness):
    p1, p2, p3, p4, p5, p6 = eye_idx
    hw = 0.03
    v = 0.009 * openness
    pts[p1] = {"x": cx - hw, "y": 0.45, "z": 0.0}
    pts[p4] = {"x": cx + hw, "y": 0.45, "z": 0.0}
    pts[p2] = {"x": cx - 0.01, "y": 0.45 - v, "z": 0.0}
    pts[p3] = {"x": cx + 0.01, "y": 0.45 - v, "z": 0.0}
    pts[p6] = {"x": cx - 0.01, "y": 0.45 + v, "z": 0.0}
    pts[p5] = {"x": cx + 0.01, "y": 0.45 + v, "z": 0.0}


def _collapse_mouth(pts):
    """Simulate a covered mouth: MediaPipe collapses the region toward a point."""
    for i in (61, 291, 13, 14):
        pts[i] = {"x": 0.50, "y": 0.66, "z": 0.0}   # all points on top of each other


def make_stream(window_ms, *, wink=False, both_blink_times=(), cover_mouth=False, fps=30):
    from app.active_lane.ear import LEFT_EYE, RIGHT_EYE
    frames = []
    idx = 0
    t = 0
    while t <= window_ms:
        pts = _base_face()
        left_open = right_open = 1.0
        for bt in both_blink_times:
            if abs(t - bt) <= 60:
                if wink:
                    left_open = 0.05          # only left eye closes (a wink)
                else:
                    left_open = right_open = 0.05
        _set_one_eye(pts, LEFT_EYE, 0.42, left_open)
        _set_one_eye(pts, RIGHT_EYE, 0.58, right_open)
        if cover_mouth:
            _collapse_mouth(pts)
        frames.append({"frame_index": idx, "timestamp_ms": t, "landmarks": pts})
        idx += 1
        t += int(1000 / fps) + random.randint(-3, 3)
    return {"frames": frames}


def _run(v, ch, stream, natural=True):
    from app.gateway.session_store import InMemorySessionStore
    from app.gateway.frame_contract import parse_and_validate_frames, check_temporal_plausibility
    store = InMemorySessionStore()
    spec = ch.issue_natural_challenge(store) if natural else ch.issue_challenge(store)
    frames = parse_and_validate_frames(stream)
    fps, _ = check_temporal_plausibility(frames, spec.window_ms)
    fn = v.verify_natural if natural else v.verify
    r = fn(frames, spec, fps_observed=fps, retry_count=0)
    return r


def main():
    blink_times = [1500, 3500, 5500, 7500]

    print("=== BILATERAL BLINK ===")
    # flag OFF: a wink still counts (original weakness)
    v, ch = _mutate_settings(ENABLE_BILATERAL_BLINK=False)
    r = _run(v, ch, make_stream(10000, wink=True, both_blink_times=blink_times))
    print(f"  wink, flag OFF -> {r.active_decision.value:<11} blinks={r.reactions_matched}  (weakness: wink accepted)")

    # flag ON: a wink no longer produces paired blinks -> too few -> not satisfied
    v, ch = _mutate_settings(ENABLE_BILATERAL_BLINK=True)
    r = _run(v, ch, make_stream(10000, wink=True, both_blink_times=blink_times))
    print(f"  wink, flag ON  -> {r.active_decision.value:<11} blinks={r.reactions_matched}  (fixed: wink rejected)")

    # flag ON, REAL both-eye blinks: should still pass
    r = _run(v, ch, make_stream(10000, wink=False, both_blink_times=blink_times))
    print(f"  real blinks ON -> {r.active_decision.value:<11} blinks={r.reactions_matched}  (real bilateral blink accepted)")

    print("\n=== FACE COMPLETENESS ===")
    v, ch = _mutate_settings(ENABLE_BILATERAL_BLINK=False, ENABLE_FACE_COMPLETENESS=False)
    r = _run(v, ch, make_stream(10000, both_blink_times=blink_times, cover_mouth=True))
    print(f"  covered mouth, flag OFF -> {r.active_decision.value:<11} incomplete={r.face_incomplete_ratio}  (weakness: accepted)")

    v, ch = _mutate_settings(ENABLE_FACE_COMPLETENESS=True)
    r = _run(v, ch, make_stream(10000, both_blink_times=blink_times, cover_mouth=True))
    print(f"  covered mouth, flag ON  -> {r.active_decision.value:<11} incomplete={r.face_incomplete_ratio}  (fixed: rejected)")

    r = _run(v, ch, make_stream(10000, both_blink_times=blink_times, cover_mouth=False))
    print(f"  full face, flag ON      -> {r.active_decision.value:<11} incomplete={r.face_incomplete_ratio}  (real full face accepted)")


if __name__ == "__main__":
    main()
