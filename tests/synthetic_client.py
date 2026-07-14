"""
Synthetic test harness — proves the pipeline without a camera.

Generates a fake 478-landmark stream where the eyes are open by default and
"blink" (EAR drops) at chosen moments. Used to test:
  - a genuine live user reacting to the flashes  -> LIVE
  - a replay video blinking at fixed wrong times  -> RECHALLENGE/NOT_LIVE
  - a blink-burst attacker                        -> RECHALLENGE/NOT_LIVE

Run: python -m tests.synthetic_client
"""
from __future__ import annotations
import random

from app.core.config import settings
from app.gateway.session_store import InMemorySessionStore
from app.gateway.challenge import issue_challenge
from app.gateway.frame_contract import parse_and_validate_frames, check_temporal_plausibility
from app.active_lane.verifier import verify
from app.active_lane.ear import LEFT_EYE, RIGHT_EYE

# A neutral face template: 478 points spread so pose/geometry checks pass.
#
# `flat=True` produces an all-z=0 planar cloud (a screen/photo spoof). `flat=False`
# gives the cloud realistic depth relief — the nose protrudes, cheeks/brow recede
# — so the planarity check reads it as a genuine 3D face. We derive z from a
# simple radial bump around the nose so no per-point hand-tuning is needed.
def _base_face(flat: bool = False) -> list[dict]:
    import math as _m
    pts = []
    rng = random.Random(1234)  # deterministic relief; not the blink noise
    for i in range(478):
        # spread filler points around the face region deterministically
        x = 0.5 + (rng.random() - 0.5) * 0.3
        y = 0.5 + (rng.random() - 0.5) * 0.4
        z = 0.0 if flat else _relief(x, y)
        pts.append({"x": x, "y": y, "z": z})
    # anchors used by head-pose/geometry (indices 1,10,152,234,454)
    pts[1] = {"x": 0.50, "y": 0.50, "z": 0.0 if flat else 0.06}    # nose (protrudes)
    pts[10] = {"x": 0.50, "y": 0.30, "z": 0.0 if flat else -0.02}  # top (recedes)
    pts[152] = {"x": 0.50, "y": 0.75, "z": 0.0 if flat else -0.02} # chin
    pts[234] = {"x": 0.35, "y": 0.50, "z": 0.0 if flat else -0.04} # left face (recedes)
    pts[454] = {"x": 0.65, "y": 0.50, "z": 0.0 if flat else -0.04} # right face
    # face-region anchors so ENABLE_FACE_COMPLETENESS sees a well-formed face
    # (real MediaPipe always populates these; the filler above does not).
    pts[2]   = {"x": 0.50, "y": 0.52, "z": 0.05}   # nose bridge
    pts[98]  = {"x": 0.47, "y": 0.55, "z": 0.03}   # left nostril
    pts[327] = {"x": 0.53, "y": 0.55, "z": 0.03}   # right nostril
    pts[61]  = {"x": 0.43, "y": 0.64, "z": 0.0}    # mouth left corner
    pts[291] = {"x": 0.57, "y": 0.64, "z": 0.0}    # mouth right corner
    pts[13]  = {"x": 0.50, "y": 0.62, "z": 0.0}    # upper lip
    pts[14]  = {"x": 0.50, "y": 0.66, "z": 0.0}    # lower lip
    return pts


def _relief(x: float, y: float) -> float:
    """Radial depth bump centered on the nose: near the center z is positive
    (protrudes), falling off toward the edges. Gives a non-planar cloud."""
    import math as _m
    d2 = (x - 0.5) ** 2 + (y - 0.5) ** 2
    return 0.06 * _m.exp(-d2 / 0.02) - 0.02


def _set_eye(pts: list[dict], open_amount: float) -> None:
    """open_amount in [0,1]; 1 = fully open, 0 = closed. Sets EAR accordingly."""
    for eye, cx in ((LEFT_EYE, 0.42), (RIGHT_EYE, 0.58)):
        p1, p2, p3, p4, p5, p6 = eye
        half_w = 0.03
        # vertical opening scales EAR; 0.009 gives open-eye EAR ~0.30 (realistic)
        v = 0.009 * open_amount
        pts[p1] = {"x": cx - half_w, "y": 0.45, "z": 0.0}
        pts[p4] = {"x": cx + half_w, "y": 0.45, "z": 0.0}
        pts[p2] = {"x": cx - 0.01, "y": 0.45 - v, "z": 0.0}
        pts[p3] = {"x": cx + 0.01, "y": 0.45 - v, "z": 0.0}
        pts[p6] = {"x": cx - 0.01, "y": 0.45 + v, "z": 0.0}
        pts[p5] = {"x": cx + 0.01, "y": 0.45 + v, "z": 0.0}


def make_stream(blink_times_ms: list[int], window_ms: int, fps: int = 30,
                flat: bool = False) -> dict:
    """Build a frame payload. Eyes open except a short dip around each blink time.
    flat=True simulates a flat screen/photo spoof (planar landmark cloud)."""
    frames = []
    step = int(1000 / fps)
    idx = 0
    t = 0
    while t <= window_ms:
        pts = _base_face(flat=flat)
        # open by default; close if within ~120ms of a blink center
        openness = 1.0
        for bt in blink_times_ms:
            if abs(t - bt) <= 60:
                openness = 0.05
        _set_eye(pts, openness)
        frames.append({"frame_index": idx, "timestamp_ms": t, "landmarks": pts})
        idx += 1
        # realistic camera jitter: real cameras don't emit perfectly uniform gaps
        t += step + random.randint(-3, 3)
    return {"frames": frames}


def run_case(name: str, blink_times_fn, store, spec, flat: bool = False):
    """blink_times_fn(spec) -> list of blink centers in ms."""
    blink_times = blink_times_fn(spec)
    payload = make_stream(blink_times, spec.window_ms, flat=flat)
    frames = parse_and_validate_frames(payload)
    fps, _ = check_temporal_plausibility(frames, spec.window_ms)
    result = verify(frames, spec, fps_observed=fps, retry_count=0)
    print(f"  {name:<30} -> {result.active_decision.value:<12} "
          f"(matched {result.reactions_matched}/{result.reactions_required}, "
          f"score {result.active_score}, flat {result.planarity_flat_ratio}, "
          f"lat_spread {result.latency_spread_ms})")
    return result


def main():
    store = InMemorySessionStore()

    print("Flash-based reaction liveness — synthetic cases\n")

    # Case 1: genuine live user — blinks ~350ms after each flash (human reaction)
    spec1 = issue_challenge(store)
    print(f"Challenge: flashes at {spec1.flash_at_ms} ms, window {spec1.window_ms} ms")
    run_case("live user (reacts to flash)",
             lambda s: [f + 350 for f in s.flash_at_ms], store, spec1)

    # Case 2: replay video — blinks at fixed times unrelated to THIS flash pattern
    spec2 = issue_challenge(store)
    run_case("replay (fixed wrong times)",
             lambda s: [800, 2000], store, spec2)

    # Case 3: blink-burst attacker — blinks constantly, hoping to hit windows
    spec3 = issue_challenge(store)
    run_case("blink-burst attacker",
             lambda s: list(range(500, s.window_ms, 400)), store, spec3)

    # Case 4: anticipates the flash — blinks BEFORE it (a replay guessing the
    # cue). Completion lands before the reaction floor, so it must NOT match.
    spec4 = issue_challenge(store)
    run_case("anticipates flash (pre-empts cue)",
             lambda s: [f - 250 for f in s.flash_at_ms], store, spec4)

    # Case 5: FLAT spoof — a live-looking, correctly-reacting blink stream, but
    # the landmark cloud is planar (screen/photo). Planarity veto should catch it.
    spec5 = issue_challenge(store)
    run_case("flat spoof (reacts, but planar)",
             lambda s: [f + 350 for f in s.flash_at_ms], store, spec5, flat=True)

    # Case 6: inconsistent latency — blinks land in-window but with wildly
    # different per-flash latencies (two independent coincidental blinks, not one
    # reflex). Latency-consistency check should reject when >=2 flashes matched.
    spec6 = issue_challenge(store)
    def _jittered(s):
        # first flash reacted fast, second slow — spread far beyond the cap
        outs = []
        for i, f in enumerate(s.flash_at_ms):
            outs.append(f + (200 if i % 2 == 0 else 760))
        return outs
    run_case("inconsistent latency (scattered)", _jittered, store, spec6)

    print("\nExpected: live -> LIVE; all others -> RECHALLENGE (retry 0) / NOT_LIVE.")
    print("Demonstrates: replay lock (reaction windows), latency-consistency,")
    print("planarity veto (flat spoof), and burst defense.")


if __name__ == "__main__":
    main()
