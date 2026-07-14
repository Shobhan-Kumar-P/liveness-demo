"""
Active-lane verifier — orchestrates EAR + FSM + reaction matching (Option B).

Flow:
  1. Split frames into lead-in (pre first flash) and the rest.
  2. Calibrate the adaptive EAR baseline from the GATED lead-in frames only
     (frames that passed the occlusion/quality check) — with a sanity bound.
  3. Run the FSM over the capture, collecting blink events + occlusion ratio.
  4. Match blink events to flash reaction windows: each flash needs a blink that
     completes within [flash+REACTION_MIN, flash+REACTION_MAX], in order.
  5. Assemble the fusion-ready ActiveLaneResult (score separate from the gate).

Reaction-window matching is the replay lock: a pre-recorded video can't produce
human-latency reactions to flash moments it couldn't predict.
"""
from __future__ import annotations

from app.core.config import settings
from app.core.models import (
    Frame, ChallengeSpec, ActiveLaneResult, Decision, GateFailure,
)
from app.active_lane.ear import compute_ear, compute_ear_per_eye
from app.active_lane.quality import (
    per_frame_confidence, estimate_head_pose, planarity_residual,
    face_region_complete,
)
from app.active_lane.fsm import BlinkFSM, BilateralBlinkFSM, BlinkEvent
from app.gateway.session_store import now_ms


class QualityError(Exception):
    def __init__(self, reason: GateFailure, detail: str):
        self.reason = reason
        self.detail = detail
        super().__init__(detail)


def _calibrate_baseline(frames: list[Frame], lead_in_ms: int, capture_start: int) -> float:
    """Open-eye EAR baseline from the lead-in period. Reject absurd values
    (attacker-controlled or eyes-closed calibration)."""
    lead_ears: list[float] = []
    prev_ep = None
    for f in frames:
        rel = f.timestamp_ms - capture_start
        if rel > lead_in_ms:
            break
        conf, prev_ep = per_frame_confidence(f, prev_ep)
        if conf >= settings.CONF_MIN:
            lead_ears.append(compute_ear(f.landmarks))

    if len(lead_ears) < 3:
        raise QualityError(GateFailure.QUALITY_FAILED, "insufficient clean lead-in frames")

    # Robust open-eye baseline: take the MEDIAN of the top quartile of EAR values.
    # Rationale: the top quartile isolates the eyes-open frames even if a stray
    # blink or a droopy frame slipped into the lead-in; the median (not mean) of
    # that quartile then resists a single outlier-high spike. This is sturdier
    # than the previous mean-of-upper-half against both a lead-in blink pulling
    # the baseline DOWN and a single noisy frame pushing it UP.
    lead_ears.sort()
    q_start = (len(lead_ears) * 3) // 4          # index where the top quartile begins
    top_q = lead_ears[q_start:] or lead_ears[-1:]  # never empty
    mid = len(top_q) // 2
    baseline = (top_q[mid] if len(top_q) % 2 == 1
                else (top_q[mid - 1] + top_q[mid]) / 2.0)

    if not (settings.BASELINE_MIN <= baseline <= settings.BASELINE_MAX):
        raise QualityError(GateFailure.QUALITY_FAILED, f"implausible baseline {baseline:.3f}")
    return baseline


def _calibrate_baseline_per_eye(frames: list[Frame], lead_in_ms: int,
                                capture_start: int) -> tuple[float, float]:
    """Open-eye EAR baseline for each eye separately, for bilateral blink
    detection. Same robust top-quartile-median method as the mono baseline,
    computed independently per eye so each eye's FSM uses its own threshold."""
    left_ears: list[float] = []
    right_ears: list[float] = []
    prev_ep = None
    for f in frames:
        rel = f.timestamp_ms - capture_start
        if rel > lead_in_ms:
            break
        conf, prev_ep = per_frame_confidence(f, prev_ep)
        if conf >= settings.CONF_MIN:
            l, r = compute_ear_per_eye(f.landmarks)
            left_ears.append(l)
            right_ears.append(r)

    def _robust(vals: list[float]) -> float:
        if len(vals) < settings.BILATERAL_MIN_LEAD_SAMPLES:
            raise QualityError(GateFailure.QUALITY_FAILED, "insufficient clean lead-in per eye")
        vals.sort()
        q = (len(vals) * 3) // 4
        top = vals[q:] or vals[-1:]
        m = len(top) // 2
        b = top[m] if len(top) % 2 == 1 else (top[m - 1] + top[m]) / 2.0
        if not (settings.BASELINE_MIN <= b <= settings.BASELINE_MAX):
            raise QualityError(GateFailure.QUALITY_FAILED, f"implausible per-eye baseline {b:.3f}")
        return b

    return _robust(left_ears), _robust(right_ears)


def _match_reactions(blinks: list[BlinkEvent], flash_at_ms: list[int],
                     capture_start: int) -> tuple[int, list[int], int]:
    """Match blinks to flash reaction windows, in order.
    Returns (matched_count, per_flash_latencies_ms, stray_count).

    per_flash_latencies_ms holds the reaction latency (blink_completion - flash)
    for each MATCHED flash, in flash order. The caller uses the spread of these
    to run the latency-consistency check: a real reflex is similar flash-to-flash;
    two coincidental blinks scatter.

    A 'stray' is a blink that does NOT fall in any flash reaction window. A live
    user reacting to flashes produces ~one blink per flash and few strays. A
    blink-burst attacker blinks constantly, hoping to hit windows by coincidence
    — that produces many strays, which is the tell we reject on.

    Non-overlap of reaction windows is guaranteed by the config invariant
    (FLASH_MIN_SPACING_MS > REACTION_MAX_MS), so no blink can be matched twice."""
    matched = 0
    latencies: list[int] = []
    used: set[int] = set()

    for flash in flash_at_ms:
        lo = flash + settings.REACTION_MIN_MS
        hi = flash + settings.REACTION_MAX_MS
        for i, b in enumerate(blinks):
            if i in used:
                continue
            rel = b.completed_at_ms - capture_start
            if lo <= rel <= hi:
                matched += 1
                used.add(i)
                latencies.append(rel - flash)
                break  # move to next flash (in order)

    stray_count = len(blinks) - len(used)
    return matched, latencies, stray_count


def _latency_consistent(latencies: list[int]) -> bool:
    """A real person's reflex latency is similar across flashes. Require the
    spread (max - min) of matched latencies to stay within the configured cap.
    With fewer than LATENCY_MIN_SAMPLES matched, there's nothing to compare, so
    we don't penalize — the count/window checks carry the decision there."""
    if len(latencies) < settings.LATENCY_MIN_SAMPLES:
        return True
    spread = max(latencies) - min(latencies)
    return spread <= settings.LATENCY_SPREAD_MAX_MS


def _score(matched: int, required: int, occl_ratio: float,
           latency: int | None, pose_ok: bool, flat_ratio: float) -> float:
    """Calibrated [0,1] blink-quality score. Emitted now, consumed by fusion later."""
    if matched != required:
        return 0.0
    s = 1.0
    s *= (1.0 - min(occl_ratio, 1.0))          # occlusion erodes trust
    if not pose_ok:
        s *= 0.6
    if latency is not None and latency > 900:  # sluggish reaction erodes trust
        s *= 0.8
    # flatness erodes trust ONLY when planarity is enabled — otherwise the noisy
    # z-signal would silently drag every real score down.
    if settings.ENABLE_PLANARITY:
        s *= (1.0 - 0.5 * min(1.0, flat_ratio))
    return round(max(0.0, min(1.0, s)), 3)


def verify(frames: list[Frame], spec: ChallengeSpec, fps_observed: float,
           retry_count: int) -> ActiveLaneResult:
    """Run the full active-lane verification and return the fusion-ready result.
    Assumes the gateway already validated the contract + temporal plausibility."""
    capture_start = frames[0].timestamp_ms
    required = len(spec.flash_at_ms)

    def _fail(reason: GateFailure) -> ActiveLaneResult:
        # decide RECHALLENGE vs NOT_LIVE based on retry budget
        decision = (Decision.NOT_LIVE if retry_count >= settings.MAX_RETRIES
                    else Decision.RECHALLENGE)
        gate_ok = reason in (GateFailure.NONE, GateFailure.QUALITY_FAILED,
                             GateFailure.CHALLENGE_MISMATCH)
        return ActiveLaneResult(
            active_decision=decision,
            gate_passed=gate_ok,
            gate_failure_reason=reason,
            challenge_satisfied=False,
            reactions_matched=0,
            reactions_required=required,
            response_latency_ms=None,
            active_score=0.0,
            occluded_frame_ratio=1.0,
            landmark_confidence_mean=0.0,
            usable_frame_count=len(frames),
            fps_observed=fps_observed,
            head_pose_ok=False,
            session_id=spec.session_id,
            nonce=spec.nonce,
            challenge_spec_issued=spec.client_view(),
            timestamp_ms=now_ms(),
        )

    # ---- quality preconditions ----
    if len(frames) < settings.MIN_USABLE_FRAMES:
        return _fail(GateFailure.QUALITY_FAILED)

    try:
        baseline = _calibrate_baseline(frames, spec.lead_in_ms, capture_start)
        # per-eye baselines only needed when bilateral blink is enabled
        if settings.ENABLE_BILATERAL_BLINK:
            base_l, base_r = _calibrate_baseline_per_eye(frames, spec.lead_in_ms, capture_start)
    except QualityError as e:
        return _fail(e.reason)

    # ---- run FSM over the whole capture ----
    # Choose mono vs bilateral FSM. Bilateral requires BOTH eyes to blink in sync
    # (rejects winks); mono averages the eyes (original behavior).
    bilateral = settings.ENABLE_BILATERAL_BLINK
    fsm = (BilateralBlinkFSM(base_l, base_r) if bilateral
           else BlinkFSM(baseline_ear=baseline))
    blinks: list[BlinkEvent] = []
    prev_ep = None
    conf_sum = 0.0
    pose_ok_frames = 0
    flat_frames = 0            # frames whose landmark cloud looked suspiciously planar
    incomplete_frames = 0      # frames where a key face region was missing/occluded
    for f in frames:
        conf, prev_ep = per_frame_confidence(f, prev_ep)
        conf_sum += conf
        _, _, pose_ok = estimate_head_pose(f.landmarks)
        pose_ok_frames += 1 if pose_ok else 0
        # 3D depth cue: a flat screen/photo collapses toward a plane. Only count
        # planarity on frames we otherwise trust, and only when the flag is on
        # (MediaPipe z is noisy — off by default so it can't false-reject).
        if settings.ENABLE_PLANARITY and conf >= settings.CONF_MIN:
            if planarity_residual(f.landmarks) < settings.PLANARITY_MIN_RESIDUAL:
                flat_frames += 1
        # face-completeness: verify every key region (eyes/nose/mouth/jaw) is
        # present & plausibly posed. Only meaningful on otherwise-clean frames.
        if settings.ENABLE_FACE_COMPLETENESS and conf >= settings.CONF_MIN:
            ok, _reason = face_region_complete(f.landmarks)
            if not ok:
                incomplete_frames += 1
        if bilateral:
            el, er = compute_ear_per_eye(f.landmarks)
            ev = fsm.step_bilateral(el, er, conf, f.timestamp_ms)
        else:
            ear = compute_ear(f.landmarks)
            ev = fsm.step(ear, conf, f.timestamp_ms)
        if ev is not None:
            blinks.append(ev)

    occl_ratio = fsm.occluded_ratio()
    conf_mean = conf_sum / max(1, len(frames))
    pose_ok_overall = (pose_ok_frames / max(1, len(frames))) >= 0.7
    # flat_ratio over the clean (non-occluded) frames — the ones planarity is
    # meaningful on. If almost every clean frame is flat, the capture is very
    # likely a screen or print.
    clean_frames = max(1, len(frames) - fsm.occluded_frames)
    flat_ratio = flat_frames / clean_frames
    incomplete_ratio = incomplete_frames / clean_frames

    # too much occlusion => untrustworthy capture => rechallenge, never silent pass
    if occl_ratio > settings.MAX_OCCLUDED_RATIO:
        r = _fail(GateFailure.QUALITY_FAILED)
        r.occluded_frame_ratio = round(occl_ratio, 3)
        r.landmark_confidence_mean = round(conf_mean, 3)
        return r

    # face-completeness gate: if too many clean frames were missing a key region
    # (covered mouth, partly-hidden face), the capture isn't a clean whole face.
    if settings.ENABLE_FACE_COMPLETENESS and incomplete_ratio > settings.FACE_REGION_INCOMPLETE_RATIO_MAX:
        r = _fail(GateFailure.QUALITY_FAILED)
        r.occluded_frame_ratio = round(occl_ratio, 3)
        r.landmark_confidence_mean = round(conf_mean, 3)
        r.face_incomplete_ratio = round(incomplete_ratio, 3)
        return r

    # ---- reaction-window matching (the replay lock) ----
    matched, latencies, strays = _match_reactions(blinks, spec.flash_at_ms, capture_start)
    latency = latencies[0] if latencies else None   # first-reaction latency (audit)
    # burst defense: a live user reacting to flashes has few stray blinks; a
    # blink-burst attacker (constant blinking to hit windows by luck) has many.
    burst = strays > settings.MAX_STRAY_BLINKS
    # latency-consistency: matched blinks must reflect one steady reflex, not
    # scattered coincidental blinks. OFF by default (tune the window first).
    latency_ok = (_latency_consistent(latencies)
                  if settings.ENABLE_LATENCY_CONSISTENCY else True)
    # flatness veto: an overwhelmingly planar capture is a likely screen/photo.
    # OFF by default (MediaPipe z-noise can false-reject a real face).
    too_flat = (flat_ratio > settings.PLANARITY_FLAT_RATIO_MAX
                if settings.ENABLE_PLANARITY else False)
    satisfied = (matched == required) and not burst and latency_ok and not too_flat

    if satisfied:
        decision = Decision.LIVE
    elif retry_count >= settings.MAX_RETRIES:
        decision = Decision.NOT_LIVE
    else:
        decision = Decision.RECHALLENGE

    return ActiveLaneResult(
        active_decision=decision,
        gate_passed=True,                       # security gates passed; this is a biometric verdict
        gate_failure_reason=GateFailure.NONE if satisfied else GateFailure.CHALLENGE_MISMATCH,
        challenge_satisfied=satisfied,
        reactions_matched=matched,
        reactions_required=required,
        response_latency_ms=latency,
        active_score=_score(matched, required, occl_ratio, latency, pose_ok_overall, flat_ratio),
        occluded_frame_ratio=round(occl_ratio, 3),
        landmark_confidence_mean=round(conf_mean, 3),
        usable_frame_count=len(frames),
        fps_observed=round(fps_observed, 2),
        head_pose_ok=pose_ok_overall,
        planarity_flat_ratio=round(flat_ratio, 3),
        latency_spread_ms=(max(latencies) - min(latencies)) if len(latencies) >= 2 else None,
        face_incomplete_ratio=round(incomplete_ratio, 3),
        bilateral_blink=bilateral,
        session_id=spec.session_id,
        nonce=spec.nonce,
        challenge_spec_issued=spec.client_view(),
        timestamp_ms=now_ms(),
    )

# ---------------------------------------------------------------------------
# Natural-blink verification (no flashes).
#
# IMPORTANT: this is a PASSIVE-STYLE liveness signal, NOT a replay defense.
# A pre-recorded video of a blinking face passes it. It only confirms that
# spontaneous, human-looking blinking is present and the capture isn't frozen.
# Use it fused with passive PAD, or as a low-friction pre-check — never as a
# standalone security gate against a prepared attacker.
#
# Decision = human blink-rate band AND not-frozen AND acceptable occlusion.
# ---------------------------------------------------------------------------
import statistics


def verify_natural(frames: list[Frame], spec: ChallengeSpec, fps_observed: float,
                   retry_count: int) -> ActiveLaneResult:
    capture_start = frames[0].timestamp_ms

    def _fail(reason: GateFailure, occl=1.0, conf=0.0) -> ActiveLaneResult:
        decision = (Decision.NOT_LIVE if retry_count >= settings.MAX_RETRIES
                    else Decision.RECHALLENGE)
        return ActiveLaneResult(
            active_decision=decision,
            gate_passed=(reason in (GateFailure.NONE, GateFailure.QUALITY_FAILED)),
            gate_failure_reason=reason,
            challenge_satisfied=False,
            reactions_matched=0,
            reactions_required=settings.NATURAL_MIN_BLINKS,
            response_latency_ms=None,
            active_score=0.0,
            occluded_frame_ratio=round(occl, 3),
            landmark_confidence_mean=round(conf, 3),
            usable_frame_count=len(frames),
            fps_observed=round(fps_observed, 2),
            head_pose_ok=False,
            session_id=spec.session_id,
            nonce=spec.nonce,
            challenge_spec_issued=spec.client_view(),
            timestamp_ms=now_ms(),
        )

    if len(frames) < settings.MIN_USABLE_FRAMES:
        return _fail(GateFailure.QUALITY_FAILED)

    # calibrate the adaptive baseline from the first ~1s of open-eye frames
    try:
        baseline = _calibrate_baseline(frames, settings.LEAD_IN_MS, capture_start)
        if settings.ENABLE_BILATERAL_BLINK:
            base_l, base_r = _calibrate_baseline_per_eye(frames, settings.LEAD_IN_MS, capture_start)
    except QualityError as e:
        return _fail(e.reason)

    # run FSM over the full capture, collecting blinks + occlusion + EAR series
    bilateral = settings.ENABLE_BILATERAL_BLINK
    fsm = (BilateralBlinkFSM(base_l, base_r) if bilateral
           else BlinkFSM(baseline_ear=baseline))
    blinks: list[BlinkEvent] = []
    prev_ep = None
    conf_sum = 0.0
    pose_ok_frames = 0
    incomplete_frames = 0
    ear_series: list[float] = []
    for f in frames:
        conf, prev_ep = per_frame_confidence(f, prev_ep)
        conf_sum += conf
        _, _, pose_ok = estimate_head_pose(f.landmarks)
        pose_ok_frames += 1 if pose_ok else 0
        if settings.ENABLE_FACE_COMPLETENESS and conf >= settings.CONF_MIN:
            ok, _reason = face_region_complete(f.landmarks)
            if not ok:
                incomplete_frames += 1
        ear = compute_ear(f.landmarks)
        ear_series.append(ear)
        if bilateral:
            el, er = compute_ear_per_eye(f.landmarks)
            ev = fsm.step_bilateral(el, er, conf, f.timestamp_ms)
        else:
            ev = fsm.step(ear, conf, f.timestamp_ms)
        if ev is not None:
            blinks.append(ev)

    occl_ratio = fsm.occluded_ratio()
    conf_mean = conf_sum / max(1, len(frames))
    pose_ok_overall = (pose_ok_frames / max(1, len(frames))) >= 0.7
    clean_frames = max(1, len(frames) - fsm.occluded_frames)
    incomplete_ratio = incomplete_frames / clean_frames
    n_blinks = len(blinks)
    ear_std = statistics.pstdev(ear_series) if len(ear_series) > 1 else 0.0
    first_blink = (blinks[0].completed_at_ms - capture_start) if blinks else None

    # too much occlusion => untrustworthy, never a silent pass
    if occl_ratio > settings.MAX_OCCLUDED_RATIO:
        return _fail(GateFailure.QUALITY_FAILED, occl_ratio, conf_mean)

    # --- the checks ---
    rate_ok = settings.NATURAL_MIN_BLINKS <= n_blinks <= settings.NATURAL_MAX_BLINKS
    not_frozen = ear_std >= settings.NATURAL_MIN_EAR_STD
    occl_ok = occl_ratio <= settings.MAX_OCCLUDED_RATIO
    # face-completeness veto (covered mouth / partial face) when enabled
    complete_ok = (incomplete_ratio <= settings.FACE_REGION_INCOMPLETE_RATIO_MAX
                   if settings.ENABLE_FACE_COMPLETENESS else True)
    # NOTE on winks: with ENABLE_BILATERAL_BLINK on, a one-eye blink never
    # produces a paired completion, so n_blinks stays low and rate_ok fails —
    # that's how the wink case you found gets rejected here.
    satisfied = rate_ok and not_frozen and occl_ok and complete_ok

    if satisfied:
        decision = Decision.LIVE
    elif retry_count >= settings.MAX_RETRIES:
        decision = Decision.NOT_LIVE
    else:
        decision = Decision.RECHALLENGE

    # score: blink-count centered in band, eroded by occlusion / bad pose
    score = 0.0
    if satisfied:
        score = 1.0
        score *= (1.0 - min(occl_ratio, 1.0))
        if not pose_ok_overall:
            score *= 0.6
    score = round(max(0.0, min(1.0, score)), 3)

    return ActiveLaneResult(
        active_decision=decision,
        gate_passed=True,
        gate_failure_reason=GateFailure.NONE if satisfied else GateFailure.CHALLENGE_MISMATCH,
        challenge_satisfied=satisfied,
        reactions_matched=n_blinks,                       # here: blinks detected
        reactions_required=settings.NATURAL_MIN_BLINKS,   # here: min required
        response_latency_ms=first_blink,
        active_score=score,
        occluded_frame_ratio=round(occl_ratio, 3),
        landmark_confidence_mean=round(conf_mean, 3),
        usable_frame_count=len(frames),
        fps_observed=round(fps_observed, 2),
        head_pose_ok=pose_ok_overall,
        face_incomplete_ratio=round(incomplete_ratio, 3),
        bilateral_blink=bilateral,
        session_id=spec.session_id,
        nonce=spec.nonce,
        challenge_spec_issued=spec.client_view(),
        timestamp_ms=now_ms(),
    )
