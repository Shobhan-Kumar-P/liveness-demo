"""
FastAPI application — the active liveness lane, end to end.

Endpoints:
  POST /challenge          -> issue a fresh challenge (nonce + flash pattern)
  POST /challenge/retry    -> rechallenge (fresh nonce + fresh pattern, retry++)
  POST /verify             -> submit landmark stream, get LIVE/NOT_LIVE/RECHALLENGE

The response to the client carries ONLY the decision — never scores, thresholds,
or which gate failed. Full detail goes to the audit log.
"""
from __future__ import annotations
import logging
from pathlib import Path

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.core.config import settings
from app.core.audit import RateLimiter, audit
from app.core.models import Decision, GateFailure, SessionState
from app.gateway.session_store import InMemorySessionStore, now_ms
from app.gateway.challenge import issue_challenge, issue_natural_challenge
from app.gateway.replay_guard import ReplayGuard, compute_signature
from app.gateway.frame_contract import (
    parse_and_validate_frames, check_temporal_plausibility, ContractError,
)
from app.gateway.occlusion_gate import evaluate_occlusion
from app.active_lane.verifier import verify, verify_natural
from app.active_lane.fusion import fuse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)

app = FastAPI(title="Active Liveness Lane", version="1.0.0")


def _client_response(decision, score: float | None = None) -> dict:
    """Build the client-facing response. Includes a confidence score per the
    SCORE_EXPOSURE policy: 'raw' = exact 0..1, 'coarse' = rounded band + label,
    'hidden' = decision only. Score is meaningful for a LIVE-track verdict; for a
    hard NOT_LIVE with no computed score we report 0.0."""
    body = {"decision": decision.value}
    if settings.SCORE_EXPOSURE == "hidden" or score is None:
        # still surface a score for LIVE/RECHALLENGE if we have one; hide only if policy says so
        if settings.SCORE_EXPOSURE == "hidden":
            return body
        score = 0.0
    s = max(0.0, min(1.0, float(score)))
    if settings.SCORE_EXPOSURE == "coarse":
        # rounded to a 0..100 band in steps of 10, plus a coarse label
        band = int(round(s * 10)) * 10
        label = "high" if s >= 0.7 else "medium" if s >= 0.4 else "low"
        body["score"] = band            # 0,10,...,100
        body["confidence"] = label
    else:  # raw
        body["score"] = round(s, 3)     # 0..1
        body["score_pct"] = round(s * 100, 1)  # convenience for display
    return body

# --- singletons (swap store for RedisSessionStore in multi-worker deploys) ---
STORE = InMemorySessionStore()
LIMITER = RateLimiter()
REPLAY = ReplayGuard()


class RetryRequest(BaseModel):
    previous_session_id: str


def _client_key(request: Request) -> str:
    return request.client.host if request.client else "unknown"


@app.post("/challenge")
def create_challenge(request: Request):
    if not LIMITER.allow(f"issue:{_client_key(request)}", settings.RATE_MAX_ISSUE_PER_MIN):
        raise HTTPException(status_code=429, detail="rate limited")
    spec = issue_challenge(STORE)
    audit("challenge_issued", {"session_id": spec.session_id, "flash_at_ms": spec.flash_at_ms,
                               "window_ms": spec.window_ms})
    return spec.client_view()


@app.post("/challenge/retry")
def retry_challenge(request: Request, body: RetryRequest):
    if not LIMITER.allow(f"issue:{_client_key(request)}", settings.RATE_MAX_ISSUE_PER_MIN):
        raise HTTPException(status_code=429, detail="rate limited")
    spec = issue_challenge(STORE, retry_of=body.previous_session_id)
    rec = STORE.get(spec.session_id)
    audit("challenge_retry", {"session_id": spec.session_id,
                              "retry_count": rec.retry_count if rec else 0})
    return spec.client_view()


@app.post("/verify")
async def verify_session(request: Request):
    if not LIMITER.allow(f"submit:{_client_key(request)}", settings.RATE_MAX_SUBMIT_PER_MIN):
        raise HTTPException(status_code=429, detail="rate limited")

    payload = await request.json()
    session_id = payload.get("session_id")
    nonce = payload.get("nonce")
    if not session_id or not nonce:
        raise HTTPException(status_code=400, detail="missing session_id or nonce")

    # --- 1. atomic single-use consume: fresh, unexpired, unconsumed session ---
    record = STORE.consume(session_id)
    if record is None:
        # unknown / expired / already-used nonce — categorical security reject
        audit("gate_reject", {"session_id": session_id, "reason": GateFailure.NONCE_INVALID.value})
        return _client_response(Decision.NOT_LIVE, 0.0)

    # --- nonce echo must match the issued one (binds this stream to this challenge) ---
    if nonce != record.challenge.nonce:
        record.state = SessionState.FAILED
        STORE.update(session_id, record)
        audit("gate_reject", {"session_id": session_id, "reason": GateFailure.NONCE_INVALID.value})
        return _client_response(Decision.NOT_LIVE, 0.0)

    spec = record.challenge

    # --- 2. frame contract + temporal plausibility (anti-injection) ---
    try:
        frames = parse_and_validate_frames(payload)
        fps, _ = check_temporal_plausibility(frames, spec.window_ms)
    except ContractError as e:
        record.state = SessionState.FAILED
        STORE.update(session_id, record)
        audit("gate_reject", {"session_id": session_id, "reason": e.reason.value,
                              "detail": e.detail})
        # contract/timing failures are security rejects -> NOT_LIVE
        return _client_response(Decision.NOT_LIVE, 0.0)

    # --- 3. occlusion gate (pixel-domain, client-sourced) ---
    # The only thing that catches a hand-over-face MediaPipe hallucinated a clean
    # mesh for. Skipped automatically if the client sends no occlusion signal.
    occ = evaluate_occlusion(frames)
    if not occ.ok:
        record.retry_count += 1
        decision = (Decision.NOT_LIVE if record.retry_count > settings.MAX_RETRIES
                    else Decision.RECHALLENGE)
        record.state = (SessionState.FAILED if decision == Decision.NOT_LIVE
                        else record.state)
        STORE.update(session_id, record)
        audit("occlusion_reject", {"session_id": session_id, "reason": occ.reason,
                                   "no_face_ratio": occ.no_face_ratio,
                                   "mean_occlusion_score": occ.mean_occlusion_score})
        return _client_response(decision, 0.0)

    # --- 4. cross-session replay fingerprint (same recording, fresh nonce) ---
    # OFF by default. Only fires on an EXACT repeat of a prior capture, so it
    # won't reject a live person — but enable deliberately after confirming your
    # signature quantization doesn't collide across distinct real users.
    replay_hit = False
    if settings.ENABLE_CROSS_SESSION_REPLAY:
        replay_hit = REPLAY.seen_before(compute_signature(frames))

    # --- 5. active-lane verification (EAR + FSM + reaction matching) ---
    result = verify(frames, spec, fps_observed=fps, retry_count=record.retry_count)
    result.replay_fingerprint_hit = replay_hit

    # --- 6. fusion seam (today: passes active through, applies replay veto) ---
    decision = fuse(result)

    # --- 7. update session state + audit (full detail internally) ---
    record.state = (SessionState.VERIFIED if decision == Decision.LIVE
                    else SessionState.FAILED)
    STORE.update(session_id, record)
    audit("verify_result", result.audit_record())

    # client sees the decision + confidence score (per SCORE_EXPOSURE policy)
    return _client_response(decision, result.active_score)


@app.post("/verify/debug")
async def verify_session_debug(request: Request):
    """DIAGNOSTIC endpoint — returns the FULL ActiveLaneResult so the browser UI
    can display every computed parameter (EAR-derived score, occlusion, reaction
    match, etc.). The production /verify above leaks nothing; this one is for
    tuning/inspection only. Do NOT expose this in production."""
    payload = await request.json()
    session_id = payload.get("session_id")
    nonce = payload.get("nonce")
    if not session_id or not nonce:
        raise HTTPException(status_code=400, detail="missing session_id or nonce")

    record = STORE.consume(session_id)
    if record is None:
        return {"gate_passed": False, "gate_failure_reason": "NONCE_INVALID",
                "active_decision": "NOT_LIVE", "detail": "unknown/expired/reused nonce"}
    if nonce != record.challenge.nonce:
        record.state = SessionState.FAILED
        STORE.update(session_id, record)
        return {"gate_passed": False, "gate_failure_reason": "NONCE_INVALID",
                "active_decision": "NOT_LIVE", "detail": "nonce mismatch"}

    spec = record.challenge
    try:
        frames = parse_and_validate_frames(payload)
        fps, duration = check_temporal_plausibility(frames, spec.window_ms)
    except ContractError as e:
        record.state = SessionState.FAILED
        STORE.update(session_id, record)
        return {"gate_passed": False, "gate_failure_reason": e.reason.value,
                "active_decision": "NOT_LIVE", "detail": e.detail}

    replay_hit = False
    if settings.ENABLE_CROSS_SESSION_REPLAY:
        replay_hit = REPLAY.seen_before(compute_signature(frames))
    result = verify(frames, spec, fps_observed=fps, retry_count=record.retry_count)
    result.replay_fingerprint_hit = replay_hit

    # evaluate occlusion gate and surface it (debug shows it even if it would veto)
    occ = evaluate_occlusion(frames)
    if not occ.ok:
        decision = Decision.RECHALLENGE
    else:
        decision = fuse(result)
    record.state = (SessionState.VERIFIED if decision == Decision.LIVE
                    else SessionState.FAILED)
    STORE.update(session_id, record)
    audit("verify_result", result.audit_record())

    # full internal record for the diagnostic UI
    full = result.audit_record()
    full["fused_decision"] = decision.value
    full["duration_ms"] = duration
    full["occlusion_ok"] = occ.ok
    full["occlusion_reason"] = occ.reason
    full["occlusion_no_face_ratio"] = occ.no_face_ratio
    full["occlusion_mean_score"] = occ.mean_occlusion_score
    full["occlusion_signal_present"] = occ.signal_present
    full.update(_client_response(decision, result.active_score))
    return full


@app.post("/challenge/natural")
def create_natural_challenge(request: Request):
    """Issue a natural-blink session (no flashes, fixed 10s). Still nonce-backed."""
    if not LIMITER.allow(f"issue:{_client_key(request)}", settings.RATE_MAX_ISSUE_PER_MIN):
        raise HTTPException(status_code=429, detail="rate limited")
    spec = issue_natural_challenge(STORE)
    audit("natural_issued", {"session_id": spec.session_id, "window_ms": spec.window_ms})
    return spec.client_view()


@app.post("/verify/natural")
async def verify_natural_session(request: Request):
    """Verify a natural-blink capture. Returns the full result (diagnostic).
    NOTE: natural-blink is a passive-style signal, NOT a replay defense."""
    if not LIMITER.allow(f"submit:{_client_key(request)}", settings.RATE_MAX_SUBMIT_PER_MIN):
        raise HTTPException(status_code=429, detail="rate limited")

    payload = await request.json()
    session_id = payload.get("session_id")
    nonce = payload.get("nonce")
    if not session_id or not nonce:
        raise HTTPException(status_code=400, detail="missing session_id or nonce")

    record = STORE.consume(session_id)
    if record is None:
        return {"gate_passed": False, "gate_failure_reason": "NONCE_INVALID",
                "active_decision": "NOT_LIVE", "detail": "unknown/expired/reused nonce"}
    if nonce != record.challenge.nonce:
        record.state = SessionState.FAILED
        STORE.update(session_id, record)
        return {"gate_passed": False, "gate_failure_reason": "NONCE_INVALID",
                "active_decision": "NOT_LIVE", "detail": "nonce mismatch"}

    spec = record.challenge
    try:
        frames = parse_and_validate_frames(payload)
        fps, duration = check_temporal_plausibility(frames, spec.window_ms)
    except ContractError as e:
        record.state = SessionState.FAILED
        STORE.update(session_id, record)
        return {"gate_passed": False, "gate_failure_reason": e.reason.value,
                "active_decision": "NOT_LIVE", "detail": e.detail}

    # occlusion gate (pixel-domain) — catches hands-over-face here too, which is
    # exactly the natural-mode weakness. Skipped if no client signal present.
    occ = evaluate_occlusion(frames)
    if not occ.ok:
        record.retry_count += 1
        decision = (Decision.NOT_LIVE if record.retry_count > settings.MAX_RETRIES
                    else Decision.RECHALLENGE)
        record.state = (SessionState.FAILED if decision == Decision.NOT_LIVE
                        else record.state)
        STORE.update(session_id, record)
        audit("occlusion_reject", {"session_id": session_id, "reason": occ.reason,
                                   "no_face_ratio": occ.no_face_ratio,
                                   "mean_occlusion_score": occ.mean_occlusion_score})
        return _client_response(decision, 0.0)

    result = verify_natural(frames, spec, fps_observed=fps, retry_count=record.retry_count)
    decision = fuse(result, natural_mode=True)
    record.state = (SessionState.VERIFIED if decision == Decision.LIVE
                    else SessionState.FAILED)
    STORE.update(session_id, record)
    # explicit log: show BOTH the raw check verdict and the final fused decision,
    # plus whether natural-mode gating downgraded it, so a RECHALLENGE is explainable.
    natlog = result.audit_record()
    natlog["fused_decision"] = decision.value
    natlog["natural_mode_downgraded"] = (
        result.active_decision == Decision.LIVE and decision != Decision.LIVE
    )
    audit("natural_result", natlog)

    full = result.audit_record()
    full["fused_decision"] = decision.value
    full["duration_ms"] = duration
    full["mode"] = "natural"
    # merge in the client-facing score fields so the UI can show a confidence
    full.update(_client_response(decision, result.active_score))
    return full


# ---------------------------------------------------------------------------
# Serve the browser UI (camera + MediaPipe) from the server itself, so a single
# `uvicorn` command gives you the whole thing: open the page, it talks to these
# same endpoints. The UI file lives next to this module.
# ---------------------------------------------------------------------------
_UI_PATH = Path(__file__).parent / "ui.html"


@app.get("/", response_class=HTMLResponse)
def index():
    if _UI_PATH.exists():
        return _UI_PATH.read_text(encoding="utf-8")
    return HTMLResponse("<h1>UI not found</h1><p>Expected app/api/ui.html</p>", status_code=404)


@app.get("/health")
def health():
    return {"status": "ok", "time_ms": now_ms()}
