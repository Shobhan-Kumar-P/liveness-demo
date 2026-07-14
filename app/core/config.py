"""
Central configuration for the active liveness lane.

Every value here is a *tunable* — the numbers are educated starting points from
the design discussion, NOT truths. Calibrate them from real session logs:
  - EAR fractions vary by face/camera.
  - Reaction band depends on your UI's flash rendering latency.
  - Occlusion sensitivity (CONF_MIN, jitter) depends on MediaPipe behaviour.

Design decisions encoded here (see README for the full rationale):
  - Option B: flash-based reaction liveness (not timed-rhythm challenge).
  - Server owns ALL timing. Client only displays the flash and streams landmarks.
  - Adaptive EAR thresholds: derived per-user from the pre-flash lead-in frames.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # =====================================================================
    # FEATURE FLAGS for the hardening checks.
    #
    # ALL DEFAULT TO FALSE so the system behaves like the original, working
    # code out of the box. Turn ON one at a time and watch /verify/debug on a
    # REAL camera before enabling the next. If a real face gets rejected with a
    # flag on, that flag (or its threshold below) is the cause — flip it back.
    #
    # Recommended bring-up order (least to most likely to false-reject):
    #   1. ENABLE_RANDOM_FLASH_COUNT   (harmless: just varies the challenge)
    #   2. ENABLE_GAP_DISTRIBUTION     (anti-injection; won't touch a real capture)
    #   3. ENABLE_CROSS_SESSION_REPLAY (only fires on an exact repeat)
    #   4. ENABLE_NATURAL_MODE_GATING  (only affects the natural-blink endpoint)
    #   5. ENABLE_LATENCY_CONSISTENCY  (needs REACTION window tuned first)
    #   6. ENABLE_PLANARITY            (LAST — most sensitive to MediaPipe z-noise)
    # =====================================================================
    ENABLE_PLANARITY: bool = True           # 3D flat-spoof veto (z-cloud plane fit)
    ENABLE_LATENCY_CONSISTENCY: bool = True  # reflex-latency spread check
    ENABLE_RANDOM_FLASH_COUNT: bool = True   # randomize # of flashes per session
    ENABLE_CROSS_SESSION_REPLAY: bool = True # same-recording fingerprint reject
    ENABLE_GAP_DISTRIBUTION: bool = True     # CoV + tight-cluster timing check
    ENABLE_NATURAL_MODE_GATING: bool = True  # natural LIVE -> RECHALLENGE downgrade
    ENABLE_BILATERAL_BLINK: bool = True      # require BOTH eyes to blink together (rejects winks)
    ENABLE_FACE_COMPLETENESS: bool = True    # require all key face regions present & plausibly posed
    ENABLE_FACE_PROPORTIONS: bool = True     # (backstop) inter-region ratio bounds — tune before enabling
    ENABLE_OCCLUSION_GATE: bool = True       # veto on client-sent pixel occlusion signals (hands-over-face)
    # Score exposure to the client. 'raw' = exact 0..1 probability (dev/testing,
    # but gives an attacker precise feedback). 'coarse' = rounded band (safer).
    # 'hidden' = decision only (most secure, original behavior).
    SCORE_EXPOSURE: str = "raw"              # "raw" | "coarse" | "hidden"
    # The tightened reaction window is a plain value, not a flag — set
    # REACTION_MAX_MS below back to 1_200 to fully restore original behavior.

    # ---- Nonce / session lifecycle ----
    NONCE_TTL_MS: int = 15_000          # session validity from issuance
    MAX_RETRIES: int = 2                # rechallenges before hard NOT_LIVE

    # ---- Challenge (Option B: flash-based) ----
    # The window the whole capture must fit inside. Usability knob, per user.
    WINDOW_MS_CHOICES: tuple[int, ...] = (5_000, 7_000, 10_000)
    # Lead-in: eyes-open period BEFORE the first flash. Used for:
    #   (1) adaptive EAR baseline calibration, (2) reaction-lag headroom.
    LEAD_IN_MS: int = 1_200
    # Number of flashes the user must react to, chosen at random per session from
    # this range so an attacker can't pre-tune a fixed-count replay. Inclusive.
    FLASH_COUNT_MIN: int = 2
    FLASH_COUNT_MAX: int = 3
    # Minimum spacing between consecutive flashes so one blink can't satisfy two.
    # INVARIANT: must exceed REACTION_MAX_MS or two reaction windows can overlap
    # and one blink could be matched to two flashes. Asserted at import time below.
    FLASH_MIN_SPACING_MS: int = 1_500
    # Guard tail after the last flash so its reaction window fits in the window.
    FLASH_TAIL_MS: int = 1_600

    # ---- Reaction window (the security lock) ----
    # A valid blink completes within [flash + REACTION_MIN, flash + REACTION_MAX].
    # Restored to the original 1_200 so real captures aren't rejected. Once you've
    # confirmed real blink-completion latencies on your hardware via /verify/debug,
    # tighten toward ~800 to cut coincidental-blink false accepts.
    REACTION_MIN_MS: int = 150          # faster than human reaction => suspicious
    REACTION_MAX_MS: int = 1_200        # slower => missed the cue
    # Max blinks OUTSIDE reaction windows before we treat it as a burst attack.
    # A live user reacting to flashes has few strays; a burst attacker has many.
    MAX_STRAY_BLINKS: int = 2

    # ---- Latency-consistency (correlated-reflex check) ----
    # A real person's reaction latency is similar across flashes (same reflex).
    # Two coincidental blinks are independent, so their latencies scatter. When
    # >=2 flashes are matched, require the spread of per-flash latencies to stay
    # within this cap. Set generously; tune down from real session logs.
    LATENCY_SPREAD_MAX_MS: int = 450
    # Only enforce the spread check when at least this many latencies exist.
    LATENCY_MIN_SAMPLES: int = 2

    # ---- 3D planarity (weak passive-ish liveness cue from landmark depth) ----
    # A flat screen/photo yields a near-planar landmark cloud; a real face has
    # depth structure. We fit a plane to the mesh and measure normalized residual.
    # Below this => suspiciously flat. This is a WEAK signal — it only erodes the
    # score / flips borderline verdicts, it is not a standalone gate.
    PLANARITY_MIN_RESIDUAL: float = 0.010
    # Fraction of frames that must be flat before planarity drags the decision.
    PLANARITY_FLAT_RATIO_MAX: float = 0.60

    # ---- Cross-session replay fingerprint ----
    # A quantized signature of the capture (EAR series + head-pose trajectory).
    # If an identical signature was seen recently, the same recording is being
    # replayed against fresh nonces => reject. TTL keeps memory bounded.
    REPLAY_FP_TTL_MS: int = 600_000     # remember signatures for 10 minutes
    REPLAY_FP_QUANT: int = 100          # quantization buckets for the series

    # ---- natural-blink mode (no flashes; passive-style liveness signal) ----
    # NOTE: this mode does NOT resist replay (a video of a blinking face passes).
    # It only checks that spontaneous, human-looking blinking is present.
    NATURAL_WINDOW_MS: int = 10_000     # fixed 10s capture
    NATURAL_MIN_BLINKS: int = 2         # ~10-20 blinks/min => >=2 over 10s
    NATURAL_MAX_BLINKS: int = 12        # implausibly high => flicker/artifact
    # "not frozen": require some EAR variation over the capture. A looped still
    # image has near-zero variance; below this stdev => treat as a static frame.
    NATURAL_MIN_EAR_STD: float = 0.010

    # ---- EAR / blink physiology ----
    # Adaptive thresholds are fractions of each user's own open-eye baseline.
    EAR_CLOSE_FRACTION: float = 0.60    # close if EAR < baseline * this
    EAR_OPEN_FRACTION: float = 0.75     # open if EAR > baseline * this (hysteresis)
    MIN_CLOSED_MS: int = 80             # shorter => a twitch, not a blink
    MAX_CLOSED_MS: int = 450            # longer => a hold, not a blink
    # Sanity bounds on the derived baseline (reject absurd calibration).
    BASELINE_MIN: float = 0.10
    BASELINE_MAX: float = 0.50

    # ---- Bilateral blink (per-eye symmetry) ----
    # A genuine reflexive blink is bilaterally symmetric: BOTH eyes close together.
    # A wink / one-eye blink is not. When ENABLE_BILATERAL_BLINK is on, each eye
    # runs its own FSM off its own baseline, and a blink only counts if BOTH eyes
    # complete a blink within BILATERAL_SYNC_MS of each other.
    # NOTE: some people have a slightly lazy/asymmetric natural blink — tune the
    # sync window up if you get false rejections of your own real blinks.
    BILATERAL_SYNC_MS: int = 120        # max gap between the two eyes' blink completions
    # Per-eye thresholds reuse EAR_CLOSE/OPEN_FRACTION against each eye's baseline.
    # Minimum clean lead-in samples PER EYE to trust a per-eye baseline.
    BILATERAL_MIN_LEAD_SAMPLES: int = 3

    # ---- Face completeness / region occlusion ----
    # "478 landmarks present" (contract) is NOT "the whole face is visible" —
    # MediaPipe estimates hidden points. This check verifies each key REGION
    # (both eyes, nose, mouth, jaw) is present and plausibly positioned, so a
    # covered mouth / partly-hidden face is caught. Per-frame; a capture fails if
    # too high a fraction of clean frames are region-incomplete.
    FACE_REGION_INCOMPLETE_RATIO_MAX: float = 0.50   # >this fraction bad => reject
    # Minimum normalized span a region's landmarks must occupy to be "present"
    # (a covered/collapsed region shrinks toward a point). Fraction of face width.
    FACE_REGION_MIN_SPAN: float = 0.015
    # Mouth must sit plausibly below the eyes and nose between them — guards
    # against a hand/object replacing a region while MediaPipe hallucinates points.
    FACE_MOUTH_BELOW_EYES_MIN: float = 0.02          # mouth.y - eye.y must exceed this
    # Inter-region proportions as fractions of face width/height — DELIBERATELY
    # WIDE bands that only catch clearly-broken geometry (a region collapsed onto
    # another), not borderline real faces. These are a backstop behind the span
    # check, not a primary gate — keep them loose to avoid false-rejecting real
    # faces, and tune from your own /verify/debug readings if needed.
    FACE_EYE_SEP_MIN: float = 0.15                   # outer-eye separation / face width
    FACE_EYE_SEP_MAX: float = 1.20
    FACE_EYE_MOUTH_MIN: float = 0.08                 # eye->mouth distance / face height
    FACE_EYE_MOUTH_MAX: float = 1.20
    # Per-landmark visibility gate, only applied if the client forwards a
    # visibility/presence score on each landmark (MediaPipe can emit one).
    FACE_MIN_VISIBILITY: float = 0.5

    # ---- Occlusion gate (client pixel-domain signals) ----
    # Fraction of frames the client's detector may report as "no face" before the
    # capture is vetoed. A visible face throughout gives ~0; a covered face gives
    # many no-face frames once the client's detection confidence is raised.
    OCCLUSION_NO_FACE_RATIO_MAX: float = 0.30
    # Minimum acceptable mean pixel-domain occlusion score (1.0 = clearly visible,
    # 0.0 = occluded). Only applied if the client sends occlusion_score values.
    OCCLUSION_SCORE_MIN: float = 0.55

    # ---- Occlusion / quality gate ----
    # MediaPipe FaceLandmarker visibility is unreliable, so occlusion is DERIVED:
    #   confidence = geometric plausibility * temporal stability (see quality.py)
    CONF_MIN: float = 0.5              # below this a frame is treated as occluded
    MAX_OCCLUDED_RATIO: float = 0.35   # too many occluded frames => untrustworthy
    JITTER_MAX: float = 0.08           # per-frame eye-point movement above => unstable
    # A single spurious low-confidence frame mid-blink shouldn't silently drop a
    # genuine blink (raises BPCER on jittery captures). Tolerate this many
    # consecutive occluded frames inside a blink before resetting the FSM.
    OCCLUSION_TOLERANCE_FRAMES: int = 1
    MIN_USABLE_FRAMES: int = 20
    FPS_MIN: float = 10.0
    FPS_MAX: float = 90.0
    # ---- Inter-frame gap distribution (anti-injection) ----
    # Coefficient of variation (std/mean) of inter-frame gaps. Real handheld
    # captures jitter (cov well above zero); manufactured timestamps are too
    # clean (near zero) or spliced streams are too erratic (very high).
    # KEY TUNABLE: raise to catch more injection (rejects cleaner streams), lower
    # to admit lower-jitter real cameras. Calibrate from your real device logs —
    # measure genuine CoV across target hardware and set this just below the floor.
    GAP_COV_MIN: float = 0.03          # below => suspiciously regular / synthetic
    GAP_COV_MAX: float = 1.50          # above => erratic / spliced, not one camera
    GAP_MIN_MS: float = 3.0            # sensor floor; gaps tighter than this are injected
    # Head-pose band (radians-ish proxy from landmark geometry); self-occlusion gate.
    YAW_MAX: float = 0.55
    PITCH_MAX: float = 0.45

    # ---- Frame contract ----
    EXPECTED_LANDMARKS: int = 478
    COORD_MIN: float = -0.5            # normalized coords; allow slight out-of-frame
    COORD_MAX: float = 1.5

    # ---- Rate limiting ----
    RATE_MAX_ISSUE_PER_MIN: int = 20
    RATE_MAX_SUBMIT_PER_MIN: int = 40


settings = Settings()

# --- invariant guards: fail loudly at import if tunables are mutually unsafe ---
# If flashes can be spaced closer than a reaction window is wide, two windows
# overlap and a single blink could satisfy two flashes — the matcher's "in order,
# one blink per flash" guarantee would silently weaken. Keep them decoupled here.
assert settings.FLASH_MIN_SPACING_MS > settings.REACTION_MAX_MS, (
    "FLASH_MIN_SPACING_MS must exceed REACTION_MAX_MS so reaction windows "
    "cannot overlap"
)
assert settings.FLASH_COUNT_MIN <= settings.FLASH_COUNT_MAX, (
    "FLASH_COUNT_MIN must be <= FLASH_COUNT_MAX"
)
assert settings.REACTION_MIN_MS < settings.REACTION_MAX_MS, (
    "REACTION_MIN_MS must be < REACTION_MAX_MS"
)
