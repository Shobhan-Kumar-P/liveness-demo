# Active Liveness Lane — Secure Gateway + EAR + FSM

A server-side active-liveness API. The client (web / iOS / Android) captures
frames, runs MediaPipe Face Landmarker, and streams **raw 478-point landmarks**.
The server owns all security-critical logic: nonce lifecycle, challenge issuance,
frame-contract validation, injection defense, EAR computation, the blink FSM, and
the liveness verdict.

The active lane emits a **fusion-ready result** so the passive lane can be
integrated later without touching this code.

---

## What this does (Option B: flash-based reaction liveness)

Instead of asking the user to follow a timed rhythm, the server picks **random
flash moments** the client can't predict. The user simply **blinks when they see
a flash**. The server checks each blink lands within a **human-reaction window**
after its flash. A pre-recorded video can't react to an unpredictable stimulus
with human latency, so **replay attacks fail**.

Defense layers, all server-side:

1. **Single-use nonce + TTL** — every session verifies exactly once, then dies.
2. **Frame contract** — strict 478-landmark schema; malformed input is rejected.
3. **Temporal plausibility** — rejects injection tells (impossible fps, perfectly
   uniform frame gaps, duration mismatch).
4. **Derived occlusion** — occlusion is computed from geometry + temporal
   stability + head pose, **not** from MediaPipe's unreliable visibility field.
5. **Adaptive EAR** — blink thresholds are a fraction of *each user's own*
   open-eye baseline, measured from the pre-flash lead-in frames.
6. **Reaction-window match** — each flash needs a blink at human latency, in order.
7. **Burst defense** — too many blinks *outside* the windows (constant blinking to
   hit windows by luck) is rejected as a burst attack.

> **Residual risk:** this defeats *pre-recorded replay*, not *live synthesis*
> (real-time deepfake / relay). Those are what the **passive lane** covers at
> integration time. The fusion seam is already in place for that.

---

## Project layout

```
liveness_active/
├── app/
│   ├── core/
│   │   ├── config.py         # all tunables (EAR fractions, reaction band, etc.)
│   │   ├── models.py         # enums + ActiveLaneResult (the fusion contract)
│   │   └── audit.py          # rate limiter + structured audit log
│   ├── gateway/
│   │   ├── session_store.py  # SessionStore interface + in-memory impl + Redis stub
│   │   ├── challenge.py      # nonce + flash-based challenge generator
│   │   └── frame_contract.py # schema validation + temporal plausibility
│   ├── active_lane/
│   │   ├── ear.py            # Eye Aspect Ratio from MediaPipe eye landmarks
│   │   ├── quality.py        # DERIVED occlusion + head pose
│   │   ├── fsm.py            # blink FSM with occlusion branch
│   │   ├── verifier.py       # calibration + FSM run + reaction matching
│   │   └── fusion.py         # fusion seam (passes active through today)
│   └── api/
│       ├── main.py           # FastAPI app: serves UI + /challenge, /verify, /verify/debug
│       └── ui.html           # browser client: camera + MediaPipe + live results panel
└── tests/
    └── synthetic_client.py   # camera-free harness proving the defense layers
```

---

## Run it (one command — server + browser UI together)

Requires Python 3.10+.

```bash
cd liveness_active
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.api.main:app --port 8000
```

Then open **http://localhost:8000** in Chrome/Edge/Safari, click **Enable camera**,
and **Run flash challenge**. The page:

1. runs MediaPipe in your browser for the live EAR preview,
2. fetches a **real nonce + flash pattern** from the server's `/challenge`,
3. streams raw landmarks to the server's `/verify/debug`,
4. shows the server-computed **`ActiveLaneResult`** on the right.

The verdict is the server's, not the browser's — the browser only previews EAR live.

> Needs internet the first time to load the MediaPipe model from its CDN. The
> camera requires `localhost` or HTTPS (browsers block `getUserMedia` on plain
> remote HTTP).

## Run the server headless (no UI)

Same command; hit the JSON endpoints directly. `/verify` returns only the decision
(production posture); `/verify/debug` returns the full result (diagnostics, shown
in the UI). Interactive API docs at `http://localhost:8000/docs`.

## Run the synthetic test (no camera needed)

```bash
python -m tests.synthetic_client
```

Expected output — only the genuine live user passes:

```
live user (reacts to flash)       -> LIVE         (matched, consistent latency, has depth)
replay (fixed wrong times)        -> RECHALLENGE  (misses reaction windows)
blink-burst attacker              -> RECHALLENGE  (stray-blink burst defense)
anticipates flash (pre-empts cue) -> RECHALLENGE  (blink completes before reaction floor)
flat spoof (reacts, but planar)   -> RECHALLENGE  (3D planarity veto)
inconsistent latency (scattered)  -> RECHALLENGE  (latency-consistency check)
```

### Hardening checks — ALL OFF BY DEFAULT

The extra defenses below are **feature-flagged and default to `False`** in
`app/core/config.py`. Out of the box the system behaves like the original,
working code — none of these can reject a real face until you turn it on.

**How to bring them up safely (do this on a REAL camera):**

1. Open `/verify/debug` in the browser UI — it returns every computed field
   (`matched`, `flat`, `lat_spread`, `occluded_frame_ratio`, etc.).
2. Do the challenge as yourself a few times with all flags off. Note your real
   numbers: your actual blink-completion latency, your real `flat` residual,
   your gap jitter.
3. Turn ON **one** flag in `config.py`, restart, and test yourself again. If you
   still pass, keep it. If you get rejected, the debug output tells you which
   field crossed a threshold — either loosen that threshold or turn the flag
   back off.
4. Repeat one flag at a time, in this order (least to most likely to reject a
   real face):

   | Flag | What it does | Risk to real faces |
   |---|---|---|
   | `ENABLE_RANDOM_FLASH_COUNT` | varies # of flashes per session | none |
   | `ENABLE_GAP_DISTRIBUTION` | CoV + tight-cluster timing check | low (tune `GAP_COV_MIN` to your camera) |
   | `ENABLE_CROSS_SESSION_REPLAY` | rejects an exact re-submitted recording | low |
   | `ENABLE_NATURAL_MODE_GATING` | natural-blink LIVE → RECHALLENGE | only affects `/verify/natural` |
   | `ENABLE_LATENCY_CONSISTENCY` | reflex-latency spread cap | medium — tune `REACTION_MAX_MS` + `LATENCY_SPREAD_MAX_MS` first |
   | `ENABLE_PLANARITY` | 3D flat-spoof veto from landmark `z` | **highest** — MediaPipe `z` is noisy; tune `PLANARITY_MIN_RESIDUAL` from your real `flat` readings |
   | `ENABLE_BILATERAL_BLINK` | requires BOTH eyes to blink together — rejects winks / one-eye blinks | medium — a naturally asymmetric blinker may need `BILATERAL_SYNC_MS` raised |
   | `ENABLE_FACE_COMPLETENESS` | requires all key regions (eyes, nose, mouth, jaw) present & posed — rejects covered mouth / partial face | medium — tune `FACE_REGION_MIN_SPAN` / `FACE_MOUTH_BELOW_EYES_MIN` if a real full face is flagged |

**The two newest checks** (`ENABLE_BILATERAL_BLINK`, `ENABLE_FACE_COMPLETENESS`)
are now **enabled by default** in this build and close the gaps where a **wink**
and a **covered mouth / partial face** were accepted as live:

- Face-completeness is now **folded into per-frame occlusion**: a frame missing a
  key region zeroes that frame's confidence, so it's counted as occluded and
  feeds the existing `occluded_frame_ratio` gate (a covered region = an occluded
  frame). This is stricter than a separate ratio gate.
- An optional `ENABLE_FACE_PROPORTIONS` backstop (inter-region ratio bounds) is
  included but **off by default** — its bounds need calibration against real
  captures or it will false-reject live faces.
- Landmarks may carry an optional `visibility` score; if the client forwards
  MediaPipe's per-point visibility, low-visibility regions are rejected.
- **Honest limit:** none of these look at pixels. If MediaPipe hallucinates a
  fully plausible face behind your hands, landmark-only checks can't catch it —
  only the (unbuilt) passive pixel lane can. These catch the common cases where a
  covered region collapses or loses structure, not a perfect hallucination.
- *Bilateral blink* runs a separate FSM per eye (each with its own baseline) and
  only counts a blink when both eyes complete within `BILATERAL_SYNC_MS`. A wink
  never pairs, so it isn't counted. Verify with `python -m tests.test_new_checks`.
- *Face completeness* checks per frame that each region's landmarks occupy a
  non-collapsed span and are arranged like a real face (mouth below eyes, nose
  between eyes). "478 points present" is not "whole face visible" — MediaPipe
  hallucinates hidden points, and this check catches that.
- Both apply to **both** the flash-challenge lane and the natural-blink lane.

`REACTION_MAX_MS` is a plain value (not a flag), restored to the original
`1_200`. Only tighten it toward `800` after you've seen your real
blink-completion latencies in the debug output.

Always-on improvements (these only make it *easier* for a real face, never
harder): the robust top-quartile EAR baseline and the FSM single-frame
occlusion tolerance.

---

## API

### `POST /challenge`
Issues a fresh session. Returns what the client needs to render (nonce, window,
flash moments). **Reaction bounds and thresholds stay server-side.**

```json
{
  "session_id": "sess_ab12cd34ef56",
  "nonce": "kJ8xQ...",
  "window_ms": 7000,
  "flash_at_ms": [2100, 4300],
  "lead_in_ms": 1200,
  "expires_at_ms": 1719830400000
}
```

The client: waits `lead_in_ms` (eyes open — used for EAR calibration), then shows
a visible flash at each `flash_at_ms`, records the whole capture, and POSTs the
landmark stream to `/verify` before `expires_at_ms`.

### `POST /verify`
Body: `session_id`, `nonce`, and `frames` (array of
`{frame_index, timestamp_ms, landmarks:[{x,y,z} × 478]}`).

Returns **only** the decision — no scores, no failure reasons (those would help an
attacker tune):

```json
{ "decision": "LIVE" }        // or "NOT_LIVE" or "RECHALLENGE"
```

### `POST /challenge/retry`
Body: `{ "previous_session_id": "sess_..." }`. Issues a **fresh nonce + fresh flash
pattern** and increments the session retry count. After `MAX_RETRIES`, verdicts
become `NOT_LIVE`.

---

## The fusion seam (integrating passive later)

`verify()` returns an `ActiveLaneResult` with two **separate** channels:

- `gate_passed` (**veto**) — security failures (bad nonce, injection, bad contract)
  are categorical rejects. No passive score can override them.
- `active_score` ∈ [0,1] (**weigh**) — biometric confidence, plus trust metadata
  (`occluded_frame_ratio`, `landmark_confidence_mean`, `head_pose_ok`, …).

`app/active_lane/fusion.py::fuse()` today just passes the active decision through.
When passive arrives, it emits its mirror (`passive_score` + its own metadata), and
fusion combines the two scores on a calibrated curve **inside `fuse()`** — the
gateway and FSM don't change. That's the whole reason the seam exists now.

---

## Calibrate before production

The values in `app/core/config.py` are **starting points, not truths**. From your
audit logs, tune:

- `EAR_CLOSE_FRACTION` / `EAR_OPEN_FRACTION` — blink sensitivity per your cameras.
- `REACTION_MIN_MS` / `REACTION_MAX_MS` — depends on your UI's flash render latency.
- `CONF_MIN`, `JITTER_MAX`, `MAX_OCCLUDED_RATIO` — occlusion sensitivity.
- `MAX_STRAY_BLINKS` — the burst-attack threshold vs. involuntary blinks.

## Going multi-worker (air-gapped on-prem)

`InMemorySessionStore` is **single-process only** — it breaks across workers
(worker A issues a nonce, worker B can't see it). For any real deployment, swap in
`RedisSessionStore` (stub in `session_store.py`): same interface, native TTL,
atomic single-use consume via `GETDEL`/Lua. Only that one file changes.
