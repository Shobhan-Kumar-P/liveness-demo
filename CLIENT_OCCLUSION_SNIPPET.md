# Client-side occlusion signals — drop-in snippet

The server now has an **occlusion gate** (`app/gateway/occlusion_gate.py`) that
vetoes a covered face. But it can only act on a signal the **client** sends,
because the server never receives pixels. This file is the client half.

Add **two fields to each frame** you already POST: `no_face` and
`occlusion_score`. Both are optional — if you send neither, the gate does nothing
(nothing breaks). Send either one and you get protection. `no_face` alone is
enough to catch most hand-over-face cases; `occlusion_score` adds a pixel check.

This is framework-agnostic JS (works in plain JS, React, Vue — it's just the
capture loop). Adapt the MediaPipe import to your setup.

## 1. Configure MediaPipe to actually drop the face under occlusion

Raise the confidence gates so MediaPipe returns ZERO faces when it loses the
face, instead of hallucinating a mesh. This is what produces `no_face` frames.

```js
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

const vision = await FilesetResolver.forVisionTasks(/* wasm path */);
const faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
  baseOptions: { modelAssetPath: "/models/face_landmarker.task", delegate: "GPU" },
  runningMode: "VIDEO",
  numFaces: 1,
  // ↓ the important part: high gates => MediaPipe gives up the lock under
  //   occlusion and returns no face, instead of clinging to a hallucinated one.
  minFaceDetectionConfidence: 0.7,
  minFacePresenceConfidence: 0.7,
  minTrackingConfidence: 0.7,
});
```

## 2. Per-frame: detect no-face and compute a cheap occlusion score

```js
// Call this once per captured video frame.
function processFrame(video, tMs) {
  const result = faceLandmarker.detectForVideo(video, tMs);

  const hasFace = result.faceLandmarks && result.faceLandmarks.length > 0;

  if (!hasFace) {
    // No face this frame — the strongest occlusion signal. Still send a frame
    // record so the server can count it, but with a placeholder landmark set is
    // NOT allowed (contract needs 478). Instead, send a lightweight marker the
    // server treats as no-face by carrying no_face=true on the LAST good frame's
    // structure, OR (simpler) skip landmark validation for no-face frames by
    // sending them on a side channel. Simplest correct option: reuse the most
    // recent valid 478 landmarks but flag no_face=true so the server discounts it.
    return {
      frame_index: frameIndex++,
      timestamp_ms: tMs,
      landmarks: lastGoodLandmarks,   // 478 points from the last face-present frame
      no_face: true,
      occlusion_score: 0.0,
    };
  }

  const lm = result.faceLandmarks[0];
  lastGoodLandmarks = lm.map(p => ({
    x: p.x, y: p.y, z: p.z,
    visibility: p.visibility ?? null,   // forward visibility if present
  }));

  return {
    frame_index: frameIndex++,
    timestamp_ms: tMs,
    landmarks: lastGoodLandmarks,
    no_face: false,
    occlusion_score: occlusionScore(video, lm),
  };
}
```

## 3. The cheap pixel occlusion score

You don't need a CNN. A crude skin-visibility ratio over the face bounding box is
enough to start — a hand/object over the face changes the skin-pixel ratio and
texture. Returns 1.0 (clearly visible) .. 0.0 (occluded).

```js
// Reuse one offscreen canvas.
const _c = document.createElement("canvas");
const _ctx = _c.getContext("2d", { willReadFrequently: true });

function occlusionScore(video, landmarks) {
  // face bounding box from landmarks (normalized -> pixels)
  const xs = landmarks.map(p => p.x), ys = landmarks.map(p => p.y);
  const x0 = Math.max(0, Math.min(...xs)) * video.videoWidth;
  const x1 = Math.min(1, Math.max(...xs)) * video.videoWidth;
  const y0 = Math.max(0, Math.min(...ys)) * video.videoHeight;
  const y1 = Math.min(1, Math.max(...ys)) * video.videoHeight;
  const w = Math.max(1, x1 - x0), h = Math.max(1, y1 - y0);

  // downsample to ~32px for speed
  const SW = 32, SH = 32;
  _c.width = SW; _c.height = SH;
  _ctx.drawImage(video, x0, y0, w, h, 0, 0, SW, SH);
  const data = _ctx.getImageData(0, 0, SW, SH).data;

  // fraction of pixels that look like skin (very rough YCbCr-ish rule) + a
  // texture/variance term (a flat hand or solid object lowers variance).
  let skin = 0, sum = 0, sum2 = 0, n = SW * SH;
  for (let i = 0; i < data.length; i += 4) {
    const r = data[i], g = data[i + 1], b = data[i + 2];
    // loose skin test — tune for your lighting/population
    if (r > 60 && g > 40 && b > 20 && r > g && r > b && (r - Math.min(g, b)) > 15) skin++;
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    sum += lum; sum2 += lum * lum;
  }
  const skinRatio = skin / n;
  const mean = sum / n;
  const variance = Math.max(0, sum2 / n - mean * mean);
  const textureTerm = Math.min(1, variance / 1500);   // normalize; tune

  // combine: need both skin presence AND texture to score high
  return Math.max(0, Math.min(1, 0.6 * skinRatio + 0.4 * textureTerm));
}
```

## 4. Send exactly as before

Your POST body is unchanged in shape — each frame object just has two extra keys.
Old servers ignore them; this server uses them.

```js
await fetch(`/verify/natural?session_id=${sid}&nonce=${nonce}`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ frames }),   // each frame now includes no_face + occlusion_score
});
```

## Tuning (server side, `app/core/config.py`)

- `OCCLUSION_NO_FACE_RATIO_MAX = 0.30` — lower = stricter (more no-face frames
  rejected). Raise if your camera legitimately drops frames.
- `OCCLUSION_SCORE_MIN = 0.55` — raise = stricter on the pixel score. Calibrate
  against your own real (visible) captures via `/verify/debug`, which now shows
  `occlusion_no_face_ratio` and `occlusion_mean_score`.

## Honest limits

- The skin/texture score is crude. It catches hands and solid objects; it will
  NOT catch a printed photo held up (that has skin tone + texture). For that you
  still need a real anti-spoof CNN — the passive lane.
- If MediaPipe keeps a confident lock through a slow partial occlusion, you get
  few no-face frames and the score is your only defense. Tune `OCCLUSION_SCORE_MIN`
  from real data.
- This is a meaningful mitigation for hands-over-face, not a complete presentation-
  attack defense.
```
