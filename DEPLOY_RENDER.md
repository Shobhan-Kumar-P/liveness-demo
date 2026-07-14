# Deploy to Render (quick demo, single worker)

This is a FastAPI app that serves both the API and the browser UI (at `/`).
Render runs it as one web service. HTTPS is automatic, which the camera needs.

## Option A — Blueprint (one click, uses render.yaml)

1. Push this folder to a GitHub repo.
2. Render dashboard -> **New +** -> **Blueprint** -> pick the repo.
3. Render reads `render.yaml`, creates the service, builds, deploys.
4. Open the `https://<name>.onrender.com` URL. The liveness UI loads at `/`.

## Option B — Manual (no render.yaml)

1. Push to GitHub.
2. **New +** -> **Web Service** -> pick the repo.
3. Settings:
   - Runtime: **Python 3**
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn app.api.main:app --host 0.0.0.0 --port $PORT --workers 1`
   - Health check path: `/health`
   - Instance type: **Free**
4. Create -> wait for build -> open the URL.

## MUST stay single-worker

`--workers 1` is not optional. Sessions and nonces are held in memory
(`app/gateway/session_store.py: InMemorySessionStore`). With >1 worker, a nonce
issued by worker A is unknown to worker B and verification fails at random.
To scale past one worker later, implement the RedisSessionStore path the
requirements file already anticipates and add a Render Redis instance.

## Free-tier note

The free instance sleeps after ~15 min idle; the first request after that takes
~30–60s to wake. Fine for a demo. Camera access works because Render serves HTTPS.

## Verify after deploy

- `https://<name>.onrender.com/health` -> `{"status":"ok",...}`
- `https://<name>.onrender.com/` -> the liveness UI
