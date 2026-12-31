# METAPAINTER STUDIO MK.IV — Local Linux & `/www` Reverse-Proxy Install Guide

Run `METAPAINTER STUDIO MK.IV` directly on your own Linux box (or GPU workstation) and reach it cleanly from any browser via `http://<your-linux-host>/metapainter/` — with zero container barriers, zero CORS headaches, live **User-Artwork Ingestion (`📂 + LOAD IMAGE`)**, real **$\Sigma^{-1}$ Orthogonal Manifold Lock + `RELAX`**, **8 Higher-Order Visual Counterpoint Operators**, **60 FPS WebGL2 GPU Morphogenesis**, optional **RTX 3060 `SD-Turbo` Neural Synthesis**, and **1-Click `HYPERTONE STUDIO` Audio-Visual Sync**.

---

## 1. Prerequisites

- **Fast Procedural + WebGL2 + User-Image Ingestion Mode (CPU-only, zero GPU needed):**
  - Python 3.10+ with `numpy`, `scipy`, `pillow`
- **Optional Live Neural `SD-Turbo` Mode (CUDA GPU, e.g. RTX 3060):**
  - `torch`, `diffusers`, `transformers` with `stabilityai/sd-turbo` cached locally

---

## 2. Quick Start (Local Machine)

```bash
cd /path/to/san-visionary-creativity
python3 visionary_creativity/metapainter_studio_server.py --host 127.0.0.1 --port 8769
```

- Open `http://127.0.0.1:8769/` in Chrome/Firefox/Safari.
- For instant CPU-only mode without loading PyTorch/`SD-Turbo`:
  ```bash
  python3 visionary_creativity/metapainter_studio_server.py --host 127.0.0.1 --port 8769 --no-gpu
  ```
- Optional: auto-connect to a running `HYPERTONE STUDIO` music backend (`:8768`):
  ```bash
  python3 visionary_creativity/metapainter_studio_server.py --host 127.0.0.1 --port 8769 --hypertone-url http://127.0.0.1:8768/api/state
  ```

---

## 3. Serve Under Your Linux `/www` (Nginx Reverse Proxy)

Because every API call in `METAPAINTER STUDIO MK.IV` uses **relative `./api/...` paths**, you can mount it cleanly at `/metapainter/` behind Nginx:

```nginx
location /metapainter/ {
    proxy_pass http://127.0.0.1:8769/;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    client_max_body_size 25M;
    proxy_read_timeout 120s;
}
```

Reload Nginx:

```bash
sudo nginx -t && sudo systemctl reload nginx
```

Then visit `http://<your-linux-host>/metapainter/` (keep the trailing slash `/` so relative `./api/...` resolves to `/metapainter/api/...`).

---

## 4. Optional `systemd` Service

Create `/etc/systemd/system/metapainter-studio.service`:

```ini
[Unit]
Description=METAPAINTER STUDIO MK.IV Self-Abstracted Visual Instrument
After=network.target

[Service]
Type=simple
User=www-data
WorkingDirectory=/path/to/san-visionary-creativity
Environment=OMP_NUM_THREADS=1
Environment=OPENBLAS_NUM_THREADS=1
ExecStart=/usr/bin/python3 visionary_creativity/metapainter_studio_server.py --host 127.0.0.1 --port 8769
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
```

Enable & start:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now metapainter-studio
```

---

## 5. API Endpoints

- `GET /` — Serves `METAPAINTER STUDIO MK.IV` interactive WebGL2 + Studio instrument UI
- `GET /api/health` — Backend status, device (`cuda` / `cpu-procedural`), loaded user nodes, and $\Sigma^{-1}$ calibration info
- `GET /api/state` — Current active visual state + registered user-uploaded style nodes (`U1..Un`)
- `POST /api/synthesize` — Synthesizes a `512×512` PNG via RTX 3060 `SD-Turbo` (or fast NumPy/PIL Curl-Morphogenesis fallback) using $\Sigma^{-1}$ orthogonal projection (`relax`), `A⊃B` nesting, user nodes `U1..Un`, and all 8 visual counterpoint operators
- `POST /api/ingest_image` — Accepts `{filename, image_base64, mode: "node"|"merge", target_id?}`, extracts 16D visual features + dominant 4-pigment oil palette + 64-token visual grammar, computes exact **Dual-Codec MDL Novelty ($\Delta$ bits/patch)** vs. `G1–G6`, and registers a live paired `A·HOST / B·NEST` slider (`U1`, `U2`, …)
- `POST /api/audio_sync` — Accepts a `HYPERTONE STUDIO` state vector (`hostW`, `nestW`, `nestAmt`, `hit`, `live`, `relax`, `bpm`, `pulse`) and maps it live onto `METAPAINTER`'s `A⊃B` visual state
