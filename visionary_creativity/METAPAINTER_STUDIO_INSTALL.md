# METAPAINTER STUDIO MK.III — Local Linux / `/www` Install Guide

`metapainter_studio_server.py` runs both the **METAPAINTER MK.III browser UI** (`GET /`, 60 FPS WebGL2 Morphogenesis + Dual Autoseed Codec) and the **live `SD-Turbo` Unified-Medium Latent Context-Split IAD neural backend** (`POST ./api/synthesize` + `RELAX` manifold-lock dial) from a single Python process.

- **Synthesis speed:** `~650 ms` per fresh `512×512` neural painting on an RTX 3060 (`--device cuda`); auto-falls back to CPU if no GPU is present, and always includes instant 60 FPS WebGL2 Morphogenesis in the browser.
- **Zero web frameworks:** Uses Python stdlib `ThreadingHTTPServer` (`torch`, `diffusers`, `transformers`, `accelerate`, `pillow`, `numpy`, `scipy`).
- **Reverse-proxy ready:** Uses strictly relative URLs (`./api/health`, `./api/synthesize`), so it works identically directly on port `8769` or mounted behind an existing nginx `/www` subpath (e.g., `https://<your-host>/metapainter/`, right alongside `HYPERTONE STUDIO` at `/hypertone/` on port `8768`).
- **Auto-connect:** Opening the UI served by `metapainter_studio_server.py` automatically detects `./api/health`, switches into **`⚡ LOCAL SD-TURBO`** live streaming mode, and synthesizes a new neural canvas whenever you move a fader or run **`▶ EVOLVE LIVE`**.

---

## 1. Quick Start on Your Linux GPU Box (or Mac)

```bash
git clone -b visionary-creativity https://github.com/jutaipal/self-abstracting-networks.git
cd self-abstracting-networks

# Minimal dependencies (use a venv if preferred)
python3 -m pip install --user torch diffusers transformers accelerate pillow numpy scipy

# Launch on port 8769 (downloads stabilityai/sd-turbo once on first run)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 visionary_creativity/metapainter_studio_server.py --host 0.0.0.0 --port 8769
```

Then open in Chrome:
```text
http://<your-linux-host>:8769/
```

---

## 2. Optional: Mount Under Existing nginx `/www` Site

Add this location block next to `/hypertone/` in your existing nginx site config (so you reach it over standard HTTPS port 443 at `https://<your-host>/metapainter/`):

```nginx
location /metapainter/ {
    proxy_pass http://127.0.0.1:8769/;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_read_timeout 60s;
}
```

Reload nginx (`sudo systemctl reload nginx`) and open `https://<your-host>/metapainter/`.

---

## 3. Optional: Run as a Background `systemd` Service

```ini
# /etc/systemd/system/metapainter-studio.service
[Unit]
Description=METAPAINTER STUDIO MK.III Visual Synthesizer Backend
After=network.target

[Service]
Type=simple
WorkingDirectory=/path/to/self-abstracting-networks
Environment=OMP_NUM_THREADS=1
Environment=OPENBLAS_NUM_THREADS=1
Environment=MKL_NUM_THREADS=1
ExecStart=/usr/bin/python3 visionary_creativity/metapainter_studio_server.py --host 127.0.0.1 --port 8769
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

Enable with `sudo systemctl enable --now metapainter-studio`.
