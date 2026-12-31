# METAPAINTER STUDIO MK.IV — Desktop (macOS / Windows), Mobile PWA (iPhone / Android) & Linux `/www` Install Guide

`METAPAINTER STUDIO MK.IV` shares one lightweight UI across **macOS (Apple Silicon `MPS`)**, **Windows (`CUDA`)**, **iPhone & Android (installable PWA)**, and **Linux `/www`** with zero Electron bloat and zero web-framework dependencies (Python stdlib `ThreadingHTTPServer`). Includes User-Artwork MDL Ingestion (`+ LOAD IMAGE`), exact $\Sigma^{-1}$ Riemannian control projection (`RELAX`), 8 Visual Counterpoint Operators, and `HYPERTONE STUDIO` AV-sync.

- **Local GPU synthesis speed:** `~0.4–0.7s` on NVIDIA RTX (`CUDA`), `~0.6–1.2s` on Apple Silicon (`MPS`, with `float32` VAE NaN guard), plus instant **60 FPS on-device WebGL2 Morphogenesis** offline on every desktop and phone.
- **Reverse-proxy & LAN ready:** Strictly relative URLs (`./api/health`, `./api/synthesize`) plus an in-app **`GPU HOST`** link bar for pairing an iPhone/Android PWA with any Mac, Windows PC, or Linux box.

---

## 1. macOS Desktop App (Apple Silicon M1–M4 `MPS` or Intel)

```bash
git clone -b visionary-creativity https://github.com/jutaipal/self-abstracting-networks.git
cd self-abstracting-networks
chmod +x visionary_creativity/desktop/Launch_MetaPainter_Mac.command
open visionary_creativity/desktop/Launch_MetaPainter_Mac.command
```

Or double-click **`visionary_creativity/desktop/Launch_MetaPainter_Mac.command`** in Finder:
- Automatically creates `.venv-metapainter`, installs PyTorch (`MPS`), `diffusers`, and `pywebview`, downloads `stabilityai/sd-turbo` once, and opens `METAPAINTER STUDIO MK.III` in a native macOS WebKit desktop window (with `--lan` enabled so your iPhone/Android can also connect over Wi-Fi).

---

## 2. Windows 10/11 Desktop App (Auto-Detects NVIDIA `CUDA`)

```bat
git clone -b visionary-creativity https://github.com/jutaipal/self-abstracting-networks.git
cd self-abstracting-networks
visionary_creativity\desktop\Launch_MetaPainter_Windows.bat
```

Double-clicking **`Launch_MetaPainter_Windows.bat`** automatically detects `nvidia-smi`, installs PyTorch `cu124` (or CPU fallback), installs `pywebview` (native Edge WebView2 desktop window), and launches the standalone app on `http://127.0.0.1:8769/` + your local Wi-Fi IP for mobile pairing.

---

## 3. iPhone & Android App (Installable PWA + Optional Desktop/Linux GPU Boost)

1. Start `METAPAINTER STUDIO` on your Mac, Windows PC (`--lan`), or Linux `/www` box, and open the printed URL on your phone (e.g., `http://192.168.1.x:8769/` or `https://<your-host>/metapainter/`):
   - **iPhone (Safari):** Tap **Share** → **Add to Home Screen** → launches full-screen with its own icon!
   - **Android (Chrome):** Tap **Menu (⋮)** → **Install app** / **Add to Home screen**.
2. **Offline 60 FPS on-device:** Works offline on your phone's GPU with touch-tuned sliders and finger Catalyst Brushing (`touch-action: none`).
3. **Remote GPU Boost:** Paste any reachable Mac/Windows/Linux host URL into the **`GPU HOST`** bar and tap **`LINK`** (saved in `localStorage`) to stream live `SD-Turbo` neural paintings straight to your phone.

---

## 4. Linux Server / Existing nginx `/www` Site

```bash
git clone -b visionary-creativity https://github.com/jutaipal/self-abstracting-networks.git
cd self-abstracting-networks
python3 -m pip install --user torch diffusers transformers accelerate pillow numpy scipy
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 visionary_creativity/metapainter_studio_server.py --host 0.0.0.0 --port 8769
```

Mount next to `/hypertone/` (`8768`) in nginx:

```nginx
location = /metapainter {
    return 301 /metapainter/;
}
location /metapainter/ {
    proxy_pass http://127.0.0.1:8769/;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    client_max_body_size 25M;
    proxy_read_timeout 60s;
}
```

Optional `systemd` service (`/etc/systemd/system/metapainter-studio.service`):

```ini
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
