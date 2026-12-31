# HYPERTONE STUDIO MK.I — Local Linux / `/www` Install Guide

`hypertone_studio_server.py` runs our full **Python Studio DSP + 4-Bar Phrase Planner + Riemannian $\Sigma^{-1}$ Orthogonal Control Projection (`RELAX` dial) + Dual Autoseed Codec** directly on your reachable Linux server (or macOS), serving a gapless vintage browser synthesizer UI.

- **Render speed:** `300–665 ms` per 4-bar stereo phrase (`14×–35×` faster than real time) — zero gaps, zero clicks.
- **Minimal dependencies:** Python 3.9+, `numpy`, `scipy`, `soundfile` (zero web frameworks needed — uses stdlib `ThreadingHTTPServer`).
- **Reverse-proxy ready:** Uses strictly relative URLs (`./api/render_phrase`, `./api/ingest_music`), so it works both directly on a port and mounted under any `/www` subpath (e.g., `https://your-host/hypertone/`).
- **Live Music Loader (`📂 + LOAD FEATURE` / `📂 MERGE POOL`):** Upload `.mid`/`.midi` (pure-Python parser — extracts 3-mer grammar + real polyphonic chords, zero `mido` needed) or `.wav`/`.mp3`/`.flac`/`.ogg` (Harmonic Product Spectrum pitch tracker) directly in the browser to check its **MDL Novelty (`Δ bits/note`)** and mount a live paired `A·HOST / B·NEST` slider (`U1, U2, ...`) on the chassis!

---

## 1. Quick Start on Your Linux Box (or Mac)

```bash
git clone -b signed-recursive-autoseed https://github.com/jutaipal/self-abstracting-networks.git
cd self-abstracting-networks

# Minimal dependencies (use a venv if preferred)
python3 -m pip install --user numpy scipy soundfile

# Launch on port 8768
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 signed_recursive_autoseed/hypertone_studio_server.py --host 0.0.0.0 --port 8768
```

Then open in your browser:
```
http://<your-linux-host>:8768/
```

---

## 2. Optional: Mount Under Existing nginx `/www` Site

Add this location block to your existing nginx site config (so you reach it at `https://<your-host>/hypertone/` over standard port 80/443):

```nginx
location /hypertone/ {
    proxy_pass http://127.0.0.1:8768/;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_read_timeout 60s;
}
```

Then reload nginx (`sudo systemctl reload nginx`) and open `https://<your-host>/hypertone/`.

---

## 3. Optional: Run as a Background `systemd` Service

```ini
# /etc/systemd/system/hypertone-studio.service
[Unit]
Description=HYPERTONE STUDIO MK.I Synthesizer Backend
After=network.target

[Service]
Type=simple
WorkingDirectory=/path/to/self-abstracting-networks
Environment=OMP_NUM_THREADS=1
Environment=OPENBLAS_NUM_THREADS=1
Environment=MKL_NUM_THREADS=1
ExecStart=/usr/bin/python3 signed_recursive_autoseed/hypertone_studio_server.py --host 127.0.0.1 --port 8768
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

Enable with `sudo systemctl enable --now hypertone-studio`.
