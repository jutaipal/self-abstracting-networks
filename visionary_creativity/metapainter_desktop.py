#!/usr/bin/env python3
"""
METAPAINTER STUDIO MK.IV — Native Desktop Launcher (macOS Apple Silicon MPS & Windows CUDA)
===========================================================================================
Starts the local `METAPAINTER STUDIO MK.IV` backend (`CUDA` on Windows/Linux, `MPS` with
float32 VAE guard on Apple Silicon macOS, or fast procedural `CPU` fallback) and opens the
app in a native OS desktop window via `pywebview` (macOS WebKit / Windows Edge WebView2 —
zero Electron bloat!).

If `pywebview` is not installed (or `--browser` is passed), opens cleanly in your default
browser on `http://127.0.0.1:<port>/`.

With `--lan` (enabled by default in the 1-click Mac `.command` & Windows `.bat` launchers),
binds `0.0.0.0:8769` and prints your local Wi-Fi URL so iPhone & Android devices can install
`METAPAINTER` as a full-screen PWA ("Add to Home Screen") and tap your desktop GPU live!
"""
from __future__ import annotations

import argparse
from http.server import ThreadingHTTPServer
import os
import socket
import sys
import threading
import time
import webbrowser

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from visionary_creativity.metapainter_studio_server import (
    MK4_HTML_PATH,
    MetapainterStudioEngine,
    make_handler,
)


def _detect_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main():
    ap = argparse.ArgumentParser(description="METAPAINTER STUDIO MK.IV Native Desktop App")
    ap.add_argument("--port", type=int, default=8769, help="Local port (default 8769; 0 = ephemeral)")
    ap.add_argument("--lan", action="store_true", help="Expose on local Wi-Fi (0.0.0.0) for iPhone/Android PWA pairing")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--no-gpu", action="store_true", help="Run fast procedural CPU backend without SD-Turbo")
    ap.add_argument("--browser", action="store_true", help="Open in default browser instead of native pywebview window")
    ap.add_argument("--offline", action="store_true", help="Require local HF cache only")
    ap.add_argument("--hypertone-url", default=None, help="Optional HYPERTONE STUDIO /api/state URL for AV sync")
    args = ap.parse_args()

    if not os.path.exists(MK4_HTML_PATH):
        from visionary_creativity.build_metapainter_mkiv import build_mk4_html, build_pwa_assets
        build_mk4_html()
        build_pwa_assets()

    host = "0.0.0.0" if args.lan else "127.0.0.1"
    engine = MetapainterStudioEngine(
        use_gpu=(not args.no_gpu),
        device=args.device,
        hypertone_url=args.hypertone_url,
        offline=args.offline,
    )
    srv = ThreadingHTTPServer((host, args.port), make_handler(engine))
    actual_port = srv.server_address[1]
    local_url = f"http://127.0.0.1:{actual_port}/"

    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    print(f"=== METAPAINTER STUDIO MK.IV DESKTOP READY ({engine.device.upper()}) ===", flush=True)
    print(f"  Desktop URL : {local_url}", flush=True)
    if args.lan:
        lan_ip = _detect_lan_ip()
        print(f"  iPhone/Android PWA (same Wi-Fi): http://{lan_ip}:{actual_port}/", flush=True)
        print("  -> Open on iPhone Safari / Android Chrome -> 'Add to Home Screen'!", flush=True)

    use_webview = not args.browser
    if use_webview:
        try:
            import webview  # type: ignore
        except ImportError:
            print("  (pywebview not installed -> opening in default browser; `pip install pywebview` for native window)", flush=True)
            use_webview = False

    if use_webview:
        try:
            webview.create_window(
                "METAPAINTER STUDIO MK.IV",
                url=local_url,
                width=1320,
                height=880,
                min_size=(820, 620),
                background_color="#141712",
            )
            webview.start()
        finally:
            srv.shutdown()
            srv.server_close()
    else:
        webbrowser.open(local_url)
        print("  Press Ctrl+C to stop METAPAINTER STUDIO MK.IV.", flush=True)
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("\n[METAPAINTER STUDIO MK.IV] Shutting down cleanly.", flush=True)
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    main()
