"""Cross-platform Desktop & Remote Compute Entry Point for H-ASA Desktop (Windows, macOS, Linux).

Modes:
  - Default Desktop GUI (local or connected to external compute):
      Launches the loopback UI server and opens either a native OS desktop window via
      `pywebview` (Edge WebView2 on Windows, WKWebView on macOS) or falls back cleanly
      to the default system browser (`--browser`).
  - External Compute Server (`--serve`):
      Runs headless on a workstation / cloud VM / HPC node so Windows & macOS Desktop
      clients can offload computation securely via `X-HASA-Token` (directly or over SSH tunnel).
  - Automated CI Smoke Test (`--smoke-test`):
      Verifies BOTH local execution AND external-compute proxy execution end-to-end.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
import webbrowser
from typing import Optional

from apps.hasa_desktop.server import HASADesktopServer


def run_smoke_test() -> int:
    """Self-test the packaged executable end-to-end across local AND external compute."""
    srv = HASADesktopServer(host="127.0.0.1", port=0)
    remote_srv = HASADesktopServer(host="127.0.0.1", port=0, enable_cors=True)
    url = srv.start()
    remote_url = remote_srv.start()
    try:
        def _req(path: str, payload: Optional[dict] = None) -> dict:
            data = None if payload is None else json.dumps(payload).encode("utf-8")
            headers = {"Content-Type": "application/json", "X-HASA-Token": srv.token} if payload is not None else {}
            req = urllib.request.Request(url.rstrip("/") + path, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                assert resp.status == 200
                return json.loads(resp.read().decode("utf-8"))

        # 1. Verify UI HTML serves cleanly
        with urllib.request.urlopen(url, timeout=10) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200 and "H-ASA Desktop" in html

        # 2. Verify system info (local compute)
        info = _req("/api/info")
        assert info["compute_mode"] == "local" and "ising_quadratic" in info["presets"]

        # 3. Local Compute: Ising quadratic preset via SANSession
        _req("/api/preset", {"preset_id": "ising_quadratic"})
        res_sq = _req("/api/run", {"config": {"engine_mode": "san_session", "max_rounds": 8}})
        assert res_sq["test_metrics"]["r2"] > 0.90, f"Ising R^2 too low: {res_sq['test_metrics']}"

        # 4. Local Compute: Binary {0, 1} preset via SANSession
        _req("/api/preset", {"preset_id": "binary_minigo"})
        res_bin = _req("/api/run", {"config": {"engine_mode": "san_session", "max_rounds": 8}})
        assert res_bin["task"] == "binary" and res_bin["test_metrics"]["auroc"] > 0.85

        # 5. External Compute: connect desktop client -> remote compute server & run HASAOrchestrator!
        conn = _req("/api/compute_target", {
            "mode": "remote",
            "remote_url": remote_url.rstrip("/"),
            "remote_token": remote_srv.token,
        })
        assert conn["compute_mode"] == "remote"
        _req("/api/preset", {"preset_id": "gravity_knee"})
        res_hasa = _req("/api/run", {"config": {"engine_mode": "hasa_orchestrator", "max_rounds": 8}})
        assert res_hasa["test_metrics"]["r2"] > 0.90
        assert remote_srv.backend.dataset_name == "14-Decade Gravity Knee"

        # 6. Permuted-Null GIGO control on external compute, then switch back to local!
        null_res = _req("/api/null_control", {"seed": 999})
        assert null_res["passed"] is True and null_res["false_discoveries"] == 0
        back_local = _req("/api/compute_target", {"mode": "local"})
        assert back_local["compute_mode"] == "local"

        print(
            f"HASA-Desktop SMOKE TEST PASSED "
            f"(SAN v{info['san_version']} / H-ASA v{info['hasa_version']}; "
            f"Local Ising R2={res_sq['test_metrics']['r2']:.3f}, "
            f"Local Binary AUROC={res_bin['test_metrics']['auroc']:.3f}, "
            f"Remote HASA Gravity R2={res_hasa['test_metrics']['r2']:.3f}, Null FPs=0)"
        )
        return 0
    finally:
        srv.stop()
        remote_srv.stop()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="H-ASA Desktop — Standalone Self-Abstracting Networks GUI & Compute Server")
    parser.add_argument("--serve", action="store_true", help="Run as headless external compute server (no desktop window)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default 127.0.0.1; use 0.0.0.0 for LAN/remote)")
    parser.add_argument("--port", type=int, default=0, help="Port (0 = ephemeral; e.g. 8765 for --serve)")
    parser.add_argument("--token", type=str, default=None, help="Explicit X-HASA-Token access secret (auto-generated if omitted)")
    parser.add_argument("--remote-url", type=str, default=None, help="Optional initial external compute server URL")
    parser.add_argument("--remote-token", type=str, default=None, help="Optional initial external compute access token")
    parser.add_argument("--browser", action="store_true", help="Open in system web browser instead of native webview")
    parser.add_argument("--smoke-test", action="store_true", help="Run headless local + remote smoke test and exit")
    args = parser.parse_args(argv)

    if args.smoke_test:
        return run_smoke_test()

    if args.serve:
        port = args.port if args.port > 0 else 8765
        srv = HASADesktopServer(host=args.host, port=port, token=args.token, enable_cors=True)
        url = srv.start()
        info = srv.backend.get_system_info()
        node = info["compute_node"]
        print("=" * 68)
        print(f"H-ASA External Compute Server (SAN v{info['san_version']} / H-ASA v{info['hasa_version']})")
        print(f"  Host Node : {node['hostname']} ({node['os']} {node['arch']}, {node['cpu_count']} CPUs, GPU={node['gpu'] or 'CPU'})")
        print(f"  URL       : {url.rstrip('/')}")
        print(f"  Token     : {srv.token}")
        print(f"  SSH Tunnel: ssh -L {port}:127.0.0.1:{port} <user>@<server>")
        print("Press Ctrl+C to stop.")
        print("=" * 68, flush=True)
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            srv.stop()
            return 0

    srv = HASADesktopServer(host="127.0.0.1", port=args.port)
    if args.remote_url and args.remote_token:
        srv.set_compute_target(mode="remote", remote_url=args.remote_url, remote_token=args.remote_token)
    url = srv.start()
    try:
        if not args.browser:
            try:
                import webview  # type: ignore

                webview.create_window(
                    "H-ASA Desktop — Self-Abstracting Networks",
                    url,
                    width=1280,
                    height=840,
                    min_size=(960, 640),
                )
                webview.start()
                return 0
            except Exception:
                pass  # Cleanly fall back to browser mode when pywebview / GUI display is unavailable

        print(f"H-ASA Desktop running at {url} (Ctrl+C to quit)")
        webbrowser.open(url)
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            return 0
    finally:
        srv.stop()


if __name__ == "__main__":
    raise SystemExit(main())
