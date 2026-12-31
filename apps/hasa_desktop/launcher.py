"""Cross-platform Desktop & Remote Compute Entry Point for H-ASA Desktop (Windows, macOS, Linux).

Modes:
  - Default Desktop GUI (local or connected to external compute):
      Launches the loopback UI server and opens either a native OS desktop window via
      `pywebview` (Edge WebView2 on Windows, WKWebView on macOS) with a native Save File
      JS bridge, or falls back cleanly to the default system browser (`--browser`) with
      an authenticated "Quit App" shutdown endpoint so `console=False` builds never leave
      zombie background processes.
  - External Compute Server (`--serve`):
      Runs headless on a workstation / cloud VM / HPC node with `GET /` disabled (never
      leaking `X-HASA-Token` in HTML) and `X-HASA-Token` enforced on ALL `/api/*` routes.
  - Automated CI Smoke Test (`--smoke-test`) & WebView Bundling Check (`--check-webview`):
      Verifies BOTH local execution AND hardened headless external-compute proxying, plus
      native `pywebview` platform packaging inside frozen Windows/macOS bundles.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
import time
import traceback
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any, Dict, Optional

from apps.hasa_desktop.server import HASADesktopServer


def _log_launcher_error(context: str, exc: BaseException) -> Path:
    """Persist native GUI startup errors so `console=False` builds never fail silently."""
    log_dir = Path.home() / ".hasa_desktop"
    log_path = log_dir / "launcher.log"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        entry = f"[{ts}] {context}: {type(exc).__name__}: {exc}\n{traceback.format_exc()}\n"
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(entry)
    except Exception:
        pass
    try:
        sys.stderr.write(f"[H-ASA Desktop] {context}: {type(exc).__name__}: {exc} (see {log_path})\n")
    except Exception:
        pass
    return log_path


class _WebViewJSAPI:
    """Native OS file-save bridge for macOS WKWebView and Windows WebView2."""

    def __init__(self) -> None:
        self.window: Any = None

    def save_text_file(self, filename: str, content: str) -> Dict[str, Any]:
        import webview  # type: ignore

        if self.window is None:
            return {"saved": False, "error": "Native desktop window is not initialized."}
        safe_name = Path(str(filename or "hasa_session.json")).name
        if safe_name.endswith(".json"):
            file_types = ("JSON Files (*.json)", "All files (*.*)")
        elif safe_name.endswith(".html"):
            file_types = ("HTML Files (*.html)", "All files (*.*)")
        else:
            file_types = ("All files (*.*)",)
        file_dialog_enum = getattr(webview, "FileDialog", None)
        save_mode = (
            file_dialog_enum.SAVE
            if file_dialog_enum is not None
            else getattr(webview, "SAVE_DIALOG", 30)
        )
        chosen = self.window.create_file_dialog(
            save_mode,
            save_filename=safe_name,
            file_types=file_types,
        )
        if not chosen:
            return {"saved": False, "cancelled": True}
        out_path = Path(chosen[0] if isinstance(chosen, (list, tuple)) else str(chosen))
        out_path.write_text(str(content), encoding="utf-8")
        return {"saved": True, "path": str(out_path)}


def run_check_webview() -> int:
    """Verify `pywebview` and OS-specific platform backend modules are bundled cleanly."""
    import webview  # type: ignore  # noqa: F401

    sys_name = platform.system()
    if sys_name == "Darwin":
        required = ["webview.platforms.cocoa"]
    elif sys_name == "Windows":
        required = ["webview.platforms.edgechromium", "webview.platforms.winforms"]
    else:
        required = ["webview"]

    missing = [mod for mod in required if importlib.util.find_spec(mod) is None]
    if missing:
        raise RuntimeError(
            f"pywebview platform backend(s) missing in {sys_name} bundle: {missing}"
        )
    print(f"HASA-Desktop WEBVIEW CHECK PASSED ({sys_name}: {', '.join(required)})")
    return 0


def run_smoke_test() -> int:
    """Self-test the packaged executable end-to-end across local AND hardened external compute."""
    srv = HASADesktopServer(host="127.0.0.1", port=0, allow_shutdown=True)
    remote_srv = HASADesktopServer(host="127.0.0.1", port=0, headless_serve=True)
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

        # 1. Verify desktop UI HTML serves cleanly on loopback, while headless --serve blocks GET /
        with urllib.request.urlopen(url, timeout=10) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200 and "H-ASA Desktop" in html

        try:
            urllib.request.urlopen(remote_url, timeout=10)
            raise AssertionError("Headless --serve unexpectedly allowed unauthenticated GET /")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403, f"Expected 403 on headless GET /, got {exc.code}"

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

        # 5. External Compute: connect desktop client -> hardened remote compute server & run HASAOrchestrator!
        conn = _req("/api/compute_target", {
            "mode": "remote",
            "remote_url": remote_url.rstrip("/"),
            "remote_token": remote_srv.token,
        })
        assert conn["compute_mode"] == "remote"
        remote_info = _req("/api/info")
        assert remote_info["compute_mode"] == "remote"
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
    parser.add_argument("--serve", action="store_true", help="Run as headless external compute server (no desktop window; UI disabled)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default 127.0.0.1; prefer SSH tunnel over 0.0.0.0)")
    parser.add_argument("--port", type=int, default=0, help="Port (0 = ephemeral; e.g. 8765 for --serve)")
    parser.add_argument("--token", type=str, default=None, help="Explicit X-HASA-Token access secret (auto-generated if omitted)")
    parser.add_argument("--cors", action="store_true", help="Opt-in wildcard CORS headers on --serve (disabled by default)")
    parser.add_argument("--remote-url", type=str, default=None, help="Optional initial external compute server URL")
    parser.add_argument("--remote-token", type=str, default=None, help="Optional initial external compute access token")
    parser.add_argument("--browser", action="store_true", help="Open in system web browser instead of native webview")
    parser.add_argument("--smoke-test", action="store_true", help="Run headless local + remote smoke test and exit")
    parser.add_argument("--check-webview", action="store_true", help="Verify native pywebview platform modules are bundled and exit")
    args = parser.parse_args(argv)

    if args.smoke_test:
        return run_smoke_test()

    if args.check_webview:
        return run_check_webview()

    if args.serve:
        port = args.port if args.port > 0 else 8765
        srv = HASADesktopServer(
            host=args.host,
            port=port,
            token=args.token,
            enable_cors=bool(args.cors),
            headless_serve=True,
        )
        url = srv.start()
        info = srv.backend.get_system_info()
        node = info["compute_node"]
        print("=" * 68)
        print(f"H-ASA External Compute Server (SAN v{info['san_version']} / H-ASA v{info['hasa_version']})")
        print(f"  Host Node : {node['hostname']} ({node['os']} {node['arch']}, {node['cpu_count']} CPUs, GPU={node['gpu'] or 'CPU'})")
        print(f"  URL       : {url.rstrip('/')}")
        print(f"  Token     : {srv.token}")
        print("  Auth      : Headless API-only (GET / disabled; X-HASA-Token required on all routes)")
        print(f"  SSH Tunnel: ssh -L {port}:127.0.0.1:{port} <user>@<server>")
        print("Press Ctrl+C to stop.")
        print("=" * 68, flush=True)
        try:
            srv.wait_for_shutdown()
        except KeyboardInterrupt:
            pass
        finally:
            srv.stop()
        return 0

    srv = HASADesktopServer(host="127.0.0.1", port=args.port, allow_shutdown=bool(args.browser))
    if args.remote_url and args.remote_token:
        srv.set_compute_target(mode="remote", remote_url=args.remote_url, remote_token=args.remote_token)
    url = srv.start()
    try:
        if not args.browser:
            try:
                import webview  # type: ignore

                js_api = _WebViewJSAPI()
                win = webview.create_window(
                    "H-ASA Desktop — Self-Abstracting Networks",
                    url,
                    width=1280,
                    height=840,
                    min_size=(960, 640),
                    js_api=js_api,
                )
                js_api.window = win
                webview.start()
                return 0
            except Exception as exc:
                _log_launcher_error("Native pywebview unavailable; falling back to system browser", exc)
                # Enable in-UI Quit button so console=False Windows/macOS builds never leave zombie processes!
                srv.allow_shutdown = True

        print(f"H-ASA Desktop running at {url} (use 'Quit App' button or Ctrl+C to exit)")
        webbrowser.open(url)
        try:
            srv.wait_for_shutdown()
        except KeyboardInterrupt:
            pass
        return 0
    finally:
        srv.stop()


if __name__ == "__main__":
    raise SystemExit(main())
