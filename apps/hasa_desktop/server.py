"""Local & External-Compute HTTP+JSON Server for H-ASA Desktop GUI (`apps/hasa_desktop/server.py`).

Pure Python stdlib `ThreadingHTTPServer`:
  - Default Desktop Mode (`headless_serve=False`): binds strictly to `127.0.0.1:<ephemeral>`
    with a per-launch random `X-HASA-Token` CSRF guard (compared in constant time). Supports
    switching seamlessly at runtime between **Local Compute** (in-process) and an **External
    Compute Server** (via server-side authenticated HTTP/HTTPS proxy, eliminating CORS issues).
  - External Compute Server Mode (`--serve`, `headless_serve=True`): binds to a chosen host/port
    (e.g. a remote Linux workstation, cloud VM, or SSH-tunneled HPC node). Disables `GET /`
    HTML serving completely so `X-HASA-Token` is NEVER leaked over the network, and requires
    `X-HASA-Token` on EVERY `/api/*` endpoint (both `GET` and `POST`).
"""
from __future__ import annotations

import json
import secrets
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .backend import HASADesktopBackend

DEFAULT_MAX_BODY_BYTES: int = 32 * 1024 * 1024  # 32 MiB upload/request cap


def _resolve_ui_html_path() -> Path:
    """Resolve `ui.html` both in source checkouts and inside PyInstaller frozen bundles."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        base = Path(getattr(sys, "_MEIPASS"))
        cand = base / "apps" / "hasa_desktop" / "ui.html"
        if cand.is_file():
            return cand
        cand2 = base / "ui.html"
        if cand2.is_file():
            return cand2
    return Path(__file__).resolve().parent / "ui.html"


class _PayloadTooLargeError(ValueError):
    """Raised when an HTTP request body exceeds `max_body_bytes`."""


class HASADesktopServer:
    """HTTP+JSON server supporting both local desktop execution and external compute proxying."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        token: Optional[str] = None,
        remote_url: Optional[str] = None,
        remote_token: Optional[str] = None,
        enable_cors: bool = False,
        headless_serve: bool = False,
        allow_shutdown: bool = False,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    ) -> None:
        self.host = str(host)
        self.requested_port = int(port)
        self.token = str(token) if token else secrets.token_hex(24)
        self.enable_cors = bool(enable_cors)
        self.headless_serve = bool(headless_serve)
        self.allow_shutdown = bool(allow_shutdown) and (not self.headless_serve)
        self.max_body_bytes = max(1024, int(max_body_bytes))
        self.backend = HASADesktopBackend()
        self.remote_url: Optional[str] = remote_url.rstrip("/") if remote_url else None
        self.remote_token: Optional[str] = str(remote_token) if remote_token else None
        self.remote_node_info: Optional[Dict[str, Any]] = None
        self._lock = threading.Lock()
        self._shutdown_event = threading.Event()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        # Never embed or cache the auth token in HTML when running as a headless compute server!
        self._ui_html: Optional[str] = (
            None
            if self.headless_serve
            else _resolve_ui_html_path().read_text(encoding="utf-8").replace("__HASA_TOKEN__", self.token)
        )

    @property
    def url(self) -> str:
        if self._httpd is None:
            raise RuntimeError("Server not started")
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/"

    @property
    def shutdown_requested(self) -> bool:
        return self._shutdown_event.is_set()

    def wait_for_shutdown(self, poll_interval: float = 0.25) -> None:
        """Block until either `POST /api/shutdown` or `KeyboardInterrupt` fires."""
        while not self._shutdown_event.is_set():
            self._shutdown_event.wait(timeout=poll_interval)

    def _proxy_request(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        target_url: Optional[str] = None,
        target_token: Optional[str] = None,
        timeout: float = 180.0,
    ) -> Tuple[int, Dict[str, Any]]:
        base = (target_url or self.remote_url or "").rstrip("/")
        tok = target_token if target_token is not None else (self.remote_token or "")
        if not (base.startswith("http://") or base.startswith("https://")):
            raise ValueError("Remote URL must start with http:// or https://")
        full_url = base + path
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers: Dict[str, str] = {"X-HASA-Token": tok}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(full_url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return int(resp.status), json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                body = json.loads(exc.read().decode("utf-8"))
            except Exception:
                body = {"error": f"Remote HTTP {exc.code}: {exc.reason}"}
            return int(exc.code), body
        except Exception as exc:
            return 502, {"error": f"Remote compute connection failed ({base}): {type(exc).__name__}: {exc}"}

    def set_compute_target(
        self,
        *,
        mode: str,
        remote_url: Optional[str] = None,
        remote_token: Optional[str] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        mode_l = str(mode).lower().strip()
        if mode_l == "local":
            self.remote_url = None
            self.remote_token = None
            self.remote_node_info = None
            local_info = self.backend.get_system_info()
            return 200, {
                "compute_mode": "local",
                "remote_url": None,
                "active_compute_node": local_info["compute_node"],
                "san_version": local_info["san_version"],
                "hasa_version": local_info["hasa_version"],
                "presets": local_info["presets"],
                "message": "Switched to Local Compute.",
            }
        if mode_l != "remote":
            return 400, {"error": f"mode must be 'local' or 'remote', got {mode!r}"}
        r_url = str(remote_url or "").strip().rstrip("/")
        r_tok = str(remote_token or "").strip()
        if not (r_url.startswith("http://") or r_url.startswith("https://")):
            return 400, {"error": "Remote compute URL must start with http:// or https://"}
        if not r_tok:
            return 400, {"error": "Remote compute access token (X-HASA-Token) is required."}

        # Verify connectivity + authentication against remote /api/ping
        st_code, ping_res = self._proxy_request(
            "POST", "/api/ping", {}, target_url=r_url, target_token=r_tok, timeout=10.0
        )
        if st_code != 200 or not ping_res.get("ok"):
            return st_code, {
                "error": ping_res.get("error", f"Remote compute authentication failed (HTTP {st_code})")
            }

        self.remote_url = r_url
        self.remote_token = r_tok
        self.remote_node_info = ping_res.get("compute_node")
        return 200, {
            "compute_mode": "remote",
            "remote_url": self.remote_url,
            "active_compute_node": self.remote_node_info,
            "remote_san_version": ping_res.get("san_version"),
            "remote_hasa_version": ping_res.get("hasa_version"),
            "message": f"Connected to external compute at {self.remote_url}.",
        }

    def start(self) -> str:
        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return  # silent loopback/compute server

            def _add_security_headers(self) -> None:
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Referrer-Policy", "no-referrer")
                if server_ref.enable_cors:
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Access-Control-Allow-Headers", "Content-Type, X-HASA-Token")
                    self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

            def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self._add_security_headers()
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> Dict[str, Any]:
                cl_raw = self.headers.get("Content-Length", "0")
                try:
                    n = int(cl_raw)
                except ValueError as exc:
                    raise ValueError(f"Invalid Content-Length header: {cl_raw!r}") from exc
                if n < 0:
                    raise ValueError("Content-Length must be non-negative")
                if n > server_ref.max_body_bytes:
                    raise _PayloadTooLargeError(
                        f"Request body ({n} bytes) exceeds limit of {server_ref.max_body_bytes} bytes"
                    )
                raw = self.rfile.read(n) if n > 0 else b"{}"
                if not raw:
                    return {}
                parsed = json.loads(raw.decode("utf-8"))
                if not isinstance(parsed, dict):
                    raise ValueError("JSON payload must be an object")
                return parsed

            def _check_token(self) -> bool:
                supplied = self.headers.get("X-HASA-Token", "")
                return secrets.compare_digest(supplied, server_ref.token)

            def do_OPTIONS(self) -> None:  # noqa: N802
                self.send_response(204)
                self._add_security_headers()
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    if server_ref.headless_serve or server_ref._ui_html is None:
                        self._send_json(
                            403,
                            {"error": "Web UI disabled in headless --serve compute mode; connect via H-ASA Desktop."},
                        )
                        return
                    body = server_ref._ui_html.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self._add_security_headers()
                    self.end_headers()
                    self.wfile.write(body)
                    return

                # In headless --serve mode, ALL API GET endpoints require X-HASA-Token!
                if server_ref.headless_serve and not self._check_token():
                    self._send_json(403, {"error": "Invalid or missing X-HASA-Token"})
                    return

                if path == "/api/info":
                    if server_ref.remote_url:
                        st_c, info = server_ref._proxy_request("GET", "/api/info", timeout=15.0)
                        if st_c == 200:
                            info["compute_mode"] = "remote"
                            info["remote_url"] = server_ref.remote_url
                            info["active_compute_node"] = info.get("compute_node") or server_ref.remote_node_info
                            info["allow_shutdown"] = server_ref.allow_shutdown
                        self._send_json(st_c, info)
                        return
                    with server_ref._lock:
                        info = server_ref.backend.get_system_info()
                        info["compute_mode"] = "local"
                        info["remote_url"] = None
                        info["active_compute_node"] = info["compute_node"]
                        info["allow_shutdown"] = server_ref.allow_shutdown
                        self._send_json(200, info)
                    return

                if path == "/api/results":
                    if server_ref.remote_url:
                        st_c, r_body = server_ref._proxy_request("GET", "/api/results")
                        self._send_json(st_c, r_body)
                        return
                    with server_ref._lock:
                        self._send_json(200, server_ref.backend.get_results())
                    return

                self._send_json(404, {"error": f"Unknown endpoint {path}"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._check_token():
                    self._send_json(403, {"error": "Invalid or missing X-HASA-Token"})
                    return
                path = self.path.split("?", 1)[0]
                try:
                    data = self._read_json()

                    # Always-local control endpoints
                    if path == "/api/ping":
                        with server_ref._lock:
                            info = server_ref.backend.get_system_info()
                        self._send_json(200, {
                            "ok": True,
                            "compute_node": info["compute_node"],
                            "san_version": info["san_version"],
                            "hasa_version": info["hasa_version"],
                        })
                        return
                    if path == "/api/shutdown":
                        if not server_ref.allow_shutdown:
                            self._send_json(403, {"error": "Shutdown endpoint is disabled in this mode."})
                            return
                        self._send_json(200, {"ok": True, "message": "Shutting down H-ASA Desktop server."})
                        server_ref._shutdown_event.set()
                        return
                    if path == "/api/compute_target":
                        if server_ref.headless_serve:
                            self._send_json(403, {"error": "Cannot retarget compute on a headless --serve node."})
                            return
                        st_c, res = server_ref.set_compute_target(
                            mode=str(data.get("mode", "local")),
                            remote_url=data.get("remote_url"),
                            remote_token=data.get("remote_token"),
                        )
                        self._send_json(st_c, res)
                        return

                    # Forward to external compute server when connected!
                    if server_ref.remote_url:
                        st_c, r_body = server_ref._proxy_request("POST", path, data)
                        self._send_json(st_c, r_body)
                        return

                    # Local compute execution
                    with server_ref._lock:
                        b = server_ref.backend
                        if path == "/api/preset":
                            res = b.load_preset(str(data["preset_id"]), seed=int(data.get("seed", 42)))
                        elif path == "/api/csv":
                            res = b.load_csv_text(
                                str(data["csv_text"]),
                                target_col=data.get("target_col"),
                                dataset_name=str(data.get("dataset_name", "Uploaded CSV")),
                                seed=int(data.get("seed", 42)),
                            )
                        elif path == "/api/run":
                            res = b.configure_and_run(dict(data.get("config", data)), step_only=False)
                        elif path == "/api/step":
                            res = b.configure_and_run(dict(data.get("config", data)), step_only=True)
                        elif path == "/api/null_control":
                            res = b.run_null_control(seed=int(data.get("seed", 999)))
                        elif path == "/api/predict":
                            res = b.predict_rows(data["rows"])
                        elif path == "/api/checkpoint":
                            res = b.create_checkpoint(str(data.get("label", "")))
                        elif path == "/api/rollback":
                            res = b.rollback_checkpoint(str(data["checkpoint_id"]))
                        elif path == "/api/export_session":
                            res = {"session_json": b.export_session_json()}
                        elif path == "/api/import_session":
                            res = b.import_session_json(str(data["session_json"]))
                        else:
                            self._send_json(404, {"error": f"Unknown endpoint {path}"})
                            return
                    self._send_json(200, res)
                except _PayloadTooLargeError as exc:
                    self._send_json(413, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(400, {"error": f"{type(exc).__name__}: {exc}"})

        self._httpd = ThreadingHTTPServer((self.host, self.requested_port), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def stop(self) -> None:
        self._shutdown_event.set()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
