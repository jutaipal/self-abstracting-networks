"""Security, packaging, CSV-hygiene, and UX regression tests for H-ASA Desktop GUI."""
from __future__ import annotations

import json
from pathlib import Path
import urllib.error
import urllib.request
import numpy as np
import pytest

from apps.hasa_desktop import HASADesktopBackend, HASADesktopServer
from san.session import SANSession, SessionBudget

REPO_ROOT = Path(__file__).resolve().parents[1]


def _http_req(
    url: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    token: str | None = None,
) -> tuple[int, dict, dict]:
    headers: dict[str, str] = {}
    data = None
    if token is not None:
        headers["X-HASA-Token"] = token
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8")
            body = json.loads(raw) if raw.lstrip().startswith("{") else {"raw": raw}
            return int(resp.status), body, dict(resp.headers.items())
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return int(exc.code), body, dict(exc.headers.items())


def test_headless_serve_blocks_root_html_and_enforces_auth_on_all_routes():
    """Critical P0 fix: --serve (headless_serve=True) must NEVER leak X-HASA-Token on GET /,
    must require X-HASA-Token on GET /api/info and /api/results, and must disable CORS by default."""
    srv = HASADesktopServer(host="127.0.0.1", port=0, token="super-secret-serve-token", headless_serve=True)
    base = srv.start().rstrip("/")
    try:
        # 1. GET / and GET /index.html must return 403 and NEVER contain the token
        for root_path in ("/", "/index.html"):
            st, body, hdrs = _http_req(base + root_path, method="GET")
            assert st == 403
            assert "super-secret-serve-token" not in json.dumps(body)
            assert "Access-Control-Allow-Origin" not in hdrs
            assert hdrs.get("X-Content-Type-Options") == "nosniff"
            assert hdrs.get("X-Frame-Options") == "DENY"

        # 2. Unauthenticated GET /api/info and /api/results must return 403
        st_info_no, _, _ = _http_req(base + "/api/info", method="GET")
        st_res_no, _, _ = _http_req(base + "/api/results", method="GET")
        assert st_info_no == 403
        assert st_res_no == 403

        # 3. Authenticated GET /api/info succeeds
        st_info_ok, info_body, _ = _http_req(base + "/api/info", method="GET", token="super-secret-serve-token")
        assert st_info_ok == 200 and "san_version" in info_body

        # 4. Headless server cannot be retargeted (prevents SSRF chaining) or remotely shut down
        st_retarget, _, _ = _http_req(
            base + "/api/compute_target",
            method="POST",
            payload={"mode": "remote", "remote_url": "http://127.0.0.1:9", "remote_token": "x"},
            token="super-secret-serve-token",
        )
        assert st_retarget == 403
        st_shut, _, _ = _http_req(
            base + "/api/shutdown",
            method="POST",
            payload={},
            token="super-secret-serve-token",
        )
        assert st_shut == 403
    finally:
        srv.stop()


def test_payload_size_limit_and_browser_fallback_shutdown():
    """Verify max_body_bytes enforces HTTP 413 and allow_shutdown cleanly stops browser-fallback server."""
    srv = HASADesktopServer(host="127.0.0.1", port=0, allow_shutdown=True, max_body_bytes=2048)
    base = srv.start().rstrip("/")
    try:
        # Oversized body -> 413 Payload Too Large
        st_big, body_big, _ = _http_req(
            base + "/api/csv",
            method="POST",
            payload={"csv_text": "a" * 5000},
            token=srv.token,
        )
        assert st_big == 413, body_big

        # Shutdown without token -> 403
        st_unauth, _, _ = _http_req(base + "/api/shutdown", method="POST", payload={})
        assert st_unauth == 403 and not srv.shutdown_requested

        # Authenticated shutdown -> 200 and sets shutdown_requested
        st_ok, _, _ = _http_req(base + "/api/shutdown", method="POST", payload={}, token=srv.token)
        assert st_ok == 200 and srv.shutdown_requested
    finally:
        srv.stop()


def test_remote_info_sync_reflects_active_remote_node():
    """When connected to a hardened headless remote server, GET /api/info proxies remote state."""
    desktop = HASADesktopServer(host="127.0.0.1", port=0)
    remote = HASADesktopServer(host="127.0.0.1", port=0, token="rem-tok-42", headless_serve=True)
    d_base = desktop.start().rstrip("/")
    r_base = remote.start().rstrip("/")
    try:
        st_c, _, _ = _http_req(
            d_base + "/api/compute_target",
            method="POST",
            payload={"mode": "remote", "remote_url": r_base, "remote_token": "rem-tok-42"},
            token=desktop.token,
        )
        assert st_c == 200

        st_p, _, _ = _http_req(
            d_base + "/api/preset",
            method="POST",
            payload={"preset_id": "ising_quadratic"},
            token=desktop.token,
        )
        assert st_p == 200

        # GET /api/info on desktop must now reflect the remote node's loaded dataset!
        st_i, info, _ = _http_req(d_base + "/api/info", method="GET", token=desktop.token)
        assert st_i == 200
        assert info["compute_mode"] == "remote"
        assert info["has_dataset"] is True
        assert info["dataset_name"] == "Ising Even Quadratic"
        assert desktop.backend.dataset_name == ""
    finally:
        desktop.stop()
        remote.stop()


def test_csv_ingestion_warnings_missing_targets_and_explicit_target_col():
    """CSV loader must report warnings for malformed rows, missing targets, and non-numeric columns,
    and honor explicit non-last target_col selection."""
    rng = np.random.default_rng(7)
    lines = ["target_y,feat_a,cat_col,feat_b"]
    for i in range(60):
        a, b = rng.normal(size=2)
        y = 2.0 * a - 1.5 * b
        if i == 3:
            lines.append("1.0,2.0")  # malformed column count
            continue
        if i == 4:
            lines.append(f", {a:.4f}, foo, {b:.4f}")  # missing target
            continue
        lines.append(f"{y:.4f},{a:.4f},category_{i % 3},{b:.4f}")

    backend = HASADesktopBackend()
    # Explicit bad target_col must raise clearly
    with pytest.raises(ValueError, match="not found"):
        backend.load_csv_text("\n".join(lines), target_col="nonexistent_col")

    # Explicit non-last target_col succeeds and emits clear warnings
    ds = backend.load_csv_text("\n".join(lines), target_col="target_y", dataset_name="custom.csv")
    assert ds["target_name"] == "target_y"
    assert ds["csv_columns"] == ["target_y", "feat_a", "cat_col", "feat_b"]
    assert ds["feature_names"] == ["feat_a", "cat_col", "feat_b"]
    assert any("malformed" in w for w in ds["warnings"])
    assert any("missing target" in w for w in ds["warnings"])
    assert any("cat_col" in w for w in ds["warnings"])


def test_public_list_checkpoints_and_no_private_access_in_backend():
    """SANSession exposes public list_checkpoints() and desktop backend never touches _checkpoints."""
    rng = np.random.default_rng(11)
    X = rng.normal(size=(160, 4))
    y = 1.5 * X[:, 0] + 0.1 * rng.normal(size=160)
    sess = SANSession(X[:100], y[:100], X[100:], y[100:], budget=SessionBudget(max_rounds=2), seed=11)
    sess.step()
    sess.checkpoint("cp_b")
    sess.checkpoint("cp_a")
    assert sess.list_checkpoints() == ["cp_a", "cp_b", "init"]

    backend_src = (REPO_ROOT / "apps" / "hasa_desktop" / "backend.py").read_text(encoding="utf-8")
    assert "._checkpoints" not in backend_src


def test_ui_html_and_spec_security_and_packaging_invariants():
    """Static verification of XSS guards, password-masked token input, CSP-friendly listeners,
    safe SVG rendering, and full pywebview bundling in PyInstaller spec."""
    ui_html = (REPO_ROOT / "apps" / "hasa_desktop" / "ui.html").read_text(encoding="utf-8")
    assert 'type="password" id="remoteToken"' in ui_html
    assert "onclick=" not in ui_html
    assert "onchange=" not in ui_html
    assert "data:image/svg+xml" in ui_html
    assert "plotArea\").innerHTML = res.svg_plot" not in ui_html
    assert "esc(ds.dataset_name)" in ui_html
    assert 'role="tablist"' in ui_html
    assert "save_text_file" in ui_html

    spec_txt = (REPO_ROOT / "apps" / "hasa_desktop" / "hasa_desktop.spec").read_text(encoding="utf-8")
    assert 'collect_submodules("webview")' in spec_txt
    assert 'collect_data_files("webview")' in spec_txt
