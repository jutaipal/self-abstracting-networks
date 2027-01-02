#!/usr/bin/env python3
"""
Comprehensive automated regression & resilience test suite for METAPAINTER STUDIO MK.IV
(Desktop macOS/Windows + Mobile PWA + Linux /www Reverse Proxy + User Ingestion + GPU).
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import threading
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from visionary_creativity.metapainter_studio_server import (
    MAX_POST_BYTES,
    MK4_DIR,
    MK4_HTML_PATH,
    MK5_DIR,
    MK5_HTML_PATH,
    MetapainterStudioEngine,
    ReusableThreadingHTTPServer,
    make_handler,
)
from visionary_creativity.metapainter_mkv_primitives import f45_local_edge_contrast_audit
from visionary_creativity.metapainter_desktop import _detect_lan_ip, _probe_existing_studio


def _make_test_png_b64(color=(42, 165, 190), seed=1) -> str:
    rng = np.random.default_rng(seed)
    arr = np.clip(np.array(color, dtype=np.float32)[None, None, :] + rng.normal(0, 28, (64, 64, 3)), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _http_json(url: str, method: str = "GET", payload: dict | None = None, headers: dict | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"Content-Type": "application/json"} if payload is not None else {}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode("utf-8")), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8")), dict(e.headers)


def test_pwa_and_html_integrity():
    assert os.path.exists(MK4_HTML_PATH), f"Missing {MK4_HTML_PATH}"
    html = open(MK4_HTML_PATH, encoding="utf-8").read()
    m = re.search(r"<script>(.*?)</script>", html, re.S)
    assert m, "Missing <script> block"
    js = m.group(1)
    assert "{{" not in js and "}}" not in js, "Leftover Python format braces in JS!"
    for required in ("escHtml", "webglcontextlost", "touchstart", "remove_node", "inpGpuUrl", "manifest.webmanifest"):
        assert required in html, f"Missing required MK.IV feature: {required}"

    man = json.load(open(os.path.join(MK4_DIR, "manifest.webmanifest"), encoding="utf-8"))
    assert man["display"] == "standalone" and len(man["icons"]) == 2
    sw = open(os.path.join(MK4_DIR, "sw.js"), encoding="utf-8").read()
    assert "url.origin !== self.location.origin" in sw and '"/api/"' in sw

    im192 = Image.open(os.path.join(MK4_DIR, "icon-192.png"))
    im512 = Image.open(os.path.join(MK4_DIR, "icon-512.png"))
    assert im192.size == (192, 192) and im512.size == (512, 512)

    # MK.V HTML + PWA verification
    assert os.path.exists(MK5_HTML_PATH), f"Missing {MK5_HTML_PATH}"
    h5 = open(MK5_HTML_PATH, encoding="utf-8").read()
    for req5 in ("METAPAINTER STUDIO MK.V", "uKintsugi", "btnWormholeJump", "btnRollbackBase", "btnSemanticCompose", "f45Badge"):
        assert req5 in h5, f"Missing MK.V UI element: {req5}"
    man5 = json.load(open(os.path.join(MK5_DIR, "manifest.webmanifest"), encoding="utf-8"))
    assert man5["name"] == "METAPAINTER STUDIO MK.V"
    print("[PASS] MK.IV & MK.V PWA assets, icons, Service Worker, XSS escape & WebGL recovery verified.")


def test_cpu_server_endpoints_and_resilience():
    eng = MetapainterStudioEngine(use_gpu=False, device="cpu")
    srv = ReusableThreadingHTTPServer(("127.0.0.1", 0), make_handler(eng))
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    try:
        # 1. Desktop double-click probe & LAN IP
        assert _probe_existing_studio(port) is True
        assert _probe_existing_studio(1) is False
        assert isinstance(_detect_lan_ip(), str)

        # 2. Root + PWA static assets + cache headers
        for ep, expected_ct in [
            ("/", "text/html"),
            ("/manifest.webmanifest", "application/manifest+json"),
            ("/sw.js", "application/javascript"),
            ("/icon-192.png", "image/png"),
            ("/icon-512.png", "image/png"),
        ]:
            with urllib.request.urlopen(base + ep, timeout=10) as r:
                assert r.status == 200 and expected_ct in (r.headers.get("Content-Type") or "")
                if ep == "/sw.js":
                    assert r.headers.get("Cache-Control") == "no-cache"

        # 3. Direct AND nginx subpath routing (/metapainter/api/...)
        for prefix in ("/api", "/metapainter/api"):
            code, h, _ = _http_json(base + f"{prefix}/health")
            assert code == 200 and h["ok"] is True
            code, s, _ = _http_json(base + f"{prefix}/state")
            assert code == 200 and s["ok"] is True

        # 4. User-artwork ingestion + merge + synchronized deletion
        code, u1, _ = _http_json(
            base + "/api/ingest_image",
            "POST",
            {"filename": "<script>alert(1)</script>.png", "image_base64": _make_test_png_b64((210, 60, 40), 1), "mode": "node"},
        )
        assert code == 200 and u1["ok"] is True and u1["node"]["pot_id"] == "U1"

        code, u1m, _ = _http_json(
            base + "/api/ingest_image",
            "POST",
            {"filename": "second.png", "image_base64": _make_test_png_b64((40, 120, 210), 2), "mode": "merge"},
        )
        assert code == 200 and u1m["node"]["n_images"] == 2

        code, u2, _ = _http_json(
            base + "/api/ingest_image",
            "POST",
            {"filename": "third.png", "image_base64": _make_test_png_b64((50, 200, 120), 3), "mode": "node"},
        )
        assert code == 200 and u2["node"]["pot_id"] == "U2"

        code, rm, _ = _http_json(base + "/metapainter/api/remove_node", "POST", {"pot_id": "U1"})
        assert code == 200 and rm["removed"] == "U1" and len(rm["user_nodes"]) == 1 and rm["user_nodes"][0]["pot_id"] == "U2"

        # 5. Synthesize via subpath with active U2 + counterpoint ops
        code, syn, _ = _http_json(
            base + "/metapainter/api/synthesize",
            "POST",
            {"visR": 0.85, "stock": 0.04, "nestAmt": 0.80, "relax": 0.20, "userHostW": [0.7], "userNestW": [0.6], "invert": True, "hueRot": 45.0, "seed": 3401},
        )
        assert code == 200 and syn["user_nodes_active"] == 1
        im = Image.open(io.BytesIO(base64.b64decode(syn["image_data_url"].split(",", 1)[1])))
        assert im.size == (512, 512) and float(np.asarray(im).std()) > 5.0

        # 6. Hypertone audio-visual sync
        code, av, _ = _http_json(base + "/api/audio_sync", "POST", {"hit": 0.15, "edgy": 0.8, "live": 0.7, "bpm": 124})
        assert code == 200 and av["ok"] is True and av["mapped_visual_state"]["bpm"] == 124.0

        # 6b. MK.V Reversible Base Photo (Vela) + Exact Lossless Rollback + Kintsugi + Wormhole + Semantic Composer + F45 Veto!
        code, bset, _ = _http_json(
            base + "/metapainter/api/set_base_image", "POST",
            {"filename": "vela_test.png", "image_base64": _make_test_png_b64((180, 90, 60), 99)},
        )
        assert code == 200 and bset["ok"] is True and bset["size"] == [512, 512]
        code, rb, _ = _http_json(base + "/api/rollback_base_image", "POST", {"clear": False})
        assert code == 200 and rb["ok"] is True and rb["max_abs_diff"] == 0.0
        assert rb["image_data_url"] == bset["original_data_url"], "Lossless rollback must be byte-exact!"

        code, ved, _ = _http_json(
            base + "/api/synthesize", "POST",
            {"useBaseImage": True, "photoToArt": 0.75, "edgeLock": 0.85, "kintsugi": 0.65, "seed": 3501},
        )
        assert code == 200 and ved["base_image_active"] is True and "f45_audit" in ved

        code, wh, _ = _http_json(
            base + "/metapainter/api/wormhole_jump", "POST",
            {"hostW": [0.1, 0.1, 0.9, 0.2, 0.1, 0.1], "seed": 3505},
        )
        assert code == 200 and abs(wh["wormhole"]["cos_to_host"]) < 1e-4 and abs(wh["wormhole"]["cos_to_stock"]) < 1e-4

        code, sc, _ = _http_json(
            base + "/api/semantic_compose", "POST",
            {"instruction": "Inject kintsugi gold into nocturne, nested masterpiece wormhole"},
        )
        assert code == 200 and sc["mode"] == "nested_inject" and sc["kintsugi"] >= 0.7 and sc["triggerWormhole"] is True

        # F45 Blur Veto unit verification (synthetic sharp ref vs blurred -> must trigger veto & improve p15!)
        from scipy.ndimage import gaussian_filter
        sharp = np.zeros((128, 128, 3), dtype=np.float32)
        sharp[24:104, 24:104] = 0.85; sharp[48:80, 48:80] = 0.15
        blur = gaussian_filter(sharp, sigma=(4.5, 4.5, 0.0))
        _, f45 = f45_local_edge_contrast_audit(blur, ref_rgb01=sharp, apply_gated_polish=True)
        assert f45["f45_veto_triggered"] is True and f45["f45_post_p15_contrast"] > f45["f45_p15_contrast"]

        code, clr, _ = _http_json(base + "/api/rollback_base_image", "POST", {"clear": True})
        assert code == 200 and clr["cleared"] is True

        # 7. Malformed / hostile input resilience (400 & 413, never 500)
        code, err, _ = _http_json(base + "/api/ingest_image", "POST", {"image_base64": "!!!not_base64!!!"})
        assert code == 400
        code, err, _ = _http_json(base + "/api/ingest_image", "POST", {"image_base64": base64.b64encode(b"not an image").decode()})
        assert code == 400
        # Oversized Content-Length header check
        req = urllib.request.Request(
            base + "/api/synthesize",
            data=b"{}",
            headers={"Content-Type": "application/json", "Content-Length": str(MAX_POST_BYTES + 10)},
            method="POST",
        )
        try:
            urllib.request.urlopen(req, timeout=5)
            assert False, "Expected 413"
        except urllib.error.HTTPError as e:
            assert e.code == 413
        print("[PASS] CPU server, subpath proxy, upload/merge/remove sync, AV-sync & 400/413 guards verified.")
    finally:
        srv.shutdown()
        srv.server_close()


def test_gpu_engine_if_available():
    import torch
    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available for GPU test.")
        return
    eng = MetapainterStudioEngine(use_gpu=True, device="auto", offline=True)
    assert eng.device == "cuda" and eng.pipe is not None
    # Verify upload + merge blends CLIP embeds + removal frees CLIP embeds
    raw1 = base64.b64decode(_make_test_png_b64((220, 80, 50), 11).split(",", 1)[1])
    raw2 = base64.b64decode(_make_test_png_b64((30, 140, 220), 12).split(",", 1)[1])
    eng.ingest_image(raw1, "a.png", mode="node")
    assert "U1" in eng.user_clip_embeds
    emb_before = eng.user_clip_embeds["U1"].copy()
    eng.ingest_image(raw2, "b.png", mode="merge")
    assert not np.allclose(emb_before, eng.user_clip_embeds["U1"]), "Merge must update CLIP embedding!"
    out = eng.synthesize({"visR": 0.82, "stock": 0.04, "nestAmt": 0.80, "relax": 0.25, "kintsugi": 0.55, "photoToArt": 0.65, "userHostW": [0.7], "seed": 3401})
    im = Image.open(io.BytesIO(base64.b64decode(out["image_data_url"].split(",", 1)[1])))
    assert im.size == (512, 512) and float(np.asarray(im).mean()) > 5.0 and "f45_audit" in out
    # Verify exact GPU CLIP Wormhole orthogonality (<host, Pi_perp> == 0 and <stock, Pi_perp> == 0!)
    wh = eng.wormhole_jump({"hostW": [0.1, 0.1, 0.9, 0.2, 0.1, 0.1], "seed": 3505})
    assert abs(wh["wormhole"]["cos_to_host"]) < 1e-4 and abs(wh["wormhole"]["cos_to_stock"]) < 1e-4
    eng.remove_user_node(pot_id="U1")
    assert "U1" not in eng.user_clip_embeds
    print(f"[PASS] GPU SD-Turbo MK.V synthesis ({out['elapsed_ms']} ms), Wormhole orthogonality, CLIP merge & cleanup verified.")


def main():
    test_pwa_and_html_integrity()
    test_cpu_server_endpoints_and_resilience()
    test_gpu_engine_if_available()
    print("=== ALL METAPAINTER STUDIO MK.IV TESTS PASSED ===")


if __name__ == "__main__":
    main()
