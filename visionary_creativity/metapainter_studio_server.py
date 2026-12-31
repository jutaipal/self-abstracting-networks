#!/usr/bin/env python3
"""
METAPAINTER STUDIO MK.III — Local Linux / `/www` Server + Live SD-Turbo Neural Canvas
=====================================================================================
Visual twin to `hypertone_studio_server.py`: runs on ANY Linux host (standalone or behind
an nginx/Apache `/www` reverse proxy) or macOS with ZERO web-framework dependencies (stdlib
`ThreadingHTTPServer`).

Serves BOTH:
  - `GET /`               -> Full `METAPAINTER MK.III` interactive vintage synthesizer UI
                             (60fps WebGL2 Morphogenesis + auto-connected Live SD-Turbo mode!)
  - `GET ./api/health`    -> Server & GPU status JSON
  - `POST ./api/synthesize` -> Live 512x512 Unified-Medium Latent Context-Split IAD painting
                             from your analog fader vector (~650ms on RTX 3060!) with
                             Riemannian `RELAX` manifold lock (`0%` sweet spot -> `100%` raw edge).

Strictly relative frontend URLs (`./api/...`), so it works identically at:
  - `http://<your-linux-host>:8769/`
  - `https://<your-host>/metapainter/` (behind nginx `/www` proxy, right next to `/hypertone/`!)

Usage:
    python3 visionary_creativity/metapainter_studio_server.py --host 0.0.0.0 --port 8769
"""
from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import sys
import threading
import time
from typing import Dict, List

import numpy as np
from PIL import Image
import torch
from diffusers import AutoPipelineForText2Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from visionary_creativity.run_stage25_subtractive_and_stereotypic_visions import encode_prompt_embeds
from visionary_creativity.run_stage29_true_latent_iad_and_long_vector import (
    build_anti_stock_visionary_embed,
    run_sd_turbo_denoising,
)

HTML_PATH = os.path.join(
    REPO_ROOT, "visionary_creativity", "results", "stage33_metapainter_mkiii", "metapainter_mkiii_instrument.html"
)

# Parallel-syntax borderless full-bleed CLIP basis anchors for G1..G6 (ZERO frame/room words!)
COMMUNITY_PROMPTS = [
    # G1 Chromatic Field
    "borderless macro close-up of luminous cobalt ultramarine and vermilion liquid pigment waves, deep atmospheric refraction, rich chiaroscuro depth",
    # G2 Asymmetric Flow
    "borderless macro close-up of serene glacial celadon mist and sculptural translucent alabaster currents, calm Nordic negative space",
    # G3 Nocturne Chiaroscuro
    "borderless macro close-up of deep obsidian indigo ocean abyss and glowing bioluminescent turquoise coral light, rich chiaroscuro depth",
    # G4 Etched Grain
    "borderless macro close-up of dramatic lampblack charcoal ink wash and carved ivory organic mycelium filaments, sculptural depth",
    # G5 Luminous Void
    "borderless macro close-up of quiet warm alabaster pearl veil and delicate sunlit molten gold mineral folds, extreme minimalism",
    # G6 Warm Prism
    "borderless macro close-up of radiant molten amber sienna and deep Prussian blue liquid silk vortices, luminous atmospheric depth",
]

CHEM_PROMPTS = {
    "coral": "borderless macro close-up of branching bioluminescent coral reef filigree and glowing translucent sculptural capillaries",
    "veins": "borderless macro close-up of delicate molten gold kintsugi mineral veins and fine sumi-e ink dendritic rivers in marble",
    "cells": "borderless macro close-up of translucent cellular botanical pearl blooms and luminous subsurface droplets in calm mist",
    "silk": "borderless macro close-up of sweeping marbled suminagashi liquid silk ribbons and optical glass fluid currents",
}

STOCK_PROMPT = (
    "generic corporate stock photograph, flat commercial studio lighting, boring everyday object on plain white background, stock photo"
)
SUBTRACT_PROMPT = (
    "borderless macro close-up of ultra-minimalist serene atmospheric mist, vast calm negative space, pure quiet tonal harmony"
)
PEAK_PROMPT = (
    "borderless macro close-up of sculptural thick impasto mineral relief texture, dramatic chiaroscuro light ridges, rich tactile depth"
)
HANDMADE_PROMPT = (
    "borderless macro close-up of organic hand-worked mineral pigment granulation, tactile raw linen tooth, subtle hand-crafted brushwork"
)


class MetapainterStudioEngine:
    def __init__(self, device: str = "auto", offline: bool = False):
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        print(f"[METAPAINTER STUDIO] Loading SD-Turbo on {self.device} ({dtype})...", flush=True)
        load_kwargs = dict(torch_dtype=dtype)
        if self.device == "cuda":
            load_kwargs["variant"] = "fp16"
        try:
            self.pipe = AutoPipelineForText2Image.from_pretrained(
                "stabilityai/sd-turbo", local_files_only=True, **load_kwargs
            ).to(self.device)
        except Exception:
            if offline:
                raise
            print("[METAPAINTER STUDIO] Local HF cache not found; downloading stabilityai/sd-turbo once...", flush=True)
            self.pipe = AutoPipelineForText2Image.from_pretrained(
                "stabilityai/sd-turbo", local_files_only=False, **load_kwargs
            ).to(self.device)

        self.pipe.set_progress_bar_config(disable=True)
        self.lock = threading.Lock()

        def _enc(txt: str) -> np.ndarray:
            return encode_prompt_embeds(self.pipe, txt)[0].float().cpu().numpy()

        self.e_comm = np.stack([_enc(p) for p in COMMUNITY_PROMPTS], axis=0)
        self.e_chem = {k: _enc(v) for k, v in CHEM_PROMPTS.items()}
        self.e_stock = _enc(STOCK_PROMPT)
        self.e_sub = _enc(SUBTRACT_PROMPT)
        self.e_peak = _enc(PEAK_PROMPT)
        self.e_hm = _enc(HANDMADE_PROMPT)
        print(f"[METAPAINTER STUDIO] Ready on {self.device}!", flush=True)

    @staticmethod
    def _norm_w(arr: List[float]) -> np.ndarray:
        w = np.maximum(np.asarray(arr, dtype=np.float64), 0.0)
        s = float(np.sum(w))
        return (w / s) if s > 1e-8 else np.full(len(w), 1.0 / len(w), dtype=np.float64)

    def _to_t(self, emb: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(emb).unsqueeze(0).to(device=self.device, dtype=self.pipe.unet.dtype)

    def synthesize(self, payload: Dict) -> Dict:
        t0 = time.time()
        hw = self._norm_w(payload.get("hostW", [0.1, 0.1, 0.9, 0.2, 0.1, 0.2]))
        nw = self._norm_w(payload.get("nestW", [0.8, 0.1, 0.1, 0.6, 0.1, 0.4]))
        nest_amt = float(np.clip(payload.get("nestAmt", 0.78), 0.0, 1.0))
        vis_r = float(np.clip(payload.get("visR", 0.82), 0.0, 1.0))
        stock = float(np.clip(payload.get("stock", 0.04), 0.0, 1.0))
        sub_peak = float(np.clip(payload.get("subPeak", 0.20), -1.0, 1.0))
        handmade = float(np.clip(payload.get("handmade", 0.65), 0.0, 1.0))
        relax = float(np.clip(payload.get("relax", 0.25), 0.0, 1.0))
        seed = int(payload.get("seed", 3301)) & 0x7FFFFFFF
        chem = str(payload.get("chem", "coral"))
        if chem not in self.e_chem:
            chem = "coral"

        # Riemannian / viable-manifold lock (`RELAX` = 0% -> keeps arbitrary slider combos cohesive!)
        # Sharpen Host/Nest mixtures softly when RELAX is low so uniform mud never forms.
        sharp = 1.0 + 1.35 * (1.0 - relax)
        hw_eff = self._norm_w((hw ** sharp).tolist())
        nw_eff = self._norm_w((nw ** sharp).tolist())
        nest_eff = nest_amt * (0.76 + 0.24 * relax)

        e_host_base = np.tensordot(hw_eff, self.e_comm, axes=(0, 0)).astype(np.float32)
        e_nest_base = (0.58 * np.tensordot(nw_eff, self.e_comm, axes=(0, 0)) + 0.42 * self.e_chem[chem]).astype(np.float32)

        if sub_peak < 0.0:
            w_s = min(0.42, -sub_peak * 0.42)
            e_host_base = (1.0 - w_s) * e_host_base + w_s * self.e_sub
        elif sub_peak > 0.0:
            w_p = min(0.38, sub_peak * 0.38)
            e_host_base = (1.0 - w_p) * e_host_base + w_p * self.e_peak
        if handmade > 0.1:
            w_h = 0.20 * handmade
            e_host_base = (1.0 - w_h) * e_host_base + w_h * self.e_hm

        if stock > 0.85:
            e_main = self.e_stock
            e_pock = self.e_stock
            eff_r = 0.0
        else:
            # At RELAX=0%, cap R_eff inside proven Stage 30 sweet spot [1.2, 2.35]; RELAX=100% -> up to 3.40!
            r_max = 2.35 + 1.05 * relax
            eff_r = float(np.clip(0.35 + (r_max - 0.35) * vis_r * (1.0 - 0.85 * stock), 0.15, r_max))
            e_main = build_anti_stock_visionary_embed(
                e_host_base,
                e_host_base,
                self.e_stock,
                vector_length_R=eff_r * 0.78,
                anti_stock_push=0.90 * (1.0 - stock),
            )
            e_pock = build_anti_stock_visionary_embed(
                e_host_base,
                e_nest_base,
                self.e_stock,
                vector_length_R=eff_r * (0.85 + 0.30 * nest_eff),
                anti_stock_push=0.95 * (1.0 - stock),
            )
            e_final = build_anti_stock_visionary_embed(
                0.65 * e_main + 0.35 * e_pock,
                0.60 * e_host_base + 0.40 * e_nest_base,
                self.e_stock,
                vector_length_R=eff_r * 0.72,
                anti_stock_push=0.85 * (1.0 - stock),
            )

        yy, xx = np.mgrid[0:64, 0:64].astype(np.float32) / 63.0
        ang = (seed % 360) * np.pi / 180.0
        wave = 0.5 + 0.5 * np.sin((xx * np.cos(ang) + yy * np.sin(ang)) * 5.2 + 0.9 * np.cos(yy * 4.1))
        pocket_np = np.clip(0.25 + 0.75 * wave, 0.0, 1.0).astype(np.float32)

        with self.lock:
            gen = torch.Generator(device=self.device).manual_seed(seed)
            z_T = torch.randn((1, 4, 64, 64), generator=gen, device=self.device, dtype=self.pipe.unet.dtype)
            if stock > 0.85:
                pe_s = self._to_t(e_main)
                img = run_sd_turbo_denoising(self.pipe, [pe_s] * 4, z_T, num_steps=4)
            else:
                pe_m = self._to_t(e_main)
                pe_p = self._to_t(e_pock)
                pe_f = self._to_t(e_final)
                pm_t = torch.from_numpy(pocket_np)[None, None, :, :].to(device=self.device, dtype=self.pipe.unet.dtype)
                img = run_sd_turbo_denoising(
                    self.pipe,
                    [pe_m, pe_m, pe_m, pe_f],
                    z_T,
                    pe_pocket_steps=[pe_p, pe_p, pe_p, pe_f],
                    pocket_mask_64=pm_t,
                    pocket_blend_weights=[0.78 * nest_eff, 0.82 * nest_eff, 0.65 * nest_eff, 0.0],
                    num_steps=4,
                )

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        elapsed_ms = int(round((time.time() - t0) * 1000))
        return {
            "image_data_url": f"data:image/png;base64,{b64}",
            "elapsed_ms": elapsed_ms,
            "effective_R": round(eff_r, 2),
            "relax": round(relax, 2),
            "seed": seed,
            "chem": chem,
        }


def load_or_build_html_bytes() -> bytes:
    if not os.path.exists(HTML_PATH):
        from visionary_creativity.build_metapainter_mkiii import build_mk3_webgl2_html
        build_mk3_webgl2_html()
    with open(HTML_PATH, "rb") as f:
        return f.read()


def make_handler(engine: MetapainterStudioEngine, html_bytes: bytes):
    class Handler(BaseHTTPRequestHandler):
        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            elif path.endswith("/api/health") or path == "/health":
                body = json.dumps({
                    "ok": True,
                    "engine": "METAPAINTER STUDIO MK.III",
                    "device": engine.device,
                    "model": "stabilityai/sd-turbo",
                }).encode("utf-8")
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if not (path.endswith("/api/synthesize") or path == "/synthesize"):
                self.send_response(404)
                self.end_headers()
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n) if n > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                out = engine.synthesize(payload)
                body = json.dumps(out).encode("utf-8")
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:
                body = json.dumps({"error": str(exc)}).encode("utf-8")
                self.send_response(500)
                self._cors()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, fmt, *args):
            print(f"[METAPAINTER HTTP] {self.address_string()} - {fmt % args}", flush=True)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="METAPAINTER STUDIO MK.III Local Linux /www Server")
    ap.add_argument("--host", default="0.0.0.0", help="Bind host (default 0.0.0.0)")
    ap.add_argument("--port", type=int, default=8769, help="Bind port (default 8769)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Torch device")
    ap.add_argument("--offline", action="store_true", help="Require local HF cache only")
    args = ap.parse_args()

    html_bytes = load_or_build_html_bytes()
    engine = MetapainterStudioEngine(device=args.device, offline=args.offline)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine, html_bytes))
    print(f"=== METAPAINTER STUDIO MK.III LIVE ON http://{args.host}:{args.port}/ ===", flush=True)
    print("  Open in Chrome directly or mount behind nginx `/metapainter/` (relative ./api/synthesize)!", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[METAPAINTER STUDIO] Shutting down cleanly.", flush=True)
        srv.server_close()


if __name__ == "__main__":
    main()
