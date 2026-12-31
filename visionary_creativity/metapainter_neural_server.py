#!/usr/bin/env python3
"""
Local Live RTX 3060 SD-Turbo Neural Synthesis Server for `METAPAINTER MK.III`

Wires the exact analog fader vector from `metapainter_mkiii_instrument.html`
(`hostW[6]`, `nestW[6]`, `nestAmt`, `visR`, `stock`, `subPeak`, `handmade`, `seed`, `chem`)
directly into Stage 29's **Norm-Preserving Anti-Stock Spherical Extrapolation** and
**Unified-Medium Latent Context-Split IAD** inside `stabilityai/sd-turbo` (~0.35s/frame)!

ZERO pre-baked PNGs! ZERO static stock overlays! Every click of `⚡ LOCAL SD-TURBO` or
`⚡ NEURAL SNAP` in METAPAINTER MK.III synthesizes a genuinely NEW 512x512 visionary painting
live on your GPU.

Usage:
    python3 visionary_creativity/metapainter_neural_server.py --port 8765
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

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from visionary_creativity.run_stage25_subtractive_and_stereotypic_visions import encode_prompt_embeds
from visionary_creativity.run_stage29_true_latent_iad_and_long_vector import (
    build_anti_stock_visionary_embed,
    run_sd_turbo_denoising,
)


# Parallel-syntax full-bleed CLIP basis anchors for G1..G6 (ZERO "gallery"/"frame"/"room" words!)
COMMUNITY_PROMPTS = [
    # G1 Chromatic Field
    "borderless macro close-up photography of luminous cobalt ultramarine and vermilion liquid pigment waves, deep atmospheric refraction, rich chiaroscuro depth",
    # G2 Asymmetric Flow
    "borderless macro close-up photography of serene glacial celadon mist and sculptural translucent alabaster currents, calm Nordic negative space",
    # G3 Nocturne Chiaroscuro
    "borderless macro close-up photography of deep obsidian indigo ocean abyss and glowing bioluminescent turquoise coral light, rich chiaroscuro depth",
    # G4 Etched Grain
    "borderless macro close-up photography of dramatic lampblack charcoal ink wash and carved ivory organic mycelium filaments, sculptural depth",
    # G5 Luminous Void
    "borderless macro close-up photography of quiet warm alabaster pearl veil and delicate sunlit molten gold mineral folds, extreme minimalism",
    # G6 Warm Prism
    "borderless macro close-up photography of radiant molten amber sienna and deep Prussian blue liquid silk vortices, luminous atmospheric depth",
]

CHEM_PROMPTS = {
    "coral": "full-bleed edge-to-edge borderless macro organic branching bioluminescent coral reef filigree and glowing translucent sculptural capillaries",
    "veins": "full-bleed edge-to-edge borderless macro delicate molten gold kintsugi mineral veins and fine sumi-e ink dendritic rivers in marble",
    "cells": "full-bleed edge-to-edge borderless macro translucent cellular botanical pearl blooms and luminous subsurface droplets in calm mist",
    "silk": "full-bleed edge-to-edge borderless macro sweeping marbled suminagashi liquid silk ribbons and optical glass fluid currents",
}

STOCK_PROMPT = (
    "generic corporate stock photograph, flat commercial studio lighting, boring everyday object on plain white background, stock photo"
)
SUBTRACT_PROMPT = (
    "full-bleed edge-to-edge borderless ultra-minimalist serene atmospheric mist, vast calm negative space, pure quiet tonal harmony"
)
PEAK_PROMPT = (
    "full-bleed edge-to-edge borderless sculptural thick impasto mineral relief texture, dramatic chiaroscuro light ridges, rich tactile depth"
)
HANDMADE_PROMPT = (
    "full-bleed edge-to-edge borderless organic hand-worked mineral pigment granulation, tactile raw linen tooth, subtle hand-crafted brushwork"
)


class MetapainterNeuralEngine:
    def __init__(self, device: str = "cuda"):
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        print(f"[METAPAINTER NEURAL] Loading local SD-Turbo on {self.device} ({dtype})...", flush=True)
        self.pipe = AutoPipelineForText2Image.from_pretrained(
            "stabilityai/sd-turbo",
            torch_dtype=dtype,
            variant="fp16" if self.device == "cuda" else None,
            local_files_only=True,
        ).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.lock = threading.Lock()

        # Pre-encode all continuous CLIP token bases once (~0.4s total)
        def _enc(txt: str) -> np.ndarray:
            return encode_prompt_embeds(self.pipe, txt)[0].float().cpu().numpy()

        self.e_comm = np.stack([_enc(p) for p in COMMUNITY_PROMPTS], axis=0)  # (6, 77, 1024)
        self.e_chem = {k: _enc(v) for k, v in CHEM_PROMPTS.items()}
        self.e_stock = _enc(STOCK_PROMPT)
        self.e_sub = _enc(SUBTRACT_PROMPT)
        self.e_peak = _enc(PEAK_PROMPT)
        self.e_hm = _enc(HANDMADE_PROMPT)
        print("[METAPAINTER NEURAL] Ready! Listening for live METAPAINTER MK.III fader vectors.", flush=True)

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
        seed = int(payload.get("seed", 3301)) & 0x7FFFFFFF
        chem = str(payload.get("chem", "coral"))
        if chem not in self.e_chem:
            chem = "coral"

        # 1. Continuous CLIP interpolation across G1..G6 for Layer A (Host) and Layer B (Nest)
        e_host_base = np.tensordot(hw, self.e_comm, axes=(0, 0)).astype(np.float32)
        e_nest_base = (0.58 * np.tensordot(nw, self.e_comm, axes=(0, 0)) + 0.42 * self.e_chem[chem]).astype(np.float32)

        # Modulate with Subtractive <-> 3D Relief Peak + HAND-MADE! tactile vector
        if sub_peak < 0.0:
            w_s = min(0.45, -sub_peak * 0.45)
            e_host_base = (1.0 - w_s) * e_host_base + w_s * self.e_sub
        elif sub_peak > 0.0:
            w_p = min(0.40, sub_peak * 0.40)
            e_host_base = (1.0 - w_p) * e_host_base + w_p * self.e_peak
        if handmade > 0.1:
            w_h = 0.22 * handmade
            e_host_base = (1.0 - w_h) * e_host_base + w_h * self.e_hm

        # 2. Apply Stage 29 Norm-Preserving Anti-Stock Spherical Extrapolation!
        if stock > 0.85:
            e_main = self.e_stock
            e_pock = self.e_stock
            eff_r = 0.0
        else:
            eff_r = 0.25 + 2.35 * vis_r * (1.0 - 0.85 * stock)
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
                vector_length_R=eff_r * (0.85 + 0.35 * nest_amt),
                anti_stock_push=0.95 * (1.0 - stock),
            )
            e_final = build_anti_stock_visionary_embed(
                0.65 * e_main + 0.35 * e_pock,
                0.60 * e_host_base + 0.40 * e_nest_base,
                self.e_stock,
                vector_length_R=eff_r * 0.72,
                anti_stock_push=0.85 * (1.0 - stock),
            )

        # 3. Build smooth 64x64 organic pocket mask so A (Host) and B (Nest) weave inside shared UNet physics!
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
                # Unified-Medium Latent Context-Split IAD: steps 0-2 split Host vs Nest pockets, step 3 unifies lighting!
                img = run_sd_turbo_denoising(
                    self.pipe,
                    [pe_m, pe_m, pe_m, pe_f],
                    z_T,
                    pe_pocket_steps=[pe_p, pe_p, pe_p, pe_f],
                    pocket_mask_64=pm_t,
                    pocket_blend_weights=[0.78 * nest_amt, 0.82 * nest_amt, 0.65 * nest_amt, 0.0],
                    num_steps=4,
                )

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        elapsed_ms = int(round((time.time() - t0) * 1000))
        return {
            "image_data_url": f"data:image/png;base64,{b64}",
            "elapsed_ms": elapsed_ms,
            "effective_R": round(eff_r, 3),
            "seed": seed,
            "chem": chem,
        }


def make_handler(engine: MetapainterNeuralEngine):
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
            if self.path == "/health":
                body = json.dumps({"ok": True, "device": engine.device, "model": "stabilityai/sd-turbo"}).encode()
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self._cors()
                self.end_headers()

        def do_POST(self):
            if self.path != "/synthesize":
                self.send_response(404)
                self._cors()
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
            print(f"[HTTP] {self.address_string()} - {fmt % args}", flush=True)

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Local SD-Turbo Neural Synthesis Server for METAPAINTER MK.III")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    engine = MetapainterNeuralEngine(device=args.device)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[METAPAINTER NEURAL] Serving POST http://{args.host}:{args.port}/synthesize", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[METAPAINTER NEURAL] Shutting down cleanly.", flush=True)
        srv.server_close()


if __name__ == "__main__":
    main()
