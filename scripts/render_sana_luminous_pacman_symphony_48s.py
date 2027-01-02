"""
scripts/render_sana_luminous_pacman_symphony_48s.py
===================================================
16-core parallel renderer for SANA's **Luminous Positive-Light 2-Theme 48.000 s
Audio-Visual Loop** (`1,440` frames @ `30 fps`, `960x540` 16:9 H.264 + AAC 256 kbps),
EXACTLY SPHERE-SYNCHRONIZED to `sana_luminous_pacman_symphony_48s.wav`:

  - Exactly `N_SPHERES = 8` luminous golden spheres transiting at `10` cycles/48s
    -> **EXACTLY 1 sphere reaches `x = 0.000` (central golden wormhole ring) on
    EVERY SINGLE BEAT (`t = k * 0.600 s`, `k = 0..79`)**, matching the Pac-Man
    *waka-dot-chomp* chime to the millisecond!
  - Whenever a sphere crosses `x = 0.000`, the golden wormhole ring flashes
    bright sunlit white-gold with an expanding ripple ring!
  - Brighter sunlit-indigo / luminous golden radiance palette matching the
    increased Positive Light Vector!
"""

from __future__ import annotations

import colorsys
import math
import multiprocessing as mp
import pathlib
import subprocess
import sys
import time

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from san.recursive_universal.graphlan import build_recursive_solver_graphlan

_G = {}


def _init_shared():
    prog = build_recursive_solver_graphlan()
    n = len(prog.nodes)
    A_dir = np.zeros((n, n), dtype=float)
    edges = []
    for node in prog.nodes:
        for src in node.args:
            if 0 <= src < n and src != node.nid:
                A_dir[src, node.nid] = 1.0
                edges.append((src, node.nid))
    A_dir[9, 2] = 1.0
    edges.append((9, 2))
    A_sym = np.maximum(A_dir, A_dir.T)
    deg = A_sym.sum(axis=1)
    Theta = 2.0 * math.pi * 0.25 * (A_dir - A_dir.T)
    H_mag = np.diag(deg) - A_sym * np.exp(1j * Theta)
    _, vecs = np.linalg.eigh(H_mag)
    z1 = vecs[:, 0].copy()
    z2 = vecs[:, 1].copy()
    norms = np.sqrt(np.abs(z1) ** 2 + np.abs(z2) ** 2) + 1e-12

    phi = (1.0 + math.sqrt(5.0)) / 2.0
    pverts = np.array([
        [-1,  phi, 0], [ 1,  phi, 0], [-1, -phi, 0], [ 1, -phi, 0],
        [ 0, -1,  phi], [ 0,  1,  phi], [ 0, -1, -phi], [ 0,  1, -phi],
        [ phi, 0, -1], [ phi, 0,  1], [-phi, 0, -1], [-phi, 0,  1],
    ], dtype=float)
    pverts /= np.linalg.norm(pverts[0])
    pedges = [(i, j) for i in range(len(pverts)) for j in range(i + 1, len(pverts)) if np.linalg.norm(pverts[i] - pverts[j]) < 1.15]

    shells_spec = [
        (0, math.radians(60.0), 42, 60, 0.86),
        (1, math.radians(42.0), 34, 56, 0.92),
        (2, math.radians(24.0), 26, 52, 1.00),
    ]
    shell_fibers = []
    for s_idx, eta, n_fib, n_pts, arc_frac in shells_spec:
        c_eta, s_eta = math.cos(eta), math.sin(eta)
        t_fib = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=True)
        for k in range(n_fib):
            phi_frac = k / n_fib
            if phi_frac > arc_frac:
                continue
            ph = 2.0 * math.pi * phi_frac + 0.35 * s_idx
            c1 = c_eta * np.exp(1j * (0.5 * ph))
            c2 = s_eta * np.exp(-1j * (0.5 * ph))
            shell_fibers.append((s_idx, phi_frac, c1 * np.exp(1j * t_fib), c2 * np.exp(1j * t_fib)))

    _G["graph_edges"] = edges
    _G["z1"] = z1 / norms
    _G["z2"] = z2 / norms
    _G["pverts"] = pverts
    _G["pedges"] = pedges
    _G["shell_fibers"] = shell_fibers
    _G["xs_bridge"] = np.linspace(-0.98, 0.98, 84)
    _G["thread_angles"] = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    _G["wh_ring_t"] = np.linspace(0.0, 2.0 * math.pi, 64)


def _s3_to_r3(w1, w2, alpha, beta):
    x1, x2, x3, x4 = w1.real, w1.imag, w2.real, w2.imag
    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)
    u1 = ca * x1 - sa * x4
    u4 = sa * x1 + ca * x4
    u2 = cb * x2 - sb * x3
    u3 = sb * x2 + cb * x3
    denom = np.maximum(1.30 - u4, 0.26)
    return u1 / denom, u2 / denom, u3 / denom


def _proj2d(X, Y, Z, el, az):
    ce, se = math.cos(el), math.sin(el)
    ca, sa = math.cos(az), math.sin(az)
    x1 = ca * X - sa * Y
    y1 = sa * X + ca * Y
    return x1, ce * y1 - se * Z, se * y1 + ce * Z


def _shell_color(shell_idx, phi_frac, d_norm, alpha_scale):
    # Slightly more radiant, luminous jewel tones matching Positive Light Vector!
    if shell_idx == 0:
        hue = 0.54 + 0.24 * (0.5 - 0.5 * math.cos(2.0 * math.pi * phi_frac))
        sat, val, alp = 0.68, 0.52 + 0.48 * d_norm, (0.38 + 0.56 * d_norm) * alpha_scale
    elif shell_idx == 1:
        hue = 0.29 + 0.14 * (0.5 + 0.5 * math.sin(2.0 * math.pi * phi_frac))
        sat, val, alp = 0.68, 0.50 + 0.50 * d_norm, (0.44 + 0.52 * d_norm) * alpha_scale
    else:
        hue = (0.12 - 0.17 * (0.5 - 0.5 * math.cos(2.0 * math.pi * phi_frac))) % 1.0
        sat, val, alp = 0.76, 0.56 + 0.44 * d_norm, (0.50 + 0.48 * d_norm) * alpha_scale
    r, g, b = colorsys.hsv_to_rgb(hue, sat, min(val, 1.0))
    return (r, g, b, max(0.0, min(alp, 0.96)))


def _render_chunk(args):
    f_start, f_end, n_frames, width_px, height_px = args
    dpi = 120
    BG_HEX = "#10172A"  # Warmer sunlit twilight-indigo for positive light lift!
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    fig.patch.set_facecolor(BG_HEX)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_facecolor(BG_HEX)

    z1, z2 = _G["z1"], _G["z2"]
    n_nodes = len(z1)
    graph_edges = _G["graph_edges"]
    pverts, pedges = _G["pverts"], _G["pedges"]
    shell_fibers = _G["shell_fibers"]
    xs_bridge = _G["xs_bridge"]
    thread_angles = _G["thread_angles"]
    wh_ring_t = _G["wh_ring_t"]
    cycle_nodes = {2, 5, 6, 7, 9}
    cycle_edges = {(2, 5), (5, 6), (6, 7), (7, 9), (9, 2)}

    CX_L, CX_R, CY = -1.04, 1.04, 0.14
    out_bytes = []

    for f in range(f_start, f_end):
        u = f / n_frames            # exact [0, 1) over 48.000 s
        ang = 2.0 * math.pi * u
        ang4 = 4.0 * ang

        w1 = 0.50 + 0.33 * math.cos(ang)
        w2 = 1.0 - w1
        flow_vel = math.sin(ang)
        activity = abs(flow_vel)

        # EXACT 100 BPM beat phase (80 beats = 80 wormhole sphere crossings!)
        beat_phase = (u * 80.0) % 1.0
        beat_pulse = math.exp(-beat_phase * 5.5)
        chomp_flash = math.exp(-beat_phase * 9.0) * activity  # sharp bright ring flash on dot-chomp!

        az_l = ang4 + math.radians(20.0)
        el_l = math.radians(22.0 + 10.0 * math.sin(ang4))
        alpha_r = math.radians(26.0 + 8.0 * math.sin(2.0 * ang))
        beta_r = math.radians(15.0 + 5.0 * math.cos(2.0 * ang))
        az_r = math.radians(32.0 + 28.0 * math.sin(2.0 * ang))
        el_r = math.radians(24.0 + 10.0 * math.cos(2.0 * ang))
        theta_l = ang4 + math.radians(42.0)

        ax.cla()
        ax.set_facecolor(BG_HEX)

        sc_l = 0.58 + 0.44 * w1 + 0.018 * beat_pulse * w1
        sc_r = 0.58 + 0.44 * w2 + 0.012 * beat_pulse * w2
        lum_l = 0.42 + 0.58 * w1
        lum_r = 0.42 + 0.58 * w2

        # 0. Subtle Radiant Sunlight Ambient Halo (Positive Light Vector!)
        ax.fill(1.9 * np.cos(wh_ring_t), 0.95 * np.sin(wh_ring_t) + CY,
                color="#FFE599", alpha=0.028 + 0.022 * activity, zorder=0)

        # 1. Central Golden Kintsugi Wormhole Bridge + Expanding Chomp Ripple Ring!
        for rad_g, alp_g in [(0.48, 0.055), (0.28, 0.105), (0.15, 0.175)]:
            scale_g = 0.88 + 0.34 * activity + 0.14 * chomp_flash
            ax.fill(rad_g * scale_g * np.cos(wh_ring_t), rad_g * scale_g * np.sin(wh_ring_t) + CY,
                    color="#FFD966", alpha=min(0.45, alp_g * (0.58 + 0.82 * activity + 0.45 * chomp_flash)), zorder=1)

        throat_waist = 0.105 + 0.068 * activity
        for phi0 in thread_angles:
            phi_cur = phi0 + 2.0 * ang
            r_env = throat_waist * np.sqrt(1.0 + 16.0 * (xs_bridge ** 2)) * np.clip(1.0 - 0.35 * (xs_bridge ** 4), 0.3, 1.0)
            ys_t = CY + r_env * np.sin(phi_cur + 1.4 * xs_bridge) * 0.58
            zs_t = np.cos(phi_cur + 1.4 * xs_bridge)
            alp_t = (0.16 + 0.24 * (0.5 + 0.5 * float(zs_t.mean()))) * (0.56 + 0.65 * activity)
            ax.plot(xs_bridge, ys_t, color="#FFDC73", alpha=min(0.85, alp_t), lw=1.1, zorder=2)

        # Expanding golden ripple pulse emitted at the EXACT beat a sphere crosses x = 0!
        if activity > 0.12 and beat_phase < 0.65:
            rip_r = 0.065 + 0.24 * beat_phase
            rip_y = (throat_waist * 1.18) + 0.26 * beat_phase
            rip_a = max(0.0, (1.0 - beat_phase / 0.65) ** 1.5) * 0.62 * activity
            ax.plot(rip_r * np.cos(wh_ring_t), rip_y * np.sin(wh_ring_t) + CY,
                    color="#FFF6CC", alpha=rip_a, lw=1.8, zorder=6)

        # Central Wormhole Aperture Ring (flashes bright white-gold on every Pac-Man dot crossing!)
        ring_col = "#FFF8D6" if chomp_flash > 0.35 else "#FFE58F"
        ax.plot(0.068 * np.cos(wh_ring_t), (throat_waist * 1.18) * np.sin(wh_ring_t) + CY,
                color=ring_col, alpha=min(1.0, 0.54 + 0.38 * activity + 0.25 * chomp_flash),
                lw=2.1 + 1.4 * chomp_flash, zorder=6)

        # EXACTLY 8 spheres * 10 cycles = 80 crossings -> 1 sphere hits x=0.000 at EVERY beat!
        if activity > 0.06:
            n_pkts = 8
            for pk in range(n_pkts):
                # At u = k/80: 10*u = k/8 -> pk/8 +/- 10*u + 0.5 == 0.5 (mod 1) -> xp == 0.000!
                base_phase = (pk / n_pkts + (10.0 * u if flow_vel >= 0 else -10.0 * u) + 0.5) % 1.0
                xp = -0.92 + 1.84 * base_phase
                phi_p = thread_angles[pk % 8] + 2.0 * ang
                r_p = throat_waist * math.sqrt(1.0 + 16.0 * xp * xp) * max(0.3, 1.0 - 0.35 * (xp ** 4))
                yp = CY + r_p * math.sin(phi_p + 1.4 * xp) * 0.58
                ef = math.sin(math.pi * base_phase)
                # Bright radiant flash when sphere is right inside the wormhole throat (|xp| < 0.09)
                near_center = math.exp(-(xp / 0.10) ** 2)
                sz_p = (46 + 52 * near_center) * (0.65 + 0.55 * ef)
                ax.scatter([xp], [yp], s=sz_p * 2.1, color="#FFE899", alpha=min(0.45, 0.30 * near_center * activity), zorder=14)
                ax.scatter([xp], [yp], s=sz_p, color="#FFFFFF" if near_center > 0.55 else "#FFF3BF",
                           edgecolors="#F0B429", linewidths=0.9, alpha=min(1.0, ef * 1.4 * activity), zorder=15)

        # 2. Left Engine: Discrete GraphLan Crystal (L1 □ — Theme L)
        px_p, py_p, pz_p = _proj2d(pverts[:, 0], pverts[:, 1], pverts[:, 2], el_l, az_l)
        px_p = CX_L + px_p * (0.62 * sc_l)
        py_p = CY + py_p * (0.62 * sc_l)
        p_segs, p_cols, p_lws, p_zs = [], [], [], []
        for i, j in pedges:
            zm = 0.5 * (pz_p[i] + pz_p[j])
            dn = float(np.clip((zm + 1.2) / 2.4, 0.24, 1.0))
            p_segs.append([(px_p[i], py_p[i]), (px_p[j], py_p[j])])
            p_zs.append(float(zm))
            p_cols.append((0.60 + 0.38 * dn, 0.76 + 0.22 * dn, 0.92 + 0.08 * dn, (0.26 + 0.50 * dn) * lum_l))
            p_lws.append(0.9 + 0.95 * dn)
        po = np.argsort(p_zs)
        ax.add_collection(LineCollection([p_segs[i] for i in po], colors=[p_cols[i] for i in po], linewidths=[p_lws[i] for i in po], capstyle="round", zorder=4))
        ax.scatter(px_p, py_p, s=18 * sc_l, color="#D6E8FF", alpha=0.72 * lum_l, zorder=5)

        npts = []
        for idx in range(n_nodes):
            X0, Y0, Z0 = _s3_to_r3(z1[idx] * np.exp(1j * theta_l), z2[idx] * np.exp(1j * theta_l), math.radians(26.0), math.radians(15.0))
            px0, py0, pz0 = _proj2d(X0, Y0, Z0, el_l, az_l * 0.5)
            npts.append((CX_L + float(px0) * (0.37 * sc_l), CY + float(py0) * (0.37 * sc_l), float(pz0)))

        for u_i, v_i in graph_edges:
            x1, y1, _ = npts[u_i]
            x2, y2, _ = npts[v_i]
            is_cyc = (u_i, v_i) in cycle_edges or (v_i, u_i) in cycle_edges
            if is_cyc:
                ax.plot([x1, x2], [y1, y2], color="#FFE066", alpha=(0.18 + 0.12 * beat_pulse) * lum_l, lw=8.4, solid_capstyle="round", zorder=7)
                ax.plot([x1, x2], [y1, y2], color=BG_HEX, alpha=0.82, lw=4.8, solid_capstyle="round", zorder=8)
                ax.plot([x1, x2], [y1, y2], color="#FFE27A", alpha=min(1.0, lum_l + 0.15), lw=2.5 * (0.76 + 0.34 * w1), solid_capstyle="round", zorder=9)
            else:
                ax.plot([x1, x2], [y1, y2], color=BG_HEX, alpha=0.78, lw=3.8, solid_capstyle="round", zorder=7)
                ax.plot([x1, x2], [y1, y2], color="#F2F8FF", alpha=lum_l, lw=1.75 * (0.76 + 0.34 * w1), solid_capstyle="round", zorder=8)

        for idx, (px, py, _) in enumerate(npts):
            is_cyc = idx in cycle_nodes
            sz = (58 if is_cyc else 42) * (0.66 + 0.50 * w1 + 0.09 * beat_pulse * w1)
            ax.scatter([px], [py], s=sz * 2.0, color=BG_HEX, zorder=10)
            ax.scatter([px], [py], s=sz, color="#FFEB99" if is_cyc else "#FFFFFF",
                       edgecolors="#E6A930" if is_cyc else "#7AB3F0", linewidths=1.0, alpha=min(1.0, lum_l + 0.15), zorder=11)

        # 3. Right Engine: Continuous Math / Nested Hopf Dual (L2 ○ — Theme R)
        segs_r, cols_r, lws_r, zs_r = [], [], [], []
        for s_idx, phi_frac, w1_f, w2_f in shell_fibers:
            X, Y, Z = _s3_to_r3(w1_f, w2_f, alpha_r, beta_r)
            px, py, pz = _proj2d(X, Y, Z, el_r, az_r)
            px = CX_R + px * (0.31 * sc_r)
            py = CY + py * (0.31 * sc_r)
            z_mean = float(np.mean(pz))
            d_norm = float(np.clip((z_mean + 1.8) / 3.6, 0.16, 1.0))
            segs_r.append(np.column_stack([px, py]))
            cols_r.append(_shell_color(s_idx, phi_frac, d_norm, lum_r))
            lws_r.append((1.25 + 1.05 * d_norm) * (0.74 + 0.34 * w2))
            zs_r.append(z_mean)
        order_r = np.argsort(zs_r)
        ax.add_collection(LineCollection(
            [segs_r[i] for i in order_r], colors=[cols_r[i] for i in order_r],
            linewidths=[lws_r[i] for i in order_r], capstyle="round", zorder=6,
        ))

        # 4. Crisp Typographic Chrome + 4 Luminous Movement Captions
        ax.text(CX_L, 0.90, "DISCRETE GRAPH  (L1 □)", ha="center", va="center",
                fontsize=8.6, color="#E2EEFF", alpha=min(1.0, 0.52 + 0.48 * w1), fontweight="medium")
        ax.text(0.0,  0.90, "WORMHOLE  (□ ⋈ ○)", ha="center", va="center",
                fontsize=8.4, color="#FFE680", alpha=min(1.0, 0.52 + 0.48 * activity + 0.18 * chomp_flash), fontweight="medium")
        ax.text(CX_R, 0.90, "CONTINUOUS MATH  (L2 ○)", ha="center", va="center",
                fontsize=8.6, color="#E2EEFF", alpha=min(1.0, 0.52 + 0.48 * w2), fontweight="medium")

        t_sec = u * 48.0
        if t_sec < 12.0:
            mov_title, mov_col = "I · SUNLIT LATTICE  (THEME L)", "#C7DEFF"
            mov_alpha = min(1.0, t_sec / 0.8) * min(1.0, (12.0 - t_sec) / 0.8)
        elif t_sec < 24.0:
            mov_title, mov_col = "II · GOLDEN WORMHOLE SURGE  (SYNCED CROSSINGS)", "#FFE580"
            mov_alpha = min(1.0, (t_sec - 12.0) / 0.8) * min(1.0, (24.0 - t_sec) / 0.8)
        elif t_sec < 36.0:
            mov_title, mov_col = "III · RADIANT COUNTERPOINT  (THEME L + THEME R)", "#D2FFE8"
            mov_alpha = min(1.0, (t_sec - 24.0) / 0.8) * min(1.0, (36.0 - t_sec) / 0.8)
        else:
            mov_title, mov_col = "IV · LUMINOUS RETURN & ETERNAL DAWN", "#FFE8B3"
            mov_alpha = min(1.0, (t_sec - 36.0) / 0.8) * min(1.0, (48.0 - t_sec) / 0.8)

        ax.text(0.0, -0.52, mov_title, ha="center", va="center",
                fontsize=7.6, color=mov_col, alpha=0.88 * max(0.0, mov_alpha), fontweight="medium")

        bar_y = -0.66
        bar_w = 0.72
        ax.plot([-bar_w, bar_w], [bar_y, bar_y], color="#304060", lw=2.2, solid_capstyle="round", zorder=12)
        ax.plot([0.0, 0.0], [bar_y - 0.028, bar_y + 0.028], color="#6A80A8", lw=1.1, zorder=12)
        bx = (w2 - w1) * (bar_w * 0.82)
        ax.plot([0.0, bx], [bar_y, bar_y], color="#9CC5FF" if bx < 0 else "#7CE8C8", lw=3.2, solid_capstyle="round", zorder=13)
        ax.scatter([bx], [bar_y], s=58, color="#FFF3B8", edgecolors="#F0B429", linewidths=1.2, zorder=14)
        ax.text(-bar_w - 0.06, bar_y, f"L1  {int(round(100*w1)):d}%", ha="right", va="center", fontsize=7.6, color="#B2C7E5")
        ax.text( bar_w + 0.06, bar_y, f"{int(round(100*w2)):d}%  L2", ha="left",  va="center", fontsize=7.6, color="#B2C7E5")
        ax.text(0.0, -0.86, "S  A  N  A", ha="center", va="center", fontsize=22.5, fontweight="light", color="#F8FAFC")

        ax.set_xlim(-1.92, 1.92)
        ax.set_ylim(-1.08, 1.08)
        ax.set_aspect("equal")
        ax.axis("off")

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        out_bytes.append(buf.tobytes())

    plt.close(fig)
    return out_bytes


def main():
    t0 = time.time()
    art_dir = pathlib.Path("/home/agy/.gemini/antigravity-cli/brain/5543c501-f96e-40fe-8ebb-74a6169f4217")
    wav_path = art_dir / "sana_luminous_pacman_symphony_48s.wav"
    mp4_path = art_dir / "sana_luminous_pacman_symphony_48s_loop.mp4"
    qa_path  = art_dir / "sana_luminous_pacman_symphony_48s_qa.png"

    n_frames, fps, w, h, n_workers = 1440, 30, 960, 540, 16
    _init_shared()
    chunk_sz = (n_frames + n_workers - 1) // n_workers
    tasks = [(i * chunk_sz, min((i + 1) * chunk_sz, n_frames), n_frames, w, h)
             for i in range(n_workers) if i * chunk_sz < n_frames]

    ctx = mp.get_context("fork")
    with ctx.Pool(n_workers) as pool:
        chunks = pool.map(_render_chunk, tasks)

    all_raw = [frame for ch in chunks for frame in ch]
    assert len(all_raw) == n_frames

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "256k",
        "-shortest", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for fb in all_raw:
        proc.stdin.write(fb)
    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr else b""
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{err.decode(errors='ignore')}")

    # 2x2 QA contact sheet (exact crossing beats: 0:03, 0:18, 0:27, 0:42!)
    qa_idx = [90, 540, 810, 1260]
    imgs = [Image.fromarray(np.frombuffer(all_raw[i], dtype=np.uint8).reshape(h, w, 3)) for i in qa_idx]
    sheet = Image.new("RGB", (w * 2, h * 2), (16, 23, 42))
    sheet.paste(imgs[0], (0, 0))
    sheet.paste(imgs[1], (w, 0))
    sheet.paste(imgs[2], (0, h))
    sheet.paste(imgs[3], (w, h))
    sheet.save(qa_path)

    dt = time.time() - t0
    print(f"Rendered & muxed Luminous 2-Theme Pac-Man Symphony ({n_frames} frames @ {fps}fps) "
          f"in {dt:.1f}s -> {mp4_path.name} ({mp4_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
