"""
scripts/generate_sana_wormhole_slow_loop.py
===========================================
Renders a slow, hypnotic 14.0-second seamless infinite-loop animation (420 frames
@ 30 fps, MP4 + GIF) focused squarely on the **TRANSFORMATION ITSELF**:
how SANA's Discrete GraphLan Crystal (L1 □) literally unfolds vertex-by-vertex
through the golden Kintsugi wormhole throat into the Continuous Sculpted Nested
Hopf Fibration (L2 ○), and slowly condenses back into the exact discrete crystal!

Schedule (14.0 s = 420 frames, zero cut back to frame 0):
  - 0.0s - 1.8s (13%): Hold STATE I — Pure Discrete GraphLan Crystal (L1 □)
  - 1.8s - 6.4s (33%): SLOW TRANSFORMATION (4.6s!) — Wormhole throat opens;
                       each discrete vertex slowly emits symmetric S^1 Hopf arcs
                       that sweep out Villarceau circles and blossom into the 3
                       iridescent nested Hopf shells!
  - 6.4s - 8.2s (13%): Hold STATE II — Pure Continuous Nested Hopf Dual (L2 ○)
  - 8.2s - 13.6s (39%): SLOW INVERSE TRANSFORMATION (5.4s!) — Continuous fibers
                        draw slowly back through the glowing golden wormhole throat,
                        condensing cleanly back onto the 10 exact GraphLan vertices!
  - 13.6s - 14.0s (2%): Crisp re-lock to Frame 0 (seamless eternal S^1 loop).
"""

from __future__ import annotations

import colorsys
import math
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


def _compute_sana_eigenstate():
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
    return prog, edges, z1 / norms, z2 / norms


def _s3_to_r3(w1: np.ndarray, w2: np.ndarray, alpha: float, beta: float):
    x1, x2, x3, x4 = w1.real, w1.imag, w2.real, w2.imag
    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)
    u1 = ca * x1 - sa * x4
    u4 = sa * x1 + ca * x4
    u2 = cb * x2 - sb * x3
    u3 = sb * x2 + cb * x3
    denom = np.maximum(1.30 - u4, 0.26)
    return u1 / denom, u2 / denom, u3 / denom


def _proj2d(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, el: float, az: float):
    ce, se = math.cos(el), math.sin(el)
    ca, sa = math.cos(az), math.sin(az)
    x1 = ca * X - sa * Y
    y1 = sa * X + ca * Y
    return x1, ce * y1 - se * Z, se * y1 + ce * Z


def _smootherstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def _morph_schedule_slow(u: float) -> float:
    """
    Slow, transformation-centered periodic schedule s(u) in [0, 1]:
      [0.00, 0.12]: Hold State I (1.7s)
      [0.12, 0.46]: SLOW forward wormhole transformation (4.8s!)
      [0.46, 0.58]: Hold State II (1.7s)
      [0.58, 0.96]: SLOW inverse wormhole transformation (5.3s!)
      [0.96, 1.00]: Smooth lock onto Frame 0 (0.5s)
    """
    if u < 0.12:
        return 0.0
    if u < 0.46:
        return _smootherstep((u - 0.12) / 0.34)
    if u < 0.58:
        return 1.0
    if u < 0.96:
        return 1.0 - _smootherstep((u - 0.58) / 0.38)
    return 0.0


def _shell_color(shell_idx: int, phi_frac: float, d_norm: float, alpha_scale: float):
    if shell_idx == 0:
        hue = 0.55 + 0.25 * (0.5 - 0.5 * math.cos(2.0 * math.pi * phi_frac))
        sat, val, alp = 0.74, 0.44 + 0.54 * d_norm, (0.36 + 0.56 * d_norm) * alpha_scale
    elif shell_idx == 1:
        hue = 0.31 + 0.14 * (0.5 + 0.5 * math.sin(2.0 * math.pi * phi_frac))
        sat, val, alp = 0.72, 0.42 + 0.54 * d_norm, (0.42 + 0.52 * d_norm) * alpha_scale
    else:
        hue = (0.12 - 0.19 * (0.5 - 0.5 * math.cos(2.0 * math.pi * phi_frac))) % 1.0
        sat, val, alp = 0.80, 0.48 + 0.50 * d_norm, (0.48 + 0.48 * d_norm) * alpha_scale
    r, g, b = colorsys.hsv_to_rgb(hue, sat, min(val, 1.0))
    return (r, g, b, max(0.0, min(alp, 0.96)))


def _wormhole_pinch(nx: np.ndarray, ny: np.ndarray, throat_strength: float, swirl_dir: float):
    if throat_strength <= 1e-4:
        return nx, ny
    dx = nx
    dy = ny - 0.12
    r = np.sqrt(dx * dx + dy * dy) + 1e-6
    pinch = 1.0 - 0.32 * throat_strength * np.exp(-0.88 * r * r)
    twist = swirl_dir * 0.58 * throat_strength * np.exp(-0.82 * r * r)
    ct, st = np.cos(twist), np.sin(twist)
    return (dx * ct - dy * st) * pinch, (dx * st + dy * ct) * pinch + 0.12


def render_slow_loop(out_dir: pathlib.Path, n_frames: int = 420, fps: int = 30, size_px: int = 720) -> None:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    prog, edges, z1, z2 = _compute_sana_eigenstate()
    n_nodes = len(prog.nodes)
    cycle_nodes = {2, 5, 6, 7, 9}
    cycle_edges = {(2, 5), (5, 6), (6, 7), (7, 9), (9, 2)}

    shells_spec = [
        (0, math.radians(60.0), 46, 72, 0.86),
        (1, math.radians(42.0), 36, 68, 0.92),
        (2, math.radians(24.0), 28, 64, 1.00),
    ]
    shell_bases = []
    for s_idx, eta, n_fib, n_pts, arc_frac in shells_spec:
        c_eta, s_eta = math.cos(eta), math.sin(eta)
        for k in range(n_fib):
            phi_frac = k / n_fib
            if phi_frac > arc_frac:
                continue
            phi = 2.0 * math.pi * phi_frac + 0.35 * s_idx
            shell_bases.append((s_idx, phi_frac, c_eta * np.exp(1j * (0.5 * phi)), s_eta * np.exp(-1j * (0.5 * phi)), n_pts))

    wh_theta = np.linspace(0.0, 2.0 * math.pi, 96)
    wh_z_levels = np.linspace(-1.0, 1.0, 11)

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    mp4_path = out_dir / "sana_wormhole_slow_transformation_loop.mp4"
    gif_path = out_dir / "sana_wormhole_slow_transformation_loop.gif"

    cmd = [
        ffmpeg_exe, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{size_px}x{size_px}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "16", "-preset", "medium", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    dpi = 120
    fig = plt.figure(figsize=(size_px / dpi, size_px / dpi), dpi=dpi)
    fig.patch.set_facecolor("#0B0F1A")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_facecolor("#0B0F1A")

    qa_indices = [20, 95, 130, 175, 220, 325]
    qa_frames = {}
    qa_set = set(qa_indices)
    SCALE = 0.57

    for f in range(n_frames):
        u = f / n_frames
        ang = 2.0 * math.pi * u
        s = _morph_schedule_slow(u)
        throat = math.sin(math.pi * s) ** 1.6  # Broader, slower, lingering golden wormhole!
        swirl_dir = 1.0 if u < 0.52 else -1.0

        alpha = math.radians(26.0 + 7.5 * math.sin(ang))
        beta = math.radians(15.0 + 4.5 * math.cos(ang))
        az = math.radians(32.0 + 26.0 * math.sin(ang))
        el = math.radians(24.0 + 10.0 * math.cos(ang))
        theta0 = ang + math.radians(42.0)

        ax.cla()
        ax.set_facecolor("#0B0F1A")

        # 1. Luminous Golden Kintsugi Wormhole Throat (lingers visibly across the transformation!)
        if throat > 0.015:
            for rad, alp_g in [(0.48, 0.045), (0.31, 0.08), (0.18, 0.13)]:
                cx = rad * (0.72 + 0.35 * throat) * np.cos(wh_theta)
                cy = rad * (0.72 + 0.35 * throat) * np.sin(wh_theta) + 0.12
                ax.fill(cx, cy, color="#F5C556", alpha=alp_g * throat, zorder=1)
            tilt_w = math.radians(36.0) + 0.22 * math.sin(ang)
            ctw, stw = math.cos(tilt_w), math.sin(tilt_w)
            for z_lvl in wh_z_levels:
                r_ring = 0.17 * math.sqrt(1.0 + 3.4 * z_lvl * z_lvl) * (0.55 + 0.55 * throat)
                wx = r_ring * np.cos(wh_theta)
                wy = r_ring * np.sin(wh_theta) * 0.42 + 0.30 * z_lvl
                rx = wx * ctw - wy * stw
                ry = wx * stw + wy * ctw + 0.12
                ring_a = (0.55 if abs(z_lvl) < 0.05 else 0.28 * (1.0 - 0.52 * abs(z_lvl))) * throat
                ax.plot(rx, ry, color="#FFD770", alpha=ring_a, lw=2.1 if abs(z_lvl) < 0.05 else 1.05, zorder=2)

        # 2. Nested Iridescent Hopf Shells (staggered emergence: inner gold core blooms FIRST, then emerald, then outer cyan-violet!)
        segs, cols, lws, zs = [], [], [], []
        shell_starts = {2: 0.18, 1: 0.30, 0: 0.42}
        for s_idx, phi_frac, c1, c2, n_pts in shell_bases:
            sv = _smootherstep((s - shell_starts[s_idx]) / 0.50)
            if sv <= 0.01:
                continue
            arc_half = math.pi * (0.12 + 0.88 * sv)
            rad_expand = 0.28 + 0.72 * sv
            t_arc = np.linspace(-arc_half, arc_half, max(16, int(n_pts * (0.35 + 0.65 * sv))))
            phase_shift = np.exp(1j * (0.5 * ang + theta0 * 0.25))
            X, Y, Z = _s3_to_r3(c1 * np.exp(1j * t_arc) * phase_shift, c2 * np.exp(1j * t_arc) * phase_shift, alpha, beta)
            px, py, pz = _proj2d(X, Y, Z, el, az)
            nx, ny = _wormhole_pinch(px * SCALE * rad_expand, py * SCALE * rad_expand + 0.12, throat * 0.85, swirl_dir)
            lw_base = (2.35 if s_idx == 0 else (2.55 if s_idx == 1 else 2.75)) * (0.65 + 0.35 * sv)
            pts = np.column_stack([nx, ny])
            seg_arr = np.stack([pts[:-1], pts[1:]], axis=1)
            zm = 0.5 * (pz[:-1] + pz[1:])
            d_n = np.clip((zm + 1.8) / 3.6, 0.15, 1.0)
            shimmer = (phi_frac + u * (0.15 if s_idx == 0 else -0.15)) % 1.0
            for j in range(len(zm)):
                segs.append(seg_arr[j])
                zs.append(float(zm[j]))
                cols.append(_shell_color(s_idx, shimmer, float(d_n[j]), sv))
                lws.append(lw_base * (0.72 + 0.48 * float(d_n[j])))

        # 3. SANA's 10 Literal Opcode Fibers SLOWLY UNFURLING DIRECTLY FROM EACH DISCRETE VERTEX!
        #    Stage A (s in 0.02..0.65): Each discrete vertex unmistakably sends out two glowing arcs
        #    that wrap around S^3 and close into complete linked Villarceau circles!
        unfurl = _smootherstep(min(1.0, s / 0.68))
        if unfurl > 0.01:
            arc_h = math.pi * unfurl
            n_u = max(16, int(110 * unfurl))
            t_u = np.linspace(theta0 - arc_h, theta0 + arc_h, n_u)
            for idx in range(n_nodes):
                X, Y, Z = _s3_to_r3(z1[idx] * np.exp(1j * t_u), z2[idx] * np.exp(1j * t_u), alpha, beta)
                px, py, pz = _proj2d(X, Y, Z, el, az)
                nx, ny = _wormhole_pinch(px * SCALE, py * SCALE + 0.12, throat * 0.72, swirl_dir)
                is_gold = idx in cycle_nodes
                alpha_f = (0.94 * throat + 0.30 * (1.0 - throat)) * min(1.0, unfurl * 1.4)
                pts = np.column_stack([nx, ny])
                seg_arr = np.stack([pts[:-1], pts[1:]], axis=1)
                zm = 0.5 * (pz[:-1] + pz[1:])
                for j in range(len(zm)):
                    segs.append(seg_arr[j])
                    zs.append(float(zm[j]) + 0.15)
                    cols.append((1.0, 0.86, 0.38, alpha_f) if is_gold else (0.92, 0.97, 1.0, alpha_f * 0.88))
                    lws.append(2.25 * throat + 1.05 * (1.0 - throat))

        if segs:
            order = np.argsort(zs)
            ax.add_collection(LineCollection(
                [segs[i] for i in order],
                colors=[cols[i] for i in order],
                linewidths=[lws[i] for i in order],
                capstyle="round", joinstyle="round", zorder=4,
            ))

        # 4. Discrete GraphLan Crystal (L1 □) — stays visible longer during unfurling so you
        #    clearly see every Villarceau circle growing DIRECTLY OUT OF its discrete vertex!
        crystal_vis = 1.0 - _smootherstep((s - 0.32) / 0.56)
        if crystal_vis > 0.01:
            npts = []
            for idx in range(n_nodes):
                X0, Y0, Z0 = _s3_to_r3(
                    z1[idx] * np.exp(1j * theta0),
                    z2[idx] * np.exp(1j * theta0),
                    alpha, beta,
                )
                px0, py0, pz0 = _proj2d(X0, Y0, Z0, el, az)
                nx0, ny0 = _wormhole_pinch(np.array([float(px0) * SCALE]), np.array([float(py0) * SCALE + 0.12]), throat * 0.72, swirl_dir)
                npts.append((float(nx0[0]), float(ny0[0]), float(pz0)))

            # Edges fade out slightly ahead of vertices so vertices visibly dissolve into their circles!
            edge_vis = 1.0 - _smootherstep((s - 0.24) / 0.50)
            if edge_vis > 0.01:
                for u_i, v_i in edges:
                    x1, y1, _ = npts[u_i]
                    x2, y2, _ = npts[v_i]
                    is_cyc = (u_i, v_i) in cycle_edges or (v_i, u_i) in cycle_edges
                    if is_cyc:
                        ax.plot([x1, x2], [y1, y2], color="#FFD666", alpha=0.14 * edge_vis, lw=10.0, solid_capstyle="round", zorder=9)
                        ax.plot([x1, x2], [y1, y2], color="#0B0F1A", alpha=0.90 * edge_vis, lw=6.0, solid_capstyle="round", zorder=11)
                        ax.plot([x1, x2], [y1, y2], color="#FFD966", alpha=edge_vis, lw=3.0, solid_capstyle="round", zorder=12)
                    else:
                        ax.plot([x1, x2], [y1, y2], color="#8EC2F0", alpha=0.10 * edge_vis, lw=8.0, solid_capstyle="round", zorder=8)
                        ax.plot([x1, x2], [y1, y2], color="#0B0F1A", alpha=0.85 * edge_vis, lw=4.8, solid_capstyle="round", zorder=10)
                        ax.plot([x1, x2], [y1, y2], color="#EFF6FF", alpha=edge_vis, lw=2.1, solid_capstyle="round", zorder=11)

            for idx, (px, py, _) in enumerate(npts):
                is_cyc = idx in cycle_nodes
                sz = (88 if is_cyc else 64) * (0.50 + 0.50 * crystal_vis)
                ax.scatter([px], [py], s=sz * 2.2, color="#0B0F1A", alpha=0.90 * crystal_vis, zorder=13)
                ax.scatter([px], [py], s=sz, color="#FFE38A" if is_cyc else "#FFFFFF",
                           edgecolors="#D99A2B" if is_cyc else "#6FA3DC",
                           linewidths=1.2, alpha=crystal_vis, zorder=14)

        # 5. Clean non-overlapping phase captions
        ax.text(0.0, -1.03, "S  A  N  A", color="#F2F6FC", fontsize=27, ha="center", va="center",
                family="DejaVu Sans", zorder=100)
        if s < 0.16:
            a_lbl = _smootherstep((0.16 - s) / 0.10)
            ax.text(0.0, -1.21, "STATE I  ·  DISCRETE GRAPHLAN  (L1 □)",
                    color="#BFD6F2", alpha=a_lbl, fontsize=7.6, ha="center", va="center", family="DejaVu Sans", zorder=100)
        elif 0.20 < s < 0.80:
            a_lbl = min(_smootherstep((s - 0.20) / 0.12), _smootherstep((0.80 - s) / 0.12))
            ax.text(0.0, -1.21, "WORMHOLE  ·  ORTHOGONAL CHART-TRANSFER  (□ ⋈ ○)",
                    color="#F5CA5C", alpha=a_lbl, fontsize=7.6, ha="center", va="center", family="DejaVu Sans", zorder=100)
        elif s > 0.84:
            a_lbl = _smootherstep((s - 0.84) / 0.10)
            ax.text(0.0, -1.21, "STATE II  ·  CONTINUOUS HOPF DUAL  (L2 ○)",
                    color="#A3E3D8", alpha=a_lbl, fontsize=7.6, ha="center", va="center", family="DejaVu Sans", zorder=100)

        ax.set_xlim(-1.38, 1.38)
        ax.set_ylim(-1.38, 1.38)
        ax.set_aspect("equal")
        ax.axis("off")

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        assert proc.stdin is not None
        proc.stdin.write(buf.tobytes())
        if f in qa_set:
            qa_frames[f] = buf

    assert proc.stdin is not None
    proc.stdin.close()
    rc = proc.wait()
    plt.close(fig)
    if rc != 0:
        raise RuntimeError(f"ffmpeg MP4 encoding failed with rc={rc}")

    pal_path = out_dir / "_sana_slow_palette.png"
    subprocess.run([
        ffmpeg_exe, "-y", "-i", str(mp4_path),
        "-vf", "fps=20,scale=480:480:flags=lanczos,palettegen=stats_mode=diff",
        str(pal_path),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([
        ffmpeg_exe, "-y", "-i", str(mp4_path), "-i", str(pal_path),
        "-lavfi", "fps=20,scale=480:480:flags=lanczos [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3",
        "-loop", "0", str(gif_path),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pal_path.unlink(missing_ok=True)

    row1 = np.concatenate([qa_frames[qa_indices[0]], qa_frames[qa_indices[1]], qa_frames[qa_indices[2]]], axis=1)
    row2 = np.concatenate([qa_frames[qa_indices[3]], qa_frames[qa_indices[4]], qa_frames[qa_indices[5]]], axis=1)
    Image.fromarray(np.concatenate([row1, row2], axis=0)).save(out_dir / "sana_wormhole_slow_qa_storyboard.png")

    print(
        f"Rendered {n_frames} frames ({n_frames/fps:.1f}s @ {fps}fps) in {time.time()-t_start:.1f}s -> "
        f"{mp4_path.name} ({mp4_path.stat().st_size/1024:.0f} KB), "
        f"{gif_path.name} ({gif_path.stat().st_size/1024:.0f} KB)"
    )


if __name__ == "__main__":
    art_dir = pathlib.Path("/home/agy/.gemini/antigravity-cli/brain/5543c501-f96e-40fe-8ebb-74a6169f4217")
    render_slow_loop(art_dir)
