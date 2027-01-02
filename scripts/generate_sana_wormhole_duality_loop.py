"""
scripts/generate_sana_wormhole_duality_loop.py
==============================================
Renders a seamless 8.0-second infinite-loop animation (MP4 + GIF) showing
SANA's TWO radically different-looking states — Discrete GraphLan Crystal (L1 □)
and Continuous Sculpted Nested Hopf Fibration (L2 ○) — continuously transforming
into one another through the golden Kintsugi wormhole / chart-transfer throat:

  Phase 1 (0.0s - 1.6s): STATE I   — Pure Discrete GraphLan Crystal (L1 □)
  Phase 2 (1.6s - 4.0s): WORMHOLE  — Golden throat opens; every discrete vertex
                                     unfolds along its exact S^1 Hopf fiber while
                                     coaxial iridescent Hopf shells bloom outward
  Phase 3 (4.0s - 5.6s): STATE II  — Pure Continuous Nested Hopf Sculpture (L2 ○)
  Phase 4 (5.6s - 8.0s): WORMHOLE  — Inverse chart-transfer pulls continuous fibers
                                     back through the golden throat into State I

Every vertex and fiber is computed directly from SANA's live 10-node homoiconic
GraphLan solver (`build_recursive_solver_graphlan()`) via its canonical Hermitian
Magnetic Laplacian (q = 1/4) eigenstate on S^3 subset C^2.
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
    A_dir[9, 2] = 1.0  # Closed Meta-Sleep recursive feedback MS(9) -> M(2)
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


def _morph_schedule(u: float) -> float:
    """
    Smooth periodic morph parameter s(u) in [0, 1]:
      u in [0.00, 0.18]: s = 0.0 (hold State I: Discrete Crystal)
      u in [0.18, 0.48]: smooth 0 -> 1 through the Wormhole
      u in [0.48, 0.68]: s = 1.0 (hold State II: Continuous Nested Hopf)
      u in [0.68, 0.98]: smooth 1 -> 0 back through the Wormhole
      u in [0.98, 1.00]: s = 0.0 (exact lock to Frame 0!)
    """
    if u < 0.18:
        return 0.0
    if u < 0.48:
        return _smootherstep((u - 0.18) / 0.30)
    if u < 0.68:
        return 1.0
    if u < 0.98:
        return 1.0 - _smootherstep((u - 0.68) / 0.30)
    return 0.0


def _shell_color(shell_idx: int, phi_frac: float, d_norm: float, alpha_scale: float):
    if shell_idx == 0:
        hue = 0.55 + 0.25 * (0.5 - 0.5 * math.cos(2.0 * math.pi * phi_frac))
        sat = 0.74
        val = 0.44 + 0.54 * d_norm
        alp = (0.36 + 0.56 * d_norm) * alpha_scale
    elif shell_idx == 1:
        hue = 0.31 + 0.14 * (0.5 + 0.5 * math.sin(2.0 * math.pi * phi_frac))
        sat = 0.72
        val = 0.42 + 0.54 * d_norm
        alp = (0.42 + 0.52 * d_norm) * alpha_scale
    else:
        hue = (0.12 - 0.19 * (0.5 - 0.5 * math.cos(2.0 * math.pi * phi_frac))) % 1.0
        sat = 0.80
        val = 0.48 + 0.50 * d_norm
        alp = (0.48 + 0.48 * d_norm) * alpha_scale
    r, g, b = colorsys.hsv_to_rgb(hue, sat, min(val, 1.0))
    return (r, g, b, max(0.0, min(alp, 0.96)))


def _wormhole_pinch(nx: np.ndarray, ny: np.ndarray, pz: np.ndarray, throat_strength: float, swirl_dir: float):
    """
    Smooth Einstein-Rosen / Kintsugi wormhole pinch centered at (0, 0.12):
    During chart-transfer (throat_strength > 0), gently draws trajectories through
    a luminous twisting golden throat before re-expanding into the dual chart!
    """
    if throat_strength <= 1e-4:
        return nx, ny
    dx = nx
    dy = ny - 0.12
    r = np.sqrt(dx * dx + dy * dy) + 1e-6
    # Subtle hourglass radial pinch + clean harmonic twist
    pinch = 1.0 - 0.34 * throat_strength * np.exp(-0.9 * r * r)
    twist = swirl_dir * 0.55 * throat_strength * np.exp(-0.85 * r * r)
    ct, st = np.cos(twist), np.sin(twist)
    rx = (dx * ct - dy * st) * pinch
    ry = (dx * st + dy * ct) * pinch + 0.12
    return rx, ry


def render_wormhole_loop(out_dir: pathlib.Path, n_frames: int = 240, fps: int = 30, size_px: int = 720) -> None:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    prog, edges, z1, z2 = _compute_sana_eigenstate()
    n_nodes = len(prog.nodes)
    cycle_nodes = {2, 5, 6, 7, 9}
    cycle_edges = {(2, 5), (5, 6), (6, 7), (7, 9), (9, 2)}

    # 3 coaxial sculpted Hopf torus shells on S^3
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
            c1 = c_eta * np.exp(1j * (0.5 * phi))
            c2 = s_eta * np.exp(-1j * (0.5 * phi))
            shell_bases.append((s_idx, phi_frac, c1, c2, n_pts))

    # Wormhole throat hyperboloid rings (golden Einstein-Rosen bridge!)
    wh_theta = np.linspace(0.0, 2.0 * math.pi, 96)
    wh_z_levels = np.linspace(-1.0, 1.0, 9)

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    mp4_path = out_dir / "sana_wormhole_two_states_loop.mp4"
    gif_path = out_dir / "sana_wormhole_two_states_loop.gif"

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

    # 6 key storyboard timestamps for visual QA: State I, Wormhole Open, Unfurl, State II, Return Throat, Re-lock
    qa_frames = {}
    qa_indices = [15, 72, 96, 140, 186, 212]
    qa_set = set(qa_indices)

    SCALE = 0.56  # Bold, museum-grade ~75% frame fill!

    for f in range(n_frames):
        u = f / n_frames
        ang = 2.0 * math.pi * u
        s = _morph_schedule(u)  # 0 = pure State I (Discrete), 1 = pure State II (Continuous)
        # Wormhole throat intensity peaks cleanly at s = 0.5 (sin(pi * s)^2)
        throat = math.sin(math.pi * s) ** 2
        swirl_dir = 1.0 if u < 0.58 else -1.0

        # Smooth periodic 3D & SO(4) motion
        alpha = math.radians(26.0 + 8.0 * math.sin(ang))
        beta = math.radians(15.0 + 5.0 * math.cos(ang))
        az = math.radians(32.0 + 28.0 * math.sin(ang))
        el = math.radians(24.0 + 11.0 * math.cos(ang))
        theta0 = ang + math.radians(42.0)

        ax.cla()
        ax.set_facecolor("#0B0F1A")

        # -----------------------------------------------------------------
        # 1. GOLDEN KINTSUGI WORMHOLE THROAT (opens smoothly at s ≈ 0.5!)
        # -----------------------------------------------------------------
        if throat > 0.02:
            # Soft radiant golden core glow inside the wormhole throat
            for rad, alp_g in [(0.42, 0.045), (0.28, 0.075), (0.16, 0.12)]:
                circ_x = rad * (0.7 + 0.35 * throat) * np.cos(wh_theta)
                circ_y = rad * (0.7 + 0.35 * throat) * np.sin(wh_theta) + 0.12
                ax.fill(circ_x, circ_y, color="#F5C556", alpha=alp_g * throat, zorder=1)
            # Hyperboloid wormhole throat rings + meridian threads connecting both sides!
            tilt_w = math.radians(36.0) + 0.25 * math.sin(ang)
            ctw, stw = math.cos(tilt_w), math.sin(tilt_w)
            for z_lvl in wh_z_levels:
                r_ring = 0.16 * math.sqrt(1.0 + 3.2 * z_lvl * z_lvl) * (0.55 + 0.55 * throat)
                wx = r_ring * np.cos(wh_theta)
                wy = r_ring * np.sin(wh_theta) * 0.42 + 0.28 * z_lvl
                # Rotate wormhole axis gently to bridge L1 <-> L2
                rx = wx * ctw - wy * stw
                ry = wx * stw + wy * ctw + 0.12
                ring_a = (0.48 if abs(z_lvl) < 0.05 else 0.26 * (1.0 - 0.55 * abs(z_lvl))) * throat
                ax.plot(rx, ry, color="#FFD770", alpha=ring_a, lw=1.9 if abs(z_lvl) < 0.05 else 1.05, zorder=2)

        # -----------------------------------------------------------------
        # 2. CONTINUOUS NESTED HOPF SHELLS (bloom directly out of wormhole!)
        # -----------------------------------------------------------------
        segs, cols, lws, zs = [], [], [], []
        shell_vis = _smootherstep((s - 0.12) / 0.72)  # emerges during wormhole, full in State II
        if shell_vis > 0.01:
            # Each shell fiber grows symmetrically in arc length from 0 -> 2*pi as shell_vis goes 0 -> 1!
            arc_half = math.pi * (0.18 + 0.82 * shell_vis)
            rad_expand = 0.30 + 0.70 * shell_vis
            for s_idx, phi_frac, c1, c2, n_pts in shell_bases:
                t_arc = np.linspace(-arc_half, arc_half, max(16, int(n_pts * (0.35 + 0.65 * shell_vis))))
                phase_shift = np.exp(1j * (0.5 * ang + theta0 * 0.25))
                X, Y, Z = _s3_to_r3(c1 * np.exp(1j * t_arc) * phase_shift, c2 * np.exp(1j * t_arc) * phase_shift, alpha, beta)
                px, py, pz = _proj2d(X, Y, Z, el, az)
                nx = px * SCALE * rad_expand
                ny = py * SCALE * rad_expand + 0.12
                nx, ny = _wormhole_pinch(nx, ny, pz, throat * 0.85, swirl_dir)
                lw_base = (2.35 if s_idx == 0 else (2.55 if s_idx == 1 else 2.75)) * (0.65 + 0.35 * shell_vis)
                pts = np.column_stack([nx, ny])
                seg_arr = np.stack([pts[:-1], pts[1:]], axis=1)
                zm = 0.5 * (pz[:-1] + pz[1:])
                d_n = np.clip((zm + 1.8) / 3.6, 0.15, 1.0)
                shimmer = (phi_frac + u * (0.15 if s_idx == 0 else -0.15)) % 1.0
                for j in range(len(zm)):
                    segs.append(seg_arr[j])
                    zs.append(float(zm[j]))
                    cols.append(_shell_color(s_idx, shimmer, float(d_n[j]), shell_vis))
                    lws.append(lw_base * (0.72 + 0.48 * float(d_n[j])))

        # -----------------------------------------------------------------
        # 3. SANA'S 10 LITERAL OPCODE FIBERS UNFURLING DIRECTLY FROM VERTICES!
        #    At s=0: arc length = 0 (pure discrete point vertices!)
        #    As s -> 1: each vertex literally stretches into its full closed S^1 Villarceau circle!
        # -----------------------------------------------------------------
        unfurl = _smootherstep(min(1.0, s * 1.15))
        if unfurl > 0.015:
            arc_h = math.pi * unfurl
            n_u = max(14, int(96 * unfurl))
            t_u = np.linspace(theta0 - arc_h, theta0 + arc_h, n_u)
            for idx in range(n_nodes):
                X, Y, Z = _s3_to_r3(z1[idx] * np.exp(1j * t_u), z2[idx] * np.exp(1j * t_u), alpha, beta)
                px, py, pz = _proj2d(X, Y, Z, el, az)
                nx = px * SCALE
                ny = py * SCALE + 0.12
                nx, ny = _wormhole_pinch(nx, ny, pz, throat * 0.70, swirl_dir)
                is_gold = idx in cycle_nodes
                # Luminous during wormhole transition, blends gracefully into continuous core in State II
                alpha_f = (0.88 * throat + 0.32 * (1.0 - throat)) * unfurl
                pts = np.column_stack([nx, ny])
                seg_arr = np.stack([pts[:-1], pts[1:]], axis=1)
                zm = 0.5 * (pz[:-1] + pz[1:])
                for j in range(len(zm)):
                    segs.append(seg_arr[j])
                    zs.append(float(zm[j]) + 0.12)
                    cols.append((1.0, 0.85, 0.36, alpha_f) if is_gold else (0.90, 0.96, 1.0, alpha_f * 0.85))
                    lws.append(1.85 * throat + 1.05 * (1.0 - throat))

        if segs:
            order = np.argsort(zs)
            ax.add_collection(LineCollection(
                [segs[i] for i in order],
                colors=[cols[i] for i in order],
                linewidths=[lws[i] for i in order],
                capstyle="round", joinstyle="round", zorder=4,
            ))

        # -----------------------------------------------------------------
        # 4. STATE I — DISCRETE GRAPHLAN CRYSTAL (L1 □)
        #    Crisp & dominant at s=0; smoothly dissolves into its unfolded fibers at s=1!
        # -----------------------------------------------------------------
        crystal_vis = 1.0 - _smootherstep((s - 0.18) / 0.68)
        if crystal_vis > 0.01:
            npts = []
            for idx in range(n_nodes):
                X0, Y0, Z0 = _s3_to_r3(
                    z1[idx] * np.exp(1j * theta0),
                    z2[idx] * np.exp(1j * theta0),
                    alpha, beta,
                )
                px0, py0, pz0 = _proj2d(X0, Y0, Z0, el, az)
                nx0, ny0 = _wormhole_pinch(
                    np.array([float(px0) * SCALE]),
                    np.array([float(py0) * SCALE + 0.12]),
                    np.array([float(pz0)]),
                    throat * 0.70, swirl_dir,
                )
                npts.append((float(nx0[0]), float(ny0[0]), float(pz0)))

            # Subtle ambient geometric halo in State I so discrete crystal feels iconic & luminous
            for u_i, v_i in edges:
                x1, y1, _ = npts[u_i]
                x2, y2, _ = npts[v_i]
                is_cyc = (u_i, v_i) in cycle_edges or (v_i, u_i) in cycle_edges
                if is_cyc:
                    ax.plot([x1, x2], [y1, y2], color="#FFD666", alpha=0.14 * crystal_vis, lw=10.0, solid_capstyle="round", zorder=9)
                    ax.plot([x1, x2], [y1, y2], color="#0B0F1A", alpha=0.90 * crystal_vis, lw=6.0, solid_capstyle="round", zorder=11)
                    ax.plot([x1, x2], [y1, y2], color="#FFD966", alpha=crystal_vis, lw=3.0, solid_capstyle="round", zorder=12)
                else:
                    ax.plot([x1, x2], [y1, y2], color="#8EC2F0", alpha=0.10 * crystal_vis, lw=8.0, solid_capstyle="round", zorder=8)
                    ax.plot([x1, x2], [y1, y2], color="#0B0F1A", alpha=0.85 * crystal_vis, lw=4.8, solid_capstyle="round", zorder=10)
                    ax.plot([x1, x2], [y1, y2], color="#EFF6FF", alpha=crystal_vis, lw=2.1, solid_capstyle="round", zorder=11)

            for idx, (px, py, _) in enumerate(npts):
                is_cyc = idx in cycle_nodes
                sz = (86 if is_cyc else 62) * (0.55 + 0.45 * crystal_vis)
                ax.scatter([px], [py], s=sz * 2.2, color="#0B0F1A", alpha=0.90 * crystal_vis, zorder=13)
                ax.scatter([px], [py], s=sz, color="#FFE38A" if is_cyc else "#FFFFFF",
                           edgecolors="#D99A2B" if is_cyc else "#6FA3DC",
                           linewidths=1.2, alpha=crystal_vis, zorder=14)

        # -----------------------------------------------------------------
        # 5. WORDMARK & DYNAMIC PHASE INDICATOR (smooth crossfade!)
        # -----------------------------------------------------------------
        ax.text(0.0, -1.03, "S  A  N  A", color="#F2F6FC", fontsize=27, ha="center", va="center",
                family="DejaVu Sans", zorder=100)

        # Mutually exclusive clean phase captions (fade-out -> pause -> fade-in, ZERO text overlap!)
        if s < 0.22:
            a_lbl = _smootherstep((0.22 - s) / 0.12)
            ax.text(0.0, -1.21, "STATE I  ·  DISCRETE GRAPHLAN  (L1 □)",
                    color="#BFD6F2", alpha=a_lbl, fontsize=7.6, ha="center", va="center",
                    family="DejaVu Sans", zorder=100)
        elif 0.26 < s < 0.74:
            a_lbl = min(_smootherstep((s - 0.26) / 0.12), _smootherstep((0.74 - s) / 0.12))
            ax.text(0.0, -1.21, "WORMHOLE  ·  ORTHOGONAL CHART-TRANSFER  (□ ⋈ ○)",
                    color="#F5CA5C", alpha=a_lbl, fontsize=7.6, ha="center", va="center",
                    family="DejaVu Sans", zorder=100)
        elif s > 0.78:
            a_lbl = _smootherstep((s - 0.78) / 0.12)
            ax.text(0.0, -1.21, "STATE II  ·  CONTINUOUS HOPF DUAL  (L2 ○)",
                    color="#A3E3D8", alpha=a_lbl, fontsize=7.6, ha="center", va="center",
                    family="DejaVu Sans", zorder=100)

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

    # Palette-optimized infinite-loop GIF (480x480 @ 24fps)
    pal_path = out_dir / "_sana_wh_palette.png"
    subprocess.run([
        ffmpeg_exe, "-y", "-i", str(mp4_path),
        "-vf", "fps=24,scale=480:480:flags=lanczos,palettegen=stats_mode=diff",
        str(pal_path),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([
        ffmpeg_exe, "-y", "-i", str(mp4_path), "-i", str(pal_path),
        "-lavfi", "fps=24,scale=480:480:flags=lanczos [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3",
        "-loop", "0", str(gif_path),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pal_path.unlink(missing_ok=True)

    # Save 2x3 storyboard QA contact sheet across all 6 stages
    row1 = np.concatenate([qa_frames[qa_indices[0]], qa_frames[qa_indices[1]], qa_frames[qa_indices[2]]], axis=1)
    row2 = np.concatenate([qa_frames[qa_indices[3]], qa_frames[qa_indices[4]], qa_frames[qa_indices[5]]], axis=1)
    Image.fromarray(np.concatenate([row1, row2], axis=0)).save(out_dir / "sana_wormhole_two_states_qa_storyboard.png")

    print(
        f"Rendered {n_frames} frames ({n_frames/fps:.1f}s @ {fps}fps) in {time.time()-t_start:.1f}s -> "
        f"{mp4_path.name} ({mp4_path.stat().st_size/1024:.0f} KB), "
        f"{gif_path.name} ({gif_path.stat().st_size/1024:.0f} KB)"
    )


if __name__ == "__main__":
    art_dir = pathlib.Path("/home/agy/.gemini/antigravity-cli/brain/5543c501-f96e-40fe-8ebb-74a6169f4217")
    render_wormhole_loop(art_dir)
