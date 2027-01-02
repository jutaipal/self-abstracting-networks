"""
scripts/generate_sana_hopf_loop.py
==================================
Renders a seamless 6.0-second infinite-loop animation (MP4 + GIF) of SANA's
direct-from-code Nested Hopf Fibration & Orthogonal Chart-Transfer Crystal:

  - Continuous shells (L2 ○): 3 sculpted coaxial nested Hopf torus ribbon shells
    (cyan-blue/violet outer shell, emerald-teal middle shell, luminous amber-gold/rose
    inner core) with parallel Villarceau fiber striations and 3D depth shading.
  - Discrete crystal (L1 □): SANA's literal 10-node homoiconic GraphLan solver
    (`build_recursive_solver_graphlan()`) projected from its Hermitian Magnetic
    Laplacian eigenstate (q=1/4) onto S^3, gliding continuously along the S^1 Hopf
    phase theta in [0, 2*pi) while the 3D/SO(4) camera breathes on a closed 2*pi orbit.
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
    A_dir[9, 2] = 1.0  # Meta-Sleep feedback edge MS(9) -> M(2)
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
    denom = np.maximum(1.32 - u4, 0.24)
    return u1 / denom, u2 / denom, u3 / denom


def _proj2d(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, el: float, az: float):
    ce, se = math.cos(el), math.sin(el)
    ca, sa = math.cos(az), math.sin(az)
    x1 = ca * X - sa * Y
    y1 = sa * X + ca * Y
    return x1, ce * y1 - se * Z, se * y1 + ce * Z


def _shell_color(shell_idx: int, phi_frac: float, d_norm: float):
    """Iridescent sculpted Hopf palette inspired by nested coaxial torus ribbons."""
    if shell_idx == 0:
        # Outer shell: cyan-sky-blue (0.56) -> electric indigo -> violet-magenta (0.80)
        hue = 0.55 + 0.26 * (0.5 - 0.5 * math.cos(2.0 * math.pi * phi_frac))
        sat = 0.72
        val = 0.42 + 0.56 * d_norm
        alp = 0.35 + 0.55 * d_norm
    elif shell_idx == 1:
        # Middle shell: emerald-mint (0.40) -> spring-lime (0.28) -> teal (0.46)
        hue = 0.31 + 0.14 * (0.5 + 0.5 * math.sin(2.0 * math.pi * phi_frac))
        sat = 0.70
        val = 0.40 + 0.56 * d_norm
        alp = 0.40 + 0.55 * d_norm
    else:
        # Inner core: warm amber-gold (0.11) -> coral-rose (0.94)
        hue = (0.12 - 0.19 * (0.5 - 0.5 * math.cos(2.0 * math.pi * phi_frac))) % 1.0
        sat = 0.78
        val = 0.48 + 0.50 * d_norm
        alp = 0.48 + 0.50 * d_norm
    r, g, b = colorsys.hsv_to_rgb(hue, sat, min(val, 1.0))
    return (r, g, b, min(alp, 0.96))


def render_loop(out_dir: pathlib.Path, n_frames: int = 180, fps: int = 30, size_px: int = 720) -> None:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    prog, edges, z1, z2 = _compute_sana_eigenstate()
    cycle_nodes = {2, 5, 6, 7, 9}
    cycle_edges = {(2, 5), (5, 6), (6, 7), (7, 9), (9, 2)}

    # Precompute 3 coaxial sculpted Hopf torus shells on S^3:
    # (eta latitude on S^2, number of striated fibers, fiber segment resolution)
    # Cut open a gentle 40-deg window on the outer shell so the inner shells & crystal shine through!
    shells_spec = [
        (0, math.radians(60.0), 42, 72, 0.86),  # Outer cyan-violet striated shell
        (1, math.radians(42.0), 34, 68, 0.92),  # Middle emerald-teal shell
        (2, math.radians(24.0), 26, 64, 1.00),  # Inner amber-gold / magenta core
    ]
    shell_fibers = []
    for s_idx, eta, n_fib, n_pts, arc_frac in shells_spec:
        c_eta, s_eta = math.cos(eta), math.sin(eta)
        t_fib = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=True)
        for k in range(n_fib):
            phi_frac = k / n_fib
            if phi_frac > arc_frac:
                continue
            phi = 2.0 * math.pi * phi_frac + 0.35 * s_idx
            # Canonical point on S^3 at Hopf latitude eta, longitude phi
            c1 = c_eta * np.exp(1j * (0.5 * phi))
            c2 = s_eta * np.exp(-1j * (0.5 * phi))
            shell_fibers.append((s_idx, phi_frac, c1 * np.exp(1j * t_fib), c2 * np.exp(1j * t_fib)))

    # SANA 10-opcode subtle Villarceau guide tracks
    t_sana = np.linspace(0.0, 2.0 * math.pi, 100, endpoint=True)
    sana_tracks = [(idx, z1[idx] * np.exp(1j * t_sana), z2[idx] * np.exp(1j * t_sana)) for idx in range(len(prog.nodes))]

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    mp4_path = out_dir / "sana_hopf_infinite_loop.mp4"
    gif_path = out_dir / "sana_hopf_infinite_loop.gif"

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

    contact_frames = {}
    sample_indices = {0, n_frames // 4, n_frames // 2, (3 * n_frames) // 4}

    for f in range(n_frames):
        u = f / n_frames  # exact [0, 1) periodic phase!
        ang = 2.0 * math.pi * u

        # Perfectly periodic SO(4) + 3D viewing motion + exact 2*pi S^1 fiber wind!
        alpha = math.radians(26.0 + 7.0 * math.sin(ang))
        beta = math.radians(15.0 + 5.0 * math.cos(ang))
        az = math.radians(32.0 + 24.0 * math.sin(ang))
        el = math.radians(24.0 + 10.0 * math.cos(ang))
        theta_crystal = ang + math.radians(42.0)  # full 2*pi glide along every SANA Hopf fiber!

        ax.cla()
        ax.set_facecolor("#0B0F1A")

        segs, cols, lws, zs = [], [], [], []
        # 1. Sculpted iridescent nested Hopf ribbon shells (continuous L2 ○)
        for s_idx, phi_frac, w1_f, w2_f in shell_fibers:
            # Gently rotate fiber phase along the torus so the sculpted shells shimmer smoothly!
            phase_shift = np.exp(1j * (0.5 * ang))
            X, Y, Z = _s3_to_r3(w1_f * phase_shift, w2_f * phase_shift, alpha, beta)
            px, py, pz = _proj2d(X, Y, Z, el, az)
            # Fixed global scale so zero jitter across frames!
            nx = px * 0.42
            ny = py * 0.42 + 0.11
            lw_base = 2.25 if s_idx == 0 else (2.45 if s_idx == 1 else 2.65)
            # Vectorized segment extraction
            pts = np.column_stack([nx, ny])
            seg_arr = np.stack([pts[:-1], pts[1:]], axis=1)
            zm = 0.5 * (pz[:-1] + pz[1:])
            d_n = np.clip((zm + 1.8) / 3.6, 0.15, 1.0)
            for j in range(len(zm)):
                segs.append(seg_arr[j])
                zs.append(float(zm[j]))
                cols.append(_shell_color(s_idx, (phi_frac + u * (0.15 if s_idx == 0 else -0.15)) % 1.0, float(d_n[j])))
                lws.append(lw_base * (0.72 + 0.48 * float(d_n[j])))

        # 2. Subtle SANA 10-opcode Villarceau guide tracks
        for idx, w1_s, w2_s in sana_tracks:
            X, Y, Z = _s3_to_r3(w1_s, w2_s, alpha, beta)
            px, py, pz = _proj2d(X, Y, Z, el, az)
            nx = px * 0.42
            ny = py * 0.42 + 0.11
            is_gold = idx in cycle_nodes
            pts = np.column_stack([nx, ny])
            seg_arr = np.stack([pts[:-1], pts[1:]], axis=1)
            zm = 0.5 * (pz[:-1] + pz[1:])
            for j in range(len(zm)):
                segs.append(seg_arr[j])
                zs.append(float(zm[j]) + 0.05)
                cols.append((1.0, 0.84, 0.38, 0.28) if is_gold else (0.90, 0.95, 1.0, 0.20))
                lws.append(0.95)

        order = np.argsort(zs)
        ax.add_collection(LineCollection(
            [segs[i] for i in order],
            colors=[cols[i] for i in order],
            linewidths=[lws[i] for i in order],
            capstyle="round", joinstyle="round", zorder=3,
        ))

        # 3. Discrete SANA GraphLan Crystal (L1 □) gliding smoothly FROM WITHIN!
        npts = []
        for idx in range(len(prog.nodes)):
            X0, Y0, Z0 = _s3_to_r3(
                z1[idx] * np.exp(1j * theta_crystal),
                z2[idx] * np.exp(1j * theta_crystal),
                alpha, beta,
            )
            px0, py0, pz0 = _proj2d(X0, Y0, Z0, el, az)
            npts.append((float(px0) * 0.42, float(py0) * 0.42 + 0.11, float(pz0)))

        for u_i, v_i in edges:
            x1, y1, _ = npts[u_i]
            x2, y2, _ = npts[v_i]
            is_cyc = (u_i, v_i) in cycle_edges or (v_i, u_i) in cycle_edges
            if is_cyc:
                ax.plot([x1, x2], [y1, y2], color="#0B0F1A", lw=5.2, solid_capstyle="round", zorder=11)
                ax.plot([x1, x2], [y1, y2], color="#FFD966", lw=2.5, solid_capstyle="round", zorder=12)
            else:
                ax.plot([x1, x2], [y1, y2], color="#0B0F1A", lw=4.2, solid_capstyle="round", zorder=9)
                ax.plot([x1, x2], [y1, y2], color="#F0F7FF", lw=1.8, solid_capstyle="round", zorder=10)

        for idx, (px, py, _) in enumerate(npts):
            is_cyc = idx in cycle_nodes
            sz = 64 if is_cyc else 46
            ax.scatter([px], [py], s=sz * 2.2, color="#0B0F1A", zorder=13)
            ax.scatter([px], [py], s=sz, color="#FFE38A" if is_cyc else "#FFFFFF",
                       edgecolors="#D99A2B" if is_cyc else "#6FA3DC", linewidths=1.1, zorder=14)

        ax.text(0.0, -1.03, "S  A  N  A", color="#F2F6FC", fontsize=26, ha="center", va="center",
                family="DejaVu Sans", zorder=100)
        ax.text(0.0, -1.21, "ORTHOGONAL CHART-TRANSFER FROM WITHIN  ·  L1 □ ⋈ L2 ○",
                color="#7A8CA8", fontsize=6.8, ha="center", va="center", family="DejaVu Sans", zorder=100)

        ax.set_xlim(-1.38, 1.38)
        ax.set_ylim(-1.38, 1.38)
        ax.set_aspect("equal")
        ax.axis("off")

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        assert proc.stdin is not None
        proc.stdin.write(buf.tobytes())
        if f in sample_indices:
            contact_frames[f] = buf

    assert proc.stdin is not None
    proc.stdin.close()
    rc = proc.wait()
    plt.close(fig)
    if rc != 0:
        raise RuntimeError(f"ffmpeg MP4 encoding failed with rc={rc}")

    # Convert MP4 -> crisp 2-pass palette-optimized infinite-loop GIF (480x480 @ 24fps for crisp GitHub README size)
    pal_path = out_dir / "_sana_palette.png"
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

    # Save 2x2 QA contact sheet of frames (0%, 25%, 50%, 75%)
    ordered_keys = sorted(contact_frames.keys())
    top = np.concatenate([contact_frames[ordered_keys[0]], contact_frames[ordered_keys[1]]], axis=1)
    bot = np.concatenate([contact_frames[ordered_keys[2]], contact_frames[ordered_keys[3]]], axis=1)
    grid = np.concatenate([top, bot], axis=0)
    from PIL import Image
    Image.fromarray(grid).save(out_dir / "sana_hopf_loop_qa_contact.png")

    print(
        f"Rendered {n_frames} frames ({n_frames/fps:.1f}s @ {fps}fps) in {time.time()-t_start:.1f}s -> "
        f"{mp4_path.name} ({mp4_path.stat().st_size/1024:.0f} KB), "
        f"{gif_path.name} ({gif_path.stat().st_size/1024:.0f} KB)"
    )


if __name__ == "__main__":
    art_dir = pathlib.Path("/home/agy/.gemini/antigravity-cli/brain/5543c501-f96e-40fe-8ebb-74a6169f4217")
    render_loop(art_dir)
