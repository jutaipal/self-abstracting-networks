"""
scripts/generate_sana_dual_model_balance_loop.py
================================================
Renders a seamless 12.0-second infinite-loop 16:9 widescreen animation (360 frames
@ 30 fps, 960x540 MP4 + 640x360 GIF) representing the **ACTUAL FINAL SANA DUAL MODEL**
shifting its live MDL balance smoothly back and forth across the golden Kintsugi wormhole:

  - LEFT   (Language 1 — Discrete GraphLan □):
      SANA's literal 10-node homoiconic solver crystal (`build_recursive_solver_graphlan()`)
      + discrete facet lattice, expanding & brightening as discrete MDL weight w1(t) rises.
  - CENTER (Wormhole — Orthogonal Chart-Transfer Seam □ ⋈ ○):
      Luminous golden Einstein-Rosen hyperboloid bridge with live golden information
      packets visibly flowing Left -> Right as balance shifts to Continuous Math, and
      Right -> Left as balance shifts back to Discrete Graph!
  - RIGHT  (Language 2 — Continuous Math / Hopf Dual ○):
      SANA's nested iridescent sculpted 3D Hopf fibration shells (cyan-violet, emerald-teal,
      amber-gold/rose) rotating smoothly in SO(4), expanding & brightening as w2(t) = 1 - w1(t) rises.
  - BOTTOM (Live Conserved MDL Balance Indicator):
      Minimalist hairline balance slider (`w1 + w2 = 1`) gliding smoothly in exact lockstep
      with the dual model, above wide-tracked `S  A  N  A`.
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
    # Also compute a clean 3D geometric shell around the discrete graph (outer icosa/octahedral cage)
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


def _shell_color(shell_idx: int, phi_frac: float, d_norm: float, alpha_scale: float):
    if shell_idx == 0:
        hue = 0.55 + 0.25 * (0.5 - 0.5 * math.cos(2.0 * math.pi * phi_frac))
        sat, val = 0.74, 0.40 + 0.58 * d_norm
        alp = (0.34 + 0.58 * d_norm) * alpha_scale
    elif shell_idx == 1:
        hue = 0.31 + 0.14 * (0.5 + 0.5 * math.sin(2.0 * math.pi * phi_frac))
        sat, val = 0.72, 0.38 + 0.58 * d_norm
        alp = (0.40 + 0.54 * d_norm) * alpha_scale
    else:
        hue = (0.12 - 0.19 * (0.5 - 0.5 * math.cos(2.0 * math.pi * phi_frac))) % 1.0
        sat, val = 0.80, 0.46 + 0.52 * d_norm
        alp = (0.46 + 0.50 * d_norm) * alpha_scale
    r, g, b = colorsys.hsv_to_rgb(hue, sat, min(val, 1.0))
    return (r, g, b, max(0.0, min(alp, 0.96)))


def _build_discrete_polyhedron():
    """Minimal crystalline icosahedral discrete mesh framing SANA's 10-node GraphLan core on the left."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts = np.array([
        [-1,  phi, 0], [ 1,  phi, 0], [-1, -phi, 0], [ 1, -phi, 0],
        [ 0, -1,  phi], [ 0,  1,  phi], [ 0, -1, -phi], [ 0,  1, -phi],
        [ phi, 0, -1], [ phi, 0,  1], [-phi, 0, -1], [-phi, 0,  1],
    ], dtype=float)
    verts /= np.linalg.norm(verts[0])
    edges = []
    for i in range(len(verts)):
        for j in range(i + 1, len(verts)):
            if np.linalg.norm(verts[i] - verts[j]) < 1.15:
                edges.append((i, j))
    return verts, edges


def render_dual_balance_loop(
    out_dir: pathlib.Path,
    n_frames: int = 360,
    fps: int = 30,
    width_px: int = 960,
    height_px: int = 540,
) -> None:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    prog, graph_edges, z1, z2 = _compute_sana_eigenstate()
    n_nodes = len(prog.nodes)
    cycle_nodes = {2, 5, 6, 7, 9}
    cycle_edges = {(2, 5), (5, 6), (6, 7), (7, 9), (9, 2)}
    poly_verts, poly_edges = _build_discrete_polyhedron()

    # 3 coaxial sculpted Hopf torus shells for Right side (Continuous Math L2 ○)
    shells_spec = [
        (0, math.radians(60.0), 42, 64, 0.86),
        (1, math.radians(42.0), 34, 60, 0.92),
        (2, math.radians(24.0), 26, 56, 1.00),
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
            c1 = c_eta * np.exp(1j * (0.5 * phi))
            c2 = s_eta * np.exp(-1j * (0.5 * phi))
            shell_fibers.append((s_idx, phi_frac, c1 * np.exp(1j * t_fib), c2 * np.exp(1j * t_fib)))

    # Wormhole bridge threads spanning Left (-0.98) <-> Right (+0.98) pinched cleanly at x = 0!
    xs_bridge = np.linspace(-0.98, 0.98, 90)
    n_threads = 10
    thread_angles = np.linspace(0.0, 2.0 * math.pi, n_threads, endpoint=False)
    wh_ring_t = np.linspace(0.0, 2.0 * math.pi, 72)

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    mp4_path = out_dir / "sana_dual_model_balance_loop.mp4"
    gif_path = out_dir / "sana_dual_model_balance_loop.gif"

    cmd = [
        ffmpeg_exe, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width_px}x{height_px}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "16", "-preset", "medium", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    dpi = 120
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    fig.patch.set_facecolor("#0B0F1A")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_facecolor("#0B0F1A")

    # 6 key frames: L1 peak (0%), shifting right (17%), 50/50 equilibrium (25%), L2 peak (50%), shifting left (67%), 50/50 return (75%)
    qa_indices = [0, 55, 90, 180, 240, 270]
    qa_frames = {}
    qa_set = set(qa_indices)

    CX_L, CX_R, CY = -1.04, 1.04, 0.14

    for f in range(n_frames):
        u = f / n_frames
        ang = 2.0 * math.pi * u

        # Smooth exact periodic MDL balance shift:
        #   w1 (Discrete Graph) oscillates cleanly in [0.18, 0.82]
        #   w2 (Continuous Math) = 1.0 - w1 (exact conservation w1 + w2 = 1!)
        #   flow_vel = d(w2)/du = +sin(ang): >0 flows Left->Right, <0 flows Right->Left!
        w1 = 0.50 + 0.32 * math.cos(ang)
        w2 = 1.0 - w1
        flow_vel = math.sin(ang)  # +1 moving toward L2 Math, -1 moving toward L1 Graph
        activity = abs(flow_vel)  # peaks cleanly during active transfer across the wormhole!

        # Gentle continuous 3D & SO(4) rotations (exact 2*pi periodicity -> zero seam!)
        az_l = ang + math.radians(20.0)
        el_l = math.radians(22.0 + 10.0 * math.sin(ang))
        alpha_r = math.radians(26.0 + 7.0 * math.sin(ang))
        beta_r = math.radians(15.0 + 5.0 * math.cos(ang))
        az_r = math.radians(32.0 + 26.0 * math.sin(ang))
        el_r = math.radians(24.0 + 10.0 * math.cos(ang))
        theta_l = ang + math.radians(42.0)

        ax.cla()
        ax.set_facecolor("#0B0F1A")

        # Dynamic visual scale & luminance driven directly by conserved balance (w1, w2)
        sc_l = 0.58 + 0.44 * w1   # Left Discrete Graph breathes between 0.66 and 0.94
        sc_r = 0.58 + 0.44 * w2   # Right Continuous Math breathes between 0.66 and 0.94
        lum_l = 0.38 + 0.62 * w1
        lum_r = 0.38 + 0.62 * w2

        # -----------------------------------------------------------------
        # 1. CENTRAL GOLDEN KINTSUGI WORMHOLE BRIDGE (ALWAYS COUPLING L1 <-> L2!)
        # -----------------------------------------------------------------
        # Subtle warm core aura at the wormhole throat (brightens as transfer velocity peaks!)
        for rad_g, alp_g in [(0.42, 0.04), (0.25, 0.075), (0.13, 0.13)]:
            gx = rad_g * (0.85 + 0.30 * activity) * np.cos(wh_ring_t)
            gy = rad_g * (0.85 + 0.30 * activity) * np.sin(wh_ring_t) + CY
            ax.fill(gx, gy, color="#F5C556", alpha=alp_g * (0.55 + 0.70 * activity), zorder=1)

        # Hyperboloid wormhole throat threads connecting Left (x=-0.98) <-> Right (x=+0.98)
        # Radius pinches smoothly to a waist at x = 0!
        throat_waist = 0.10 + 0.06 * activity
        for th_i, phi0 in enumerate(thread_angles):
            phi_cur = phi0 + 1.0 * ang
            r_env = throat_waist * np.sqrt(1.0 + 16.0 * (xs_bridge ** 2))
            # Taper softly into the two centers
            taper = np.clip(1.0 - 0.35 * (xs_bridge ** 4), 0.3, 1.0)
            r_env = r_env * taper
            ys_t = CY + r_env * np.sin(phi_cur + 1.4 * xs_bridge) * 0.58
            zs_t = np.cos(phi_cur + 1.4 * xs_bridge)
            alp_t = (0.14 + 0.22 * (0.5 + 0.5 * zs_t.mean())) * (0.55 + 0.65 * activity)
            ax.plot(xs_bridge, ys_t, color="#F2C255", alpha=alp_t, lw=1.05, zorder=2)

        # Crisp golden central Kintsugi throat ring at x = 0
        rx_ring = 0.065 * np.cos(wh_ring_t)
        ry_ring = (throat_waist * 1.15) * np.sin(wh_ring_t) + CY
        ax.plot(rx_ring, ry_ring, color="#FFE082", alpha=0.50 + 0.45 * activity, lw=2.0, zorder=5)

        # Live MDL Information Packets streaming visibly across the wormhole!
        # Direction & speed match the true derivative d(w2)/du = sin(ang):
        #   - u in (0, 0.5): packets stream LEFT -> RIGHT (Discrete -> Continuous Math!)
        #   - u in (0.5, 1.0): packets stream RIGHT -> LEFT (Continuous Math -> Discrete!)
        if activity > 0.08:
            # Periodic phase integral so packets travel smoothly in the exact direction of transfer
            n_pkts = 14
            for pk in range(n_pkts):
                # Each packet travels along one wormhole thread from -0.92 to +0.92 (or reverse)
                base_phase = (pk / n_pkts + (3.0 * u if flow_vel > 0 else -3.0 * u)) % 1.0
                xp = -0.92 + 1.84 * base_phase
                phi_p = thread_angles[pk % n_threads] + 1.0 * ang
                r_p = throat_waist * math.sqrt(1.0 + 16.0 * xp * xp) * max(0.3, 1.0 - 0.35 * (xp ** 4))
                yp = CY + r_p * math.sin(phi_p + 1.4 * xp) * 0.58
                # Fade cleanly at entry/exit ends
                edge_fade = math.sin(math.pi * base_phase)
                pa = min(1.0, edge_fade * 1.35 * activity)
                ax.scatter([xp], [yp], s=36 * (0.6 + 0.6 * edge_fade), color="#FFF0B3",
                           edgecolors="#E6A930", linewidths=0.8, alpha=pa, zorder=15)

        # -----------------------------------------------------------------
        # 2. LEFT ENGINE: DISCRETE GRAPHLAN MODEL (L1 □)
        #    Outer faceted crystalline polyhedron + SANA's exact 10-node GraphLan core!
        # -----------------------------------------------------------------
        # Outer crystalline icosahedral wireframe (cool titanium-silver)
        px_p, py_p, pz_p = _proj2d(poly_verts[:, 0], poly_verts[:, 1], poly_verts[:, 2], el_l, az_l)
        px_p = CX_L + px_p * (0.62 * sc_l)
        py_p = CY + py_p * (0.62 * sc_l)
        p_segs, p_cols, p_lws, p_zs = [], [], [], []
        for i, j in poly_edges:
            zm = 0.5 * (pz_p[i] + pz_p[j])
            dn = float(np.clip((zm + 1.2) / 2.4, 0.20, 1.0))
            p_segs.append([(px_p[i], py_p[i]), (px_p[j], py_p[j])])
            p_zs.append(float(zm))
            p_cols.append((0.55 + 0.40 * dn, 0.70 + 0.26 * dn, 0.88 + 0.12 * dn, (0.22 + 0.50 * dn) * lum_l))
            p_lws.append(0.85 + 0.95 * dn)
        po = np.argsort(p_zs)
        ax.add_collection(LineCollection(
            [p_segs[i] for i in po], colors=[p_cols[i] for i in po], linewidths=[p_lws[i] for i in po],
            capstyle="round", zorder=4,
        ))
        ax.scatter(px_p, py_p, s=16 * sc_l, color="#C8DDF5", alpha=0.65 * lum_l, zorder=5)

        # SANA's literal 10-node homoiconic GraphLan crystal inside the left crystalline cage!
        npts = []
        for idx in range(n_nodes):
            X0, Y0, Z0 = _s3_to_r3(
                z1[idx] * np.exp(1j * theta_l),
                z2[idx] * np.exp(1j * theta_l),
                math.radians(26.0), math.radians(15.0),
            )
            px0, py0, pz0 = _proj2d(X0, Y0, Z0, el_l, az_l * 0.5)
            npts.append((CX_L + float(px0) * (0.37 * sc_l), CY + float(py0) * (0.37 * sc_l), float(pz0)))

        for u_i, v_i in graph_edges:
            x1, y1, _ = npts[u_i]
            x2, y2, _ = npts[v_i]
            is_cyc = (u_i, v_i) in cycle_edges or (v_i, u_i) in cycle_edges
            if is_cyc:
                ax.plot([x1, x2], [y1, y2], color="#FFD666", alpha=0.16 * lum_l, lw=8.0, solid_capstyle="round", zorder=7)
                ax.plot([x1, x2], [y1, y2], color="#0B0F1A", alpha=0.85, lw=4.8, solid_capstyle="round", zorder=8)
                ax.plot([x1, x2], [y1, y2], color="#FFD966", alpha=min(1.0, lum_l + 0.12), lw=2.4 * (0.75 + 0.35 * w1), solid_capstyle="round", zorder=9)
            else:
                ax.plot([x1, x2], [y1, y2], color="#0B0F1A", alpha=0.80, lw=3.8, solid_capstyle="round", zorder=7)
                ax.plot([x1, x2], [y1, y2], color="#EFF6FF", alpha=lum_l, lw=1.7 * (0.75 + 0.35 * w1), solid_capstyle="round", zorder=8)

        for idx, (px, py, _) in enumerate(npts):
            is_cyc = idx in cycle_nodes
            sz = (56 if is_cyc else 40) * (0.65 + 0.50 * w1)
            ax.scatter([px], [py], s=sz * 2.0, color="#0B0F1A", zorder=10)
            ax.scatter([px], [py], s=sz, color="#FFE38A" if is_cyc else "#FFFFFF",
                       edgecolors="#D99A2B" if is_cyc else "#6FA3DC",
                       linewidths=1.0, alpha=min(1.0, lum_l + 0.15), zorder=11)

        # -----------------------------------------------------------------
        # 3. RIGHT ENGINE: CONTINUOUS MATH / HOPF DUAL (L2 ○)
        #    3 coaxial sculpted iridescent Hopf shells rotating smoothly in SO(4)!
        # -----------------------------------------------------------------
        segs_r, cols_r, lws_r, zs_r = [], [], [], []
        for s_idx, phi_frac, w1_f, w2_f in shell_fibers:
            phase_shift = np.exp(1j * (0.5 * ang))
            X, Y, Z = _s3_to_r3(w1_f * phase_shift, w2_f * phase_shift, alpha_r, beta_r)
            px, py, pz = _proj2d(X, Y, Z, el_r, az_r)
            nx = CX_R + px * (0.40 * sc_r)
            ny = CY + py * (0.40 * sc_r)
            lw_base = (2.10 if s_idx == 0 else (2.30 if s_idx == 1 else 2.50)) * (0.72 + 0.42 * w2)
            pts = np.column_stack([nx, ny])
            seg_arr = np.stack([pts[:-1], pts[1:]], axis=1)
            zm = 0.5 * (pz[:-1] + pz[1:])
            d_n = np.clip((zm + 1.8) / 3.6, 0.15, 1.0)
            shimmer = (phi_frac + u * (0.15 if s_idx == 0 else -0.15)) % 1.0
            for j in range(len(zm)):
                segs_r.append(seg_arr[j])
                zs_r.append(float(zm[j]))
                cols_r.append(_shell_color(s_idx, shimmer, float(d_n[j]), lum_r))
                lws_r.append(lw_base * (0.72 + 0.48 * float(d_n[j])))

        ro = np.argsort(zs_r)
        ax.add_collection(LineCollection(
            [segs_r[i] for i in ro], colors=[cols_r[i] for i in ro], linewidths=[lws_r[i] for i in ro],
            capstyle="round", joinstyle="round", zorder=6,
        ))

        # -----------------------------------------------------------------
        # 4. MINIMALIST LABELS + LIVE CONSERVED MDL BALANCE SLIDER (w1 + w2 = 1)
        # -----------------------------------------------------------------
        # Engine headers subtly brightening with active MDL weight
        ax.text(CX_L, 0.90, "DISCRETE GRAPH  (L1 □)", color="#DCE9FA", alpha=0.45 + 0.55 * w1,
                fontsize=8.5, ha="center", va="center", family="DejaVu Sans", zorder=100)
        ax.text(0.0, 0.90, "WORMHOLE  (□ ⋈ ○)", color="#F5CA5C", alpha=0.45 + 0.55 * activity,
                fontsize=8.0, ha="center", va="center", family="DejaVu Sans", zorder=100)
        ax.text(CX_R, 0.90, "CONTINUOUS MATH  (L2 ○)", color="#B7ECE2", alpha=0.45 + 0.55 * w2,
                fontsize=8.5, ha="center", va="center", family="DejaVu Sans", zorder=100)

        # Conserved MDL Balance Bar at y = -0.68
        bar_y = -0.67
        bar_half = 0.78
        # Left & right track segments colored subtly by active weight
        bead_x = (w2 - w1) * bar_half  # -0.64*bar_half (L1 peak) .. 0 (50/50) .. +0.64*bar_half (L2 peak)
        ax.plot([-bar_half, bar_half], [bar_y, bar_y], color="#263248", lw=2.2, solid_capstyle="round", zorder=90)
        ax.plot([0.0, 0.0], [bar_y - 0.03, bar_y + 0.03], color="#4D607F", lw=1.2, zorder=91)
        # Active tension glow from center to current balance bead
        glow_col = "#A7C8F0" if bead_x < 0 else "#7EE0D2"
        ax.plot([0.0, bead_x], [bar_y, bar_y], color=glow_col, alpha=0.80, lw=2.6, solid_capstyle="round", zorder=92)
        # Luminous golden Kintsugi balance bead
        ax.scatter([bead_x], [bar_y], s=140, color="#F5C556", alpha=0.22, zorder=93)
        ax.scatter([bead_x], [bar_y], s=42, color="#FFE38A", edgecolors="#FFFFFF", linewidths=0.9, zorder=94)

        pct1 = int(round(100 * w1))
        pct2 = 100 - pct1
        ax.text(-bar_half - 0.08, bar_y, f"L1  {pct1:2d}%", color="#B9D2EE", alpha=0.55 + 0.45 * w1,
                fontsize=7.6, ha="right", va="center", family="DejaVu Sans", zorder=100)
        ax.text(bar_half + 0.08, bar_y, f"{pct2:2d}%  L2", color="#A0E4D8", alpha=0.55 + 0.45 * w2,
                fontsize=7.6, ha="left", va="center", family="DejaVu Sans", zorder=100)

        # Clean centered SANA wordmark beneath
        ax.text(0.0, -0.89, "S  A  N  A", color="#F2F6FC", fontsize=24, ha="center", va="center",
                family="DejaVu Sans", zorder=100)

        ax.set_xlim(-1.92, 1.92)
        ax.set_ylim(-1.08, 1.08)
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

    # Crisp 2-pass palette-optimized infinite-loop GIF (640x360 @ 20fps)
    pal_path = out_dir / "_sana_dual_palette.png"
    subprocess.run([
        ffmpeg_exe, "-y", "-i", str(mp4_path),
        "-vf", "fps=20,scale=640:360:flags=lanczos,palettegen=stats_mode=diff",
        str(pal_path),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([
        ffmpeg_exe, "-y", "-i", str(mp4_path), "-i", str(pal_path),
        "-lavfi", "fps=20,scale=640:360:flags=lanczos [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3",
        "-loop", "0", str(gif_path),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pal_path.unlink(missing_ok=True)

    # Save 3x2 widescreen storyboard QA contact sheet
    row1 = np.concatenate([qa_frames[qa_indices[0]], qa_frames[qa_indices[1]], qa_frames[qa_indices[2]]], axis=1)
    row2 = np.concatenate([qa_frames[qa_indices[3]], qa_frames[qa_indices[4]], qa_frames[qa_indices[5]]], axis=1)
    Image.fromarray(np.concatenate([row1, row2], axis=0)).save(out_dir / "sana_dual_model_balance_qa_storyboard.png")

    print(
        f"Rendered {n_frames} frames ({n_frames/fps:.1f}s @ {fps}fps, {width_px}x{height_px}) in {time.time()-t_start:.1f}s -> "
        f"{mp4_path.name} ({mp4_path.stat().st_size/1024:.0f} KB), "
        f"{gif_path.name} ({gif_path.stat().st_size/1024:.0f} KB)"
    )


if __name__ == "__main__":
    art_dir = pathlib.Path("/home/agy/.gemini/antigravity-cli/brain/5543c501-f96e-40fe-8ebb-74a6169f4217")
    render_dual_balance_loop(art_dir)
