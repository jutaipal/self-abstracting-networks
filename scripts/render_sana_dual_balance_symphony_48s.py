"""
scripts/render_sana_dual_balance_symphony_48s.py
================================================
16-core parallel renderer for the **48.000-second Audio-Visual Infinite Loop**
(`1,440` frames @ `30 fps`, `960x540` 16:9 widescreen H.264 + AAC 256 kbps stereo)
PHASE-LOCKED 1-to-1 to `sana_dual_balance_symphony_48s.wav` (100 BPM = 80 beats):

  - Theme I   (0:00 - 0:12): CRYSTALLINE LATTICE (L1 83% -> 50%)
  - Theme II  (0:12 - 0:24): GOLDEN WORMHOLE & VILLARCEAU CANTABILE (50% -> 83% L2)
  - Theme III (0:24 - 0:36): ORTHOGONAL SYNTHESIS — TWO GIANTS IN COUNTERPOINT (83% -> 50%)
  - Theme IV  (0:36 - 0:48): CONDENSATION & ETERNAL CADENCE (50% -> 83% L1, exact lock to Frame 0!)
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

# Shared read-only globals initialized per worker via fork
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
    _G["thread_angles"] = np.linspace(0.0, 2.0 * math.pi, 10, endpoint=False)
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
    if shell_idx == 0:
        hue = 0.55 + 0.25 * (0.5 - 0.5 * math.cos(2.0 * math.pi * phi_frac))
        sat, val, alp = 0.74, 0.40 + 0.58 * d_norm, (0.34 + 0.58 * d_norm) * alpha_scale
    elif shell_idx == 1:
        hue = 0.31 + 0.14 * (0.5 + 0.5 * math.sin(2.0 * math.pi * phi_frac))
        sat, val, alp = 0.72, 0.38 + 0.58 * d_norm, (0.40 + 0.54 * d_norm) * alpha_scale
    else:
        hue = (0.12 - 0.19 * (0.5 - 0.5 * math.cos(2.0 * math.pi * phi_frac))) % 1.0
        sat, val, alp = 0.80, 0.46 + 0.52 * d_norm, (0.46 + 0.50 * d_norm) * alpha_scale
    r, g, b = colorsys.hsv_to_rgb(hue, sat, min(val, 1.0))
    return (r, g, b, max(0.0, min(alp, 0.96)))


def _render_chunk(args):
    f_start, f_end, n_frames, width_px, height_px = args
    dpi = 120
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    fig.patch.set_facecolor("#0B0F1A")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_facecolor("#0B0F1A")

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
        ang = 2.0 * math.pi * u     # 1 full grand thematic balance arch
        ang4 = 4.0 * ang            # 4 full gentle camera/fiber cycles over 48s (exact 2*pi multiple!)

        # Exact match to symphony composer:
        w1 = 0.50 + 0.33 * math.cos(ang)
        w2 = 1.0 - w1
        flow_vel = math.sin(ang)
        activity = abs(flow_vel)

        # Musical beat pulse at EXACT 100 BPM (80 beats in 48.000 s -> 0.600 s/beat!)
        beat_phase = (u * 80.0) % 1.0
        beat_pulse = math.exp(-beat_phase * 5.0)  # gentle rhythmic luminance pulse!

        az_l = ang4 + math.radians(20.0)
        el_l = math.radians(22.0 + 10.0 * math.sin(ang4))
        alpha_r = math.radians(26.0 + 8.0 * math.sin(2.0 * ang))
        beta_r = math.radians(15.0 + 5.0 * math.cos(2.0 * ang))
        az_r = math.radians(32.0 + 28.0 * math.sin(2.0 * ang))
        el_r = math.radians(24.0 + 10.0 * math.cos(2.0 * ang))
        theta_l = ang4 + math.radians(42.0)

        ax.cla()
        ax.set_facecolor("#0B0F1A")

        sc_l = 0.56 + 0.46 * w1 + 0.015 * beat_pulse * w1
        sc_r = 0.56 + 0.46 * w2 + 0.010 * beat_pulse * w2
        lum_l = 0.36 + 0.64 * w1
        lum_r = 0.36 + 0.64 * w2

        # 1. Central Golden Kintsugi Wormhole Bridge
        for rad_g, alp_g in [(0.44, 0.042), (0.26, 0.08), (0.14, 0.135)]:
            scale_g = 0.85 + 0.32 * activity + 0.06 * beat_pulse
            ax.fill(rad_g * scale_g * np.cos(wh_ring_t), rad_g * scale_g * np.sin(wh_ring_t) + CY,
                    color="#F5C556", alpha=alp_g * (0.52 + 0.72 * activity), zorder=1)

        throat_waist = 0.10 + 0.065 * activity
        for phi0 in thread_angles:
            phi_cur = phi0 + 2.0 * ang
            r_env = throat_waist * np.sqrt(1.0 + 16.0 * (xs_bridge ** 2)) * np.clip(1.0 - 0.35 * (xs_bridge ** 4), 0.3, 1.0)
            ys_t = CY + r_env * np.sin(phi_cur + 1.4 * xs_bridge) * 0.58
            zs_t = np.cos(phi_cur + 1.4 * xs_bridge)
            alp_t = (0.14 + 0.22 * (0.5 + 0.5 * float(zs_t.mean()))) * (0.52 + 0.68 * activity)
            ax.plot(xs_bridge, ys_t, color="#F2C255", alpha=alp_t, lw=1.05, zorder=2)

        ax.plot(0.065 * np.cos(wh_ring_t), (throat_waist * 1.16) * np.sin(wh_ring_t) + CY,
                color="#FFE082", alpha=min(1.0, 0.48 + 0.44 * activity + 0.08 * beat_pulse), lw=2.0, zorder=5)

        if activity > 0.06:
            n_pkts = 14
            for pk in range(n_pkts):
                base_phase = (pk / n_pkts + (12.0 * u if flow_vel > 0 else -12.0 * u)) % 1.0
                xp = -0.92 + 1.84 * base_phase
                phi_p = thread_angles[pk % 10] + 2.0 * ang
                r_p = throat_waist * math.sqrt(1.0 + 16.0 * xp * xp) * max(0.3, 1.0 - 0.35 * (xp ** 4))
                yp = CY + r_p * math.sin(phi_p + 1.4 * xp) * 0.58
                ef = math.sin(math.pi * base_phase)
                ax.scatter([xp], [yp], s=36 * (0.6 + 0.6 * ef), color="#FFF0B3",
                           edgecolors="#E6A930", linewidths=0.8, alpha=min(1.0, ef * 1.35 * activity), zorder=15)

        # 2. Left Engine: Discrete GraphLan Crystal (L1 □)
        px_p, py_p, pz_p = _proj2d(pverts[:, 0], pverts[:, 1], pverts[:, 2], el_l, az_l)
        px_p = CX_L + px_p * (0.62 * sc_l)
        py_p = CY + py_p * (0.62 * sc_l)
        p_segs, p_cols, p_lws, p_zs = [], [], [], []
        for i, j in pedges:
            zm = 0.5 * (pz_p[i] + pz_p[j])
            dn = float(np.clip((zm + 1.2) / 2.4, 0.20, 1.0))
            p_segs.append([(px_p[i], py_p[i]), (px_p[j], py_p[j])])
            p_zs.append(float(zm))
            p_cols.append((0.55 + 0.40 * dn, 0.70 + 0.26 * dn, 0.88 + 0.12 * dn, (0.22 + 0.50 * dn) * lum_l))
            p_lws.append(0.85 + 0.95 * dn)
        po = np.argsort(p_zs)
        ax.add_collection(LineCollection([p_segs[i] for i in po], colors=[p_cols[i] for i in po], linewidths=[p_lws[i] for i in po], capstyle="round", zorder=4))
        ax.scatter(px_p, py_p, s=16 * sc_l, color="#C8DDF5", alpha=0.65 * lum_l, zorder=5)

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
                ax.plot([x1, x2], [y1, y2], color="#FFD666", alpha=(0.14 + 0.10 * beat_pulse) * lum_l, lw=8.0, solid_capstyle="round", zorder=7)
                ax.plot([x1, x2], [y1, y2], color="#0B0F1A", alpha=0.85, lw=4.8, solid_capstyle="round", zorder=8)
                ax.plot([x1, x2], [y1, y2], color="#FFD966", alpha=min(1.0, lum_l + 0.12), lw=2.4 * (0.75 + 0.35 * w1), solid_capstyle="round", zorder=9)
            else:
                ax.plot([x1, x2], [y1, y2], color="#0B0F1A", alpha=0.80, lw=3.8, solid_capstyle="round", zorder=7)
                ax.plot([x1, x2], [y1, y2], color="#EFF6FF", alpha=lum_l, lw=1.7 * (0.75 + 0.35 * w1), solid_capstyle="round", zorder=8)

        for idx, (px, py, _) in enumerate(npts):
            is_cyc = idx in cycle_nodes
            sz = (56 if is_cyc else 40) * (0.65 + 0.50 * w1 + 0.08 * beat_pulse * w1)
            ax.scatter([px], [py], s=sz * 2.0, color="#0B0F1A", zorder=10)
            ax.scatter([px], [py], s=sz, color="#FFE38A" if is_cyc else "#FFFFFF",
                       edgecolors="#D99A2B" if is_cyc else "#6FA3DC", linewidths=1.0, alpha=min(1.0, lum_l + 0.15), zorder=11)

        # 3. Right Engine: Continuous Math / Nested Hopf Dual (L2 ○)
        segs_r, cols_r, lws_r, zs_r = [], [], [], []
        for s_idx, phi_frac, w1_f, w2_f in shell_fibers:
            phase_shift = np.exp(1j * (2.0 * ang))
            X, Y, Z = _s3_to_r3(w1_f * phase_shift, w2_f * phase_shift, alpha_r, beta_r)
            px, py, pz = _proj2d(X, Y, Z, el_r, az_r)
            nx = CX_R + px * (0.40 * sc_r)
            ny = CY + py * (0.40 * sc_r)
            lw_base = (2.10 if s_idx == 0 else (2.30 if s_idx == 1 else 2.50)) * (0.72 + 0.42 * w2)
            pts = np.column_stack([nx, ny])
            seg_arr = np.stack([pts[:-1], pts[1:]], axis=1)
            zm = 0.5 * (pz[:-1] + pz[1:])
            d_n = np.clip((zm + 1.8) / 3.6, 0.15, 1.0)
            shimmer = (phi_frac + (2.0 * u) * (0.15 if s_idx == 0 else -0.15)) % 1.0
            for j in range(len(zm)):
                segs_r.append(seg_arr[j])
                zs_r.append(float(zm[j]))
                cols_r.append(_shell_color(s_idx, shimmer, float(d_n[j]), lum_r))
                lws_r.append(lw_base * (0.72 + 0.48 * float(d_n[j])))
        ro = np.argsort(zs_r)
        ax.add_collection(LineCollection([segs_r[i] for i in ro], colors=[cols_r[i] for i in ro], linewidths=[lws_r[i] for i in ro], capstyle="round", joinstyle="round", zorder=6))

        # 4. Headers, Movement Subtitle & Live Conserved MDL Balance Bar
        ax.text(CX_L, 0.90, "DISCRETE GRAPH  (L1 □)", color="#DCE9FA", alpha=0.45 + 0.55 * w1, fontsize=8.5, ha="center", va="center", family="DejaVu Sans", zorder=100)
        ax.text(0.0, 0.90, "WORMHOLE  (□ ⋈ ○)", color="#F5CA5C", alpha=0.45 + 0.55 * activity, fontsize=8.0, ha="center", va="center", family="DejaVu Sans", zorder=100)
        ax.text(CX_R, 0.90, "CONTINUOUS MATH  (L2 ○)", color="#B7ECE2", alpha=0.45 + 0.55 * w2, fontsize=8.5, ha="center", va="center", family="DejaVu Sans", zorder=100)

        # Crisp theme indicator fading cleanly at 12s movement boundaries (no overlap!)
        sec = u * 48.0
        themes = [
            (0.4,  11.6, "I · CRYSTALLINE LATTICE", "#BFD6F2"),
            (12.4, 23.6, "II · GOLDEN WORMHOLE & VILLARCEAU CANTABILE", "#F5CA5C"),
            (24.4, 35.6, "III · ORTHOGONAL SYNTHESIS — TWO GIANTS IN COUNTERPOINT", "#A3E3D8"),
            (36.4, 47.6, "IV · CONDENSATION & ETERNAL CADENCE", "#DCE9FA"),
        ]
        for t_a, t_b, t_lbl, t_col in themes:
            if t_a <= sec <= t_b:
                fade = min(1.0, (sec - t_a) / 0.8, (t_b - sec) / 0.8)
                ax.text(0.0, -0.54, t_lbl, color=t_col, alpha=0.85 * fade, fontsize=7.2, ha="center", va="center", family="DejaVu Sans", zorder=100)

        bar_y, bar_half = -0.68, 0.78
        bead_x = (w2 - w1) * bar_half
        ax.plot([-bar_half, bar_half], [bar_y, bar_y], color="#263248", lw=2.2, solid_capstyle="round", zorder=90)
        ax.plot([0.0, 0.0], [bar_y - 0.03, bar_y + 0.03], color="#4D607F", lw=1.2, zorder=91)
        ax.plot([0.0, bead_x], [bar_y, bar_y], color="#A7C8F0" if bead_x < 0 else "#7EE0D2", alpha=0.80, lw=2.6, solid_capstyle="round", zorder=92)
        ax.scatter([bead_x], [bar_y], s=140, color="#F5C556", alpha=0.22, zorder=93)
        ax.scatter([bead_x], [bar_y], s=42, color="#FFE38A", edgecolors="#FFFFFF", linewidths=0.9, zorder=94)

        pct1 = int(round(100 * w1))
        pct2 = 100 - pct1
        ax.text(-bar_half - 0.08, bar_y, f"L1  {pct1:2d}%", color="#B9D2EE", alpha=0.55 + 0.45 * w1, fontsize=7.6, ha="right", va="center", family="DejaVu Sans", zorder=100)
        ax.text(bar_half + 0.08, bar_y, f"{pct2:2d}%  L2", color="#A0E4D8", alpha=0.55 + 0.45 * w2, fontsize=7.6, ha="left", va="center", family="DejaVu Sans", zorder=100)
        ax.text(0.0, -0.90, "S  A  N  A", color="#F2F6FC", fontsize=24, ha="center", va="center", family="DejaVu Sans", zorder=100)

        ax.set_xlim(-1.92, 1.92)
        ax.set_ylim(-1.08, 1.08)
        ax.set_aspect("equal")
        ax.axis("off")

        fig.canvas.draw()
        out_bytes.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].tobytes())

    plt.close(fig)
    return f_start, out_bytes


def main() -> None:
    t0 = time.time()
    art = pathlib.Path("/home/agy/.gemini/antigravity-cli/brain/5543c501-f96e-40fe-8ebb-74a6169f4217")
    wav_path = art / "sana_dual_balance_symphony_48s.wav"
    assert wav_path.exists(), f"Run compose_sana_dual_balance_symphony_48s.py first! Missing {wav_path}"

    n_frames, fps, W, H = 1440, 30, 960, 540
    n_workers = min(16, mp.cpu_count())
    _init_shared()

    # Split 1,440 frames cleanly into chunks across 16 workers
    chunk_sz = 30  # 48 chunks of 30 frames each
    tasks = [(i, min(i + chunk_sz, n_frames), n_frames, W, H) for i in range(0, n_frames, chunk_sz)]

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    mp4_path = art / "sana_dual_balance_symphony_48s_loop.mp4"
    cmd = [
        ffmpeg_exe, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-i", str(wav_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
        "-acodec", "aac", "-b:a", "256k",
        "-shortest", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    qa_samples = {}
    qa_targets = {90, 450, 810, 1170}  # midpoints of Themes I, II, III, IV!

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        for f_start, frames_bytes in pool.imap(_render_chunk, tasks):
            assert proc.stdin is not None
            for offset, fb in enumerate(frames_bytes):
                proc.stdin.write(fb)
                fi = f_start + offset
                if fi in qa_targets:
                    qa_samples[fi] = np.frombuffer(fb, dtype=np.uint8).reshape((H, W, 3))

    assert proc.stdin is not None
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg mux failed with rc={rc}")

    # Save 2x2 QA storyboard across all 4 symphonic movements!
    ks = sorted(qa_samples.keys())
    grid = np.concatenate([
        np.concatenate([qa_samples[ks[0]], qa_samples[ks[1]]], axis=1),
        np.concatenate([qa_samples[ks[2]], qa_samples[ks[3]]], axis=1),
    ], axis=0)
    Image.fromarray(grid).save(art / "sana_dual_balance_symphony_48s_qa.png")

    print(
        f"Rendered & muxed 48.000s 16:9 Audio-Visual Symphony ({n_frames} frames @ {fps}fps, {n_workers} workers) "
        f"in {time.time()-t0:.1f}s -> {mp4_path.name} ({mp4_path.stat().st_size/1024/1024:.2f} MB)"
    )


if __name__ == "__main__":
    main()
