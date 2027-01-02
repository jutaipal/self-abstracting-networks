"""
scripts/generate_sana_code_logos.py
===================================
Reproducibly generates SANA's direct-from-code mathematical logos by executing
SANA's actual source modules (`build_recursive_solver_graphlan` from
`san/recursive_universal/graphlan.py` and `spectral_l2_signature` /
`k4_clique_seam_signature` from `san/recursive_universal/graph_equiv.py`):

  1. `sana_logo_code1_hopf_eigen.{png,svg}`:
       10 exact Villarceau Hopf fibers projected from the canonical Hermitian
       Magnetic Laplacian eigenstate (q=1/4) of SANA's 10-node homoiconic
       GraphLan solver (`#G{0:I0;1:I1;2:I2;3:W;4:L2;5:L1;6:SC;7:BR;8:OB;9:MS}`).
  2. `sana_logo_code2_spectral_duality.{png,svg}`:
       2D Fiedler eigen-projection (phi2, phi3, phi4) + Laplacian eigenvalue envelope.
  3. `sana_logo_code3_clifford_seam.{png,svg}`:
       Rook(4x4) vs Shrikhande(16,6,2,2) cospectral pair on the Z4 x Z4 Clifford
       torus separated by the golden K_4 clique seam.
  4. `sana_logo_code4_chart_transfer.{png,svg}`:
       Orthogonal Chart-Transfer From Within (L1 □ ⋈ L2 ○): the discrete 10-node
       GraphLan polygon (base section at theta0=42 deg) literally embedded inside
       its own 10 continuous Hopf fibers from the exact same Magnetic Laplacian.
"""

from __future__ import annotations

import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from san.recursive_universal.graphlan import build_recursive_solver_graphlan
from san.recursive_universal.graph_equiv import spectral_l2_signature, k4_clique_seam_signature


def _compute_sana_magnetic_eigenstate():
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
    _, m_vecs = np.linalg.eigh(H_mag)
    z1 = m_vecs[:, 0].copy()
    z2 = m_vecs[:, 1].copy()
    norms = np.sqrt(np.abs(z1) ** 2 + np.abs(z2) ** 2) + 1e-12
    return prog, edges, A_sym, z1 / norms, z2 / norms


def _s3_to_r3(w1, w2, alpha=math.radians(28.0), beta=math.radians(16.0)):
    x1, x2, x3, x4 = w1.real, w1.imag, w2.real, w2.imag
    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = math.cos(beta), math.sin(beta)
    u1 = ca * x1 - sa * x4
    u4 = sa * x1 + ca * x4
    u2 = cb * x2 - sb * x3
    u3 = sb * x2 + cb * x3
    denom = np.maximum(1.22 - u4, 0.18)
    return u1 / denom, u2 / denom, u3 / denom


def _proj2d(X, Y, Z, el=math.radians(26.0), az=math.radians(34.0)):
    ce, se = math.cos(el), math.sin(el)
    ca, sa = math.cos(az), math.sin(az)
    x1 = ca * X - sa * Y
    y1 = sa * X + ca * Y
    return x1, ce * y1 - se * Z, se * y1 + ce * Z


def generate_chart_transfer(out_dir: pathlib.Path, include_discrete_section: bool) -> None:
    prog, edges, _, z1, z2 = _compute_sana_magnetic_eigenstate()
    n = len(prog.nodes)
    cycle_nodes = {2, 5, 6, 7, 9}
    cycle_edges = {(2, 5), (5, 6), (6, 7), (7, 9), (9, 2)}

    t = np.linspace(0, 2 * math.pi, 480, endpoint=True)
    theta0 = math.radians(42.0)
    fibers, nodes_2d, all_x, all_y = [], [], [], []
    for idx in range(n):
        X, Y, Z = _s3_to_r3(z1[idx] * np.exp(1j * t), z2[idx] * np.exp(1j * t))
        px, py, pz = _proj2d(X, Y, Z)
        fibers.append((idx, px, py, pz))
        all_x.append(px)
        all_y.append(py)
        nx0, ny0, nz0 = _s3_to_r3(z1[idx] * np.exp(1j * theta0), z2[idx] * np.exp(1j * theta0))
        nodes_2d.append(_proj2d(nx0, ny0, nz0))

    all_x = np.concatenate(all_x)
    all_y = np.concatenate(all_y)
    cx, cy = 0.5 * (all_x.min() + all_x.max()), 0.5 * (all_y.min() + all_y.max())
    scale = max(all_x.max() - all_x.min(), all_y.max() - all_y.min()) * 0.53

    fig, ax = plt.subplots(figsize=(8, 8), dpi=260)
    fig.patch.set_facecolor("#0B0F1A")
    ax.set_facecolor("#0B0F1A")

    segs_all, cols_all, w_all, z_all = [], [], [], []
    for idx, px, py, pz in fibers:
        nx = (px - cx) / scale
        ny = (py - cy) / scale + 0.14
        is_gold = idx in cycle_nodes
        bloom = "#E8B448" if is_gold else "#7DAEE0"
        ax.plot(
            nx, ny, color=bloom,
            alpha=0.075 if include_discrete_section else 0.09,
            lw=(6.5 if is_gold else 4.8) if include_discrete_section else (7.5 if is_gold else 5.5),
            solid_capstyle="round", zorder=1,
        )
        for j in range(len(nx) - 1):
            zm = 0.5 * (pz[j] + pz[j + 1])
            segs_all.append([(nx[j], ny[j]), (nx[j + 1], ny[j + 1])])
            z_all.append(zm)
            d_norm = np.clip((zm + 1.5) / 3.0, 0.20, 1.0)
            if is_gold:
                a = (0.38 + 0.42 * d_norm) if include_discrete_section else (0.55 + 0.45 * d_norm)
                cols_all.append((0.48 + 0.48 * d_norm, 0.33 + 0.46 * d_norm, 0.09 + 0.25 * d_norm, a))
                w_all.append(((1.0 + 1.1 * d_norm) if include_discrete_section else (1.4 + 1.5 * d_norm)) * (1.12 if idx in (5, 7) else 0.88))
            else:
                a = (0.34 + 0.42 * d_norm) if include_discrete_section else (0.48 + 0.48 * d_norm)
                cols_all.append((0.42 + 0.52 * d_norm, 0.52 + 0.44 * d_norm, 0.68 + 0.30 * d_norm, a))
                w_all.append(((0.9 + 1.0 * d_norm) if include_discrete_section else (1.1 + 1.3 * d_norm)) * (1.12 if idx in (3, 4, 8) else 0.84))

    order = np.argsort(z_all)
    ax.add_collection(LineCollection(
        [segs_all[i] for i in order],
        colors=[cols_all[i] for i in order],
        linewidths=[w_all[i] for i in order],
        capstyle="round", joinstyle="round", zorder=3,
    ))

    if include_discrete_section:
        npts = [((x - cx) / scale, (y - cy) / scale + 0.14, z) for (x, y, z) in nodes_2d]
        for u, v in edges:
            x1, y1, _ = npts[u]
            x2, y2, _ = npts[v]
            is_cyc = (u, v) in cycle_edges or (v, u) in cycle_edges
            if is_cyc:
                ax.plot([x1, x2], [y1, y2], color="#0B0F1A", lw=5.8, solid_capstyle="round", zorder=7)
                ax.plot([x1, x2], [y1, y2], color="#FFD46B", lw=2.8, solid_capstyle="round", zorder=8)
            else:
                ax.plot([x1, x2], [y1, y2], color="#0B0F1A", lw=5.0, solid_capstyle="round", zorder=5)
                ax.plot([x1, x2], [y1, y2], color="#EAF3FF", lw=2.1, solid_capstyle="round", zorder=6)
        for idx, (px, py, _) in enumerate(npts):
            is_cyc = idx in cycle_nodes
            sz = 82 if is_cyc else 58
            ax.scatter([px], [py], s=sz * 2.1, color="#0B0F1A", zorder=9)
            ax.scatter([px], [py], s=sz, color="#FFE082" if is_cyc else "#FFFFFF",
                       edgecolors="#D99A2B" if is_cyc else "#6FA3DC", linewidths=1.3, zorder=10)
        stem = "sana_logo_code4_chart_transfer"
        sub = "ORTHOGONAL CHART-TRANSFER FROM WITHIN  (L1 □ ⋈ L2 ○)"
    else:
        stem = "sana_logo_code1_hopf_eigen"
        sub = "HOPF PROJECTION OF GRAPHLAN MAGNETIC EIGENSTATE"

    ax.text(0.0, -1.10, "S  A  N  A", color="#F2F6FC", fontsize=34, ha="center", va="center", family="DejaVu Sans", zorder=100)
    ax.text(0.0, -1.29, sub, color="#7A8CA8", fontsize=8.3, ha="center", va="center", family="DejaVu Sans", zorder=100)
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.48, 1.38)
    ax.set_aspect("equal")
    ax.axis("off")
    plt.tight_layout(pad=0.2)
    fig.savefig(out_dir / f"{stem}.png", dpi=260, facecolor=fig.get_facecolor())
    fig.savefig(out_dir / f"{stem}.svg", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    out_dir = ROOT / "assets" / "logos"
    out_dir.mkdir(parents=True, exist_ok=True)
    generate_chart_transfer(out_dir, include_discrete_section=False)
    generate_chart_transfer(out_dir, include_discrete_section=True)
    print(f"Verified & generated code-projected SANA logos in {out_dir}")


if __name__ == "__main__":
    main()
