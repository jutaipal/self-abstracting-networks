"""Mathematical Operators for Subtractive (Bauhaus / Clean Scandi) & Stereotypic (Archetypal Peak-Shift) Visions.

Unifies the three fundamental geometric regimes of visionary creativity in any representation space Z in R^{N x D}:
  1. Expansive / Beyond-Horizon Vision (Stages 14-24):
       z* = z0 + R * u_orth   (jump outward along an under-explored road-less-travelled)
  2. Subtractive Vision (Bauhaus, Clean Scandinavian Lines, Arvo Part, Hemingway):
       z* = Pi_{S_clean}(z0)  (zero out clutter/ornament axes -> L0 sparse structural purity & negative space)
  3. Stereotypic / Archetypal Vision (Brancusi, Picasso's Bull, Dieter Rams, Peak-Shift Essence):
       z* = mu_clean + alpha * Pi_{U_main}(z0 - mu_clean)
       (omit 100% of orthogonal clutter AND amplify the top 1-2 defining essence dimensions by alpha > 1.3!)
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple
import numpy as np


class SubtractiveVisionOperator:
    """Strips clutter/ornament dimensions while preserving only k load-bearing structural axes."""

    def __init__(self, *, keep_k: int = 2, clutter_shrink: float = 0.0) -> None:
        self.keep_k = max(1, int(keep_k))
        self.clutter_shrink = float(np.clip(clutter_shrink, 0.0, 1.0))
        self.mu_: Optional[np.ndarray] = None
        self.sd_: Optional[np.ndarray] = None
        self.U_struct_: Optional[np.ndarray] = None
        self.clutter_dir_: Optional[np.ndarray] = None

    def fit(
        self,
        Z_cloud: np.ndarray,
        *,
        Z_clutter: Optional[np.ndarray] = None,
        Z_clean: Optional[np.ndarray] = None,
    ) -> "SubtractiveVisionOperator":
        Z = np.asarray(Z_cloud, dtype=np.float64)
        self.mu_ = Z.mean(axis=0)
        self.sd_ = Z.std(axis=0) + 1e-8
        Zs = (Z - self.mu_) / self.sd_
        cov = (Zs.T @ Zs) / max(len(Zs), 1)
        evals, evecs = np.linalg.eigh(0.5 * (cov + cov.T))
        order = np.argsort(-evals)
        k = min(self.keep_k, Z.shape[1])
        self.U_struct_ = evecs[:, order[:k]]  # (D, k)

        if Z_clutter is not None and Z_clean is not None:
            mc = (np.asarray(Z_clutter, dtype=np.float64).mean(axis=0) - self.mu_) / self.sd_
            mn = (np.asarray(Z_clean, dtype=np.float64).mean(axis=0) - self.mu_) / self.sd_
            d = mc - mn
            dn = float(np.linalg.norm(d))
            self.clutter_dir_ = (d / dn) if dn > 1e-9 else None
        else:
            self.clutter_dir_ = None
        return self

    def transform(self, z: np.ndarray, *, strip_clutter_strength: float = 1.0) -> Tuple[np.ndarray, Dict[str, float]]:
        assert self.mu_ is not None and self.sd_ is not None and self.U_struct_ is not None
        zs = (np.asarray(z, dtype=np.float64) - self.mu_) / self.sd_
        # 1. Remove explicit clutter/ornament axis if fitted
        if self.clutter_dir_ is not None:
            c_proj = float(np.dot(zs, self.clutter_dir_))
            if c_proj > 0.0:
                zs = zs - float(strip_clutter_strength) * c_proj * self.clutter_dir_
        # 2. Decompose into load-bearing structural subspace U_struct vs orthogonal ornament/clutter
        z_struct = self.U_struct_ @ (self.U_struct_.T @ zs)
        z_clutter = zs - z_struct
        tot_e = float(np.dot(zs, zs)) + 1e-12
        clut_e = float(np.dot(z_clutter, z_clutter))
        zs_out = z_struct + self.clutter_shrink * z_clutter
        out_e = float(np.dot(zs_out, zs_out)) + 1e-12
        clutter_omitted_pct = float(100.0 * (1.0 - (self.clutter_shrink ** 2)) * (clut_e / tot_e))
        main_purity = float(np.dot(z_struct, z_struct) / out_e)
        return zs_out * self.sd_ + self.mu_, dict(
            clutter_omitted_pct=round(clutter_omitted_pct, 2),
            main_axis_purity=round(main_purity, 4),
            retained_energy_ratio=round(out_e / tot_e, 4),
        )


class StereotypicVisionOperator:
    """Peak-shift archetypal operator: omits 100% of secondary clutter AND sharpens the top main dimensions."""

    def __init__(self, *, main_k: int = 2, sharpen_alpha: float = 1.75) -> None:
        self.main_k = max(1, int(main_k))
        self.sharpen_alpha = max(1.0, float(sharpen_alpha))
        self.mu_: Optional[np.ndarray] = None
        self.sd_: Optional[np.ndarray] = None
        self.U_main_: Optional[np.ndarray] = None

    def fit(self, Z_concept: np.ndarray, *, Z_background: Optional[np.ndarray] = None) -> "StereotypicVisionOperator":
        Z = np.asarray(Z_concept, dtype=np.float64)
        self.mu_ = (
            np.asarray(Z_background, dtype=np.float64).mean(axis=0)
            if Z_background is not None
            else Z.mean(axis=0)
        )
        self.sd_ = Z.std(axis=0) + 1e-8
        Zs = (Z - self.mu_) / self.sd_
        # Top defining axes: combine concept mean displacement (if Z_background given) + leading PCs
        if Z_background is not None:
            mean_dir = Zs.mean(axis=0)
            mn = float(np.linalg.norm(mean_dir))
            basis = []
            if mn > 1e-9:
                u0 = mean_dir / mn
                basis.append(u0)
                Zs_rem = Zs - np.outer(Zs @ u0, u0)
            else:
                Zs_rem = Zs
            rem_k = max(0, self.main_k - len(basis))
            if rem_k > 0:
                cov = (Zs_rem.T @ Zs_rem) / max(len(Zs_rem), 1)
                evals, evecs = np.linalg.eigh(0.5 * (cov + cov.T))
                order = np.argsort(-evals)
                for idx in order[:rem_k]:
                    v = evecs[:, idx]
                    for b in basis:
                        v = v - float(np.dot(v, b)) * b
                    vn = float(np.linalg.norm(v))
                    if vn > 1e-9:
                        basis.append(v / vn)
            self.U_main_ = np.column_stack(basis) if basis else np.eye(Z.shape[1], min(self.main_k, Z.shape[1]))
        else:
            cov = (Zs.T @ Zs) / max(len(Zs), 1)
            evals, evecs = np.linalg.eigh(0.5 * (cov + cov.T))
            order = np.argsort(-evals)
            self.U_main_ = evecs[:, order[:min(self.main_k, Z.shape[1])]]
        return self

    def transform(self, z: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        assert self.mu_ is not None and self.sd_ is not None and self.U_main_ is not None
        zs = (np.asarray(z, dtype=np.float64) - self.mu_) / self.sd_
        z_main = self.U_main_ @ (self.U_main_.T @ zs)
        z_clut = zs - z_main
        tot_e = float(np.dot(zs, zs)) + 1e-12
        clut_e = float(np.dot(z_clut, z_clut))
        # Peak-shift amplify defining dimensions + annihilate 100% of orthogonal clutter!
        zs_out = self.sharpen_alpha * z_main
        sharpen_ratio = float(np.linalg.norm(zs_out) / (np.linalg.norm(z_main) + 1e-12))
        return zs_out * self.sd_ + self.mu_, dict(
            clutter_omitted_pct=round(100.0 * clut_e / tot_e, 2),
            main_axis_purity=1.0,
            sharpen_factor=round(sharpen_ratio, 3),
        )


def subtract_clutter_clip_embedding(
    e_prompt: np.ndarray,
    e_clutter: np.ndarray,
    e_clean: np.ndarray,
    *,
    subtract_strength: float = 0.65,
    sharpen_alpha: float = 1.0,
) -> np.ndarray:
    """Apply Subtractive Clutter-Omission & optional Stereotypic Peak-Shift directly in CLIP-768D token space!

    1. Forms unit clutter direction `v_clut = normalize(e_clutter - e_clean)`.
    2. Projects out clutter component from `e_prompt` and shifts slightly away from clutter toward clean negative space.
    3. When `sharpen_alpha > 1.0`, sharpens the clean subject component `(e_sub - e_clean)` by `sharpen_alpha`
       (Peak-Shift Archetype Amplification!) while preserving original token-embedding L2 norm!
    """
    ep = np.asarray(e_prompt, dtype=np.float64)
    ec = np.asarray(e_clutter, dtype=np.float64)
    en = np.asarray(e_clean, dtype=np.float64)
    orig_norms = np.linalg.norm(ep, axis=-1, keepdims=True) + 1e-8

    v_clut = ec - en
    v_clut = v_clut / (np.linalg.norm(v_clut, axis=-1, keepdims=True) + 1e-8)

    # Subtract clutter projection per token
    proj = np.sum((ep - en) * v_clut, axis=-1, keepdims=True)
    e_sub = ep - float(subtract_strength) * np.maximum(proj, 0.0) * v_clut - 0.14 * float(subtract_strength) * v_clut * orig_norms

    if sharpen_alpha > 1.001:
        # Stereotypic Peak-Shift: sharpen the pure subject delta relative to neutral clean ground!
        delta = e_sub - en
        # Also remove any residual component along v_clut
        delta = delta - np.sum(delta * v_clut, axis=-1, keepdims=True) * v_clut
        e_sub = en + float(sharpen_alpha) * delta

    # Restore exact token-wise L2 norm so SD-Turbo cross-attention stays razor-sharp & artefact-free!
    new_norms = np.linalg.norm(e_sub, axis=-1, keepdims=True) + 1e-8
    return (e_sub * (orig_norms / new_norms)).astype(np.float32)
