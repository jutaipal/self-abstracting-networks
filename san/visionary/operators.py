"""Subtractive, Stereotypic, and Nested Macro-Invariant Vision Operators (`san.visionary.operators`).

Pure stdlib + NumPy (zero Torch / SciPy dependencies) implementing the three complementary
geometric creative/discovery operators alongside expansive beyond-horizon jumps:

  1. `SubtractiveVisionOperator` (Bauhaus / Clean Scandi / Minimalist Pruning):
       Strips clutter/ornament axes (`z_clutter -> clutter_shrink * z_clutter`, default 0.0)
       to leave only `keep_k` load-bearing structural dimensions & calm negative space.
  2. `StereotypicVisionOperator` (Archetypal Peak-Shift Distillation):
       Annihilates 100% of secondary orthogonal clutter (`z_perp -> 0`) AND amplifies the
       top `main_k` defining essence dimensions by `sharpen_alpha > 1.0`.
  3. `NestedMacroInvariantOperator` (Red Plenty Theorem 3 Macro-Locked Micro-Injection):
       Holds `macro_dims` bit-for-bit invariant (`z_out[macro] == z0[macro]`) while injecting
       a sparse `micro_k`-axis burst strictly inside the open complement coordinates.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np


VALID_VISION_MODES = ("expansive", "subtractive", "stereotypic", "nested")


class SubtractiveVisionOperator:
    """Strips clutter/ornament dimensions while preserving only `keep_k` load-bearing axes."""

    def __init__(self, *, keep_k: int = 2, clutter_shrink: float = 0.0, standardize: bool = False) -> None:
        self.keep_k = max(1, int(keep_k))
        self.clutter_shrink = float(np.clip(clutter_shrink, 0.0, 1.0))
        self.standardize = bool(standardize)
        self.mu_: Optional[np.ndarray] = None
        self.sd_: Optional[np.ndarray] = None
        self.U_struct_: Optional[np.ndarray] = None
        self.clutter_dir_: Optional[np.ndarray] = None

    def fit(
        self,
        Z_cloud: Any,
        *,
        Z_clutter: Optional[Any] = None,
        Z_clean: Optional[Any] = None,
    ) -> "SubtractiveVisionOperator":
        Z = np.asarray(Z_cloud, dtype=np.float64)
        if Z.ndim != 2 or Z.shape[0] < 2 or Z.shape[1] < 1:
            raise ValueError(f"Z_cloud must be 2D with N >= 2 and D >= 1, got {Z.shape}")
        self.mu_ = Z.mean(axis=0)
        if self.standardize:
            raw_sd = Z.std(axis=0)
            self.sd_ = np.where(raw_sd > 1e-8, raw_sd, 1.0)
            Zs = np.where(raw_sd[None, :] > 1e-8, (Z - self.mu_[None, :]) / self.sd_[None, :], 0.0)
        else:
            self.sd_ = np.ones(Z.shape[1], dtype=np.float64)
            Zs = Z - self.mu_[None, :]
        cov = (Zs.T @ Zs) / float(len(Zs))
        evals, evecs = np.linalg.eigh(0.5 * (cov + cov.T))
        order = np.argsort(-evals)
        k = min(self.keep_k, Z.shape[1])
        self.U_struct_ = evecs[:, order[:k]]

        if Z_clutter is not None and Z_clean is not None:
            mc = (np.asarray(Z_clutter, dtype=np.float64).mean(axis=0) - self.mu_) / self.sd_
            mn = (np.asarray(Z_clean, dtype=np.float64).mean(axis=0) - self.mu_) / self.sd_
            d = mc - mn
            dn = float(np.linalg.norm(d))
            self.clutter_dir_ = (d / dn) if dn > 1e-9 else None
        else:
            self.clutter_dir_ = None
        return self

    def transform(
        self,
        z: Any,
        *,
        strip_clutter_strength: float = 1.0,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        if self.mu_ is None or self.sd_ is None or self.U_struct_ is None:
            raise RuntimeError("SubtractiveVisionOperator must be fitted before transform().")
        zs = (np.asarray(z, dtype=np.float64).ravel() - self.mu_) / self.sd_
        if self.clutter_dir_ is not None:
            c_proj = float(np.dot(zs, self.clutter_dir_))
            if c_proj > 0.0:
                zs = zs - float(strip_clutter_strength) * c_proj * self.clutter_dir_
        z_struct = self.U_struct_ @ (self.U_struct_.T @ zs)
        z_clutter = zs - z_struct
        tot_e = float(np.dot(zs, zs)) + 1e-12
        clut_e = float(np.dot(z_clutter, z_clutter))
        zs_out = z_struct + self.clutter_shrink * z_clutter
        out_e = float(np.dot(zs_out, zs_out)) + 1e-12
        clutter_omitted_pct = float(100.0 * (1.0 - (self.clutter_shrink ** 2)) * (clut_e / tot_e))
        main_purity = float(np.dot(z_struct, z_struct) / out_e)
        return zs_out * self.sd_ + self.mu_, {
            "clutter_omitted_pct": round(clutter_omitted_pct, 2),
            "main_axis_purity": round(main_purity, 4),
            "retained_energy_ratio": round(out_e / tot_e, 4),
        }


class StereotypicVisionOperator:
    """Peak-shift archetypal operator: omits 100% of secondary clutter and sharpens top `main_k` axes."""

    def __init__(self, *, main_k: int = 2, sharpen_alpha: float = 1.75, standardize: bool = False) -> None:
        self.main_k = max(1, int(main_k))
        self.sharpen_alpha = max(1.0, float(sharpen_alpha))
        self.standardize = bool(standardize)
        self.mu_: Optional[np.ndarray] = None
        self.sd_: Optional[np.ndarray] = None
        self.U_main_: Optional[np.ndarray] = None

    def fit(self, Z_concept: Any, *, Z_background: Optional[Any] = None) -> "StereotypicVisionOperator":
        Z = np.asarray(Z_concept, dtype=np.float64)
        if Z.ndim != 2 or Z.shape[0] < 2 or Z.shape[1] < 1:
            raise ValueError(f"Z_concept must be 2D with N >= 2 and D >= 1, got {Z.shape}")
        self.mu_ = (
            np.asarray(Z_background, dtype=np.float64).mean(axis=0)
            if Z_background is not None
            else Z.mean(axis=0)
        )
        if self.standardize:
            raw_sd = Z.std(axis=0)
            self.sd_ = np.where(raw_sd > 1e-8, raw_sd, 1.0)
            Zs = np.where(raw_sd[None, :] > 1e-8, (Z - self.mu_[None, :]) / self.sd_[None, :], 0.0)
        else:
            self.sd_ = np.ones(Z.shape[1], dtype=np.float64)
            Zs = Z - self.mu_[None, :]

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
                cov = (Zs_rem.T @ Zs_rem) / float(len(Zs_rem))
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
            cov = (Zs.T @ Zs) / float(len(Zs))
            evals, evecs = np.linalg.eigh(0.5 * (cov + cov.T))
            order = np.argsort(-evals)
            self.U_main_ = evecs[:, order[: min(self.main_k, Z.shape[1])]]
        return self

    def transform(self, z: Any) -> Tuple[np.ndarray, Dict[str, float]]:
        if self.mu_ is None or self.sd_ is None or self.U_main_ is None:
            raise RuntimeError("StereotypicVisionOperator must be fitted before transform().")
        zs = (np.asarray(z, dtype=np.float64).ravel() - self.mu_) / self.sd_
        z_main = self.U_main_ @ (self.U_main_.T @ zs)
        z_clut = zs - z_main
        tot_e = float(np.dot(zs, zs)) + 1e-12
        clut_e = float(np.dot(z_clut, z_clut))
        zs_out = self.sharpen_alpha * z_main
        sharpen_ratio = float(np.linalg.norm(zs_out) / (np.linalg.norm(z_main) + 1e-12))
        return zs_out * self.sd_ + self.mu_, {
            "clutter_omitted_pct": round(100.0 * clut_e / tot_e, 2),
            "main_axis_purity": 1.0,
            "sharpen_factor": round(sharpen_ratio, 3),
        }


class NestedMacroInvariantOperator:
    """Locks `macro_dims` bit-for-bit fixed while injecting a sparse `micro_k`-axis burst in open slots."""

    def __init__(
        self,
        *,
        macro_dims: Sequence[int],
        micro_k: int = 2,
        inject_scale: float = 1.6,
    ) -> None:
        self.macro_dims = tuple(sorted({int(i) for i in macro_dims}))
        self.micro_k = max(1, int(micro_k))
        self.inject_scale = float(inject_scale)

    def inject(
        self,
        z_macro: Any,
        z_micro_source: Any,
        *,
        sd: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        zm = np.asarray(z_macro, dtype=np.float64).ravel().copy()
        zs = np.asarray(z_micro_source, dtype=np.float64).ravel()
        if zm.shape != zs.shape:
            raise ValueError(f"z_macro shape {zm.shape} != z_micro_source shape {zs.shape}")
        D = len(zm)
        macro_set = {i for i in self.macro_dims if 0 <= i < D}
        open_dims = [i for i in range(D) if i not in macro_set]
        if not open_dims:
            return zm, {"macro_dims": sorted(macro_set), "injected_dims": [], "max_macro_drift": 0.0}

        scale_v = np.ones(D, dtype=np.float64) if sd is None else np.where(np.asarray(sd) > 1e-8, sd, 1.0)
        delta_norm = np.abs(zs - zm) / scale_v
        ranked_open = sorted(open_dims, key=lambda i: float(delta_norm[i]), reverse=True)
        chosen = ranked_open[: min(self.micro_k, len(ranked_open))]

        z_out = zm.copy()
        for idx in chosen:
            z_out[idx] = zm[idx] + self.inject_scale * (zs[idx] - zm[idx])
        macro_drift = max((abs(float(z_out[i] - zm[i])) for i in macro_set), default=0.0)
        return z_out, {
            "macro_dims": sorted(macro_set),
            "injected_dims": sorted(chosen),
            "max_macro_drift": float(macro_drift),
        }


__all__ = [
    "NestedMacroInvariantOperator",
    "StereotypicVisionOperator",
    "SubtractiveVisionOperator",
    "VALID_VISION_MODES",
]
