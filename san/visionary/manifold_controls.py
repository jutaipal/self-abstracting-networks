"""Riemannian Σ⁻¹ Control Projection (`RELAX`) & Orthogonal Micro-Craft Axis (`san.visionary.manifold_controls`).

Pure stdlib + NumPy (zero Torch / SciPy dependencies) generalizing two empirically validated
mechanisms from the cross-domain music (`HYPERTONE`) & visual (`METAPAINTER`) self-abstraction
experiments directly into the core ASA / visionary steering API:

  1. `SigmaInvControlProjector`:
     Empirically whitens M coupled steering controls (`B` in R^{D x M}) under the manifold's
     regularized precision matrix `Sigma^{-1}` (`G = B^T Sigma^{-1} B`, `P_orth = G^{-1/2}`),
     with a continuous `relax in [0, 1]` dial:
       - `relax = 0.0`: strictly projects controls onto the low-stress orthogonalized viable
         manifold (capping Mahalanobis radius at `radius_cap`), preventing contradictory slider
         combinations from collapsing effective dimensionality `D_eff`.
       - `relax = 1.0`: returns raw unprojected controls for intentional far-horizon exploration.
  2. `OrthogonalCraftAxisOperator`:
     Extracts an empirical micro-variation / organic craft axis (generalizing `LIVE!` at 88.3 deg
     in music and `HAND-MADE!` at 74.5 deg in visual art) and orthogonalizes it against any
     primary steering axis (`v_vis` / `v_hit`) in the Riemannian `Sigma^{-1}` metric so craft
     steering preserves the primary visionary/commercial coordinate bit-for-bit (`drift == 0`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class ControlProjectionResult:
    """Result of projecting a raw control vector through `SigmaInvControlProjector`."""

    u_raw: Tuple[float, ...]
    u_eff: Tuple[float, ...]
    stress_raw: float
    stress_eff: float
    stress_cut_pct: float
    relax: float
    locked_manifold: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SigmaInvControlProjector:
    """Empirical Riemannian Σ⁻¹ orthogonal control projector with continuous `RELAX` dial."""

    def __init__(
        self,
        *,
        ridge: float = 0.08,
        radius_cap: float = 2.2,
        bounds_low: Optional[Sequence[float]] = None,
        bounds_high: Optional[Sequence[float]] = None,
        control_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.ridge = max(1e-6, float(ridge))
        self.radius_cap = max(1e-3, float(radius_cap))
        self.bounds_low = None if bounds_low is None else np.asarray(bounds_low, dtype=np.float64).ravel()
        self.bounds_high = None if bounds_high is None else np.asarray(bounds_high, dtype=np.float64).ravel()
        self.control_names = None if control_names is None else tuple(str(n) for n in control_names)

        self.center_: Optional[np.ndarray] = None
        self.G_riem_: Optional[np.ndarray] = None
        self.P_orth_: Optional[np.ndarray] = None
        self.R_corr_: Optional[np.ndarray] = None
        self.cov_inv_: Optional[np.ndarray] = None

    def fit(
        self,
        Z_cloud: Any,
        control_basis: Any,
        *,
        center: Optional[Sequence[float]] = None,
        standardize: bool = False,
    ) -> "SigmaInvControlProjector":
        """Fit Σ⁻¹ control geometry from feature cloud `Z_cloud (N, D)` and basis `control_basis (D, M)`."""
        Z = np.asarray(Z_cloud, dtype=np.float64)
        B = np.asarray(control_basis, dtype=np.float64)
        if Z.ndim != 2 or Z.shape[0] < 3:
            raise ValueError(f"Z_cloud must be 2D with N >= 3, got {Z.shape}")
        if B.ndim != 2 or B.shape[0] != Z.shape[1] or B.shape[1] < 1:
            raise ValueError(f"control_basis must have shape ({Z.shape[1]}, M), got {B.shape}")

        M = B.shape[1]
        if standardize:
            mu = Z.mean(axis=0)
            sd = np.where(Z.std(axis=0) > 1e-8, Z.std(axis=0), 1.0)
            Zs = (Z - mu[None, :]) / sd[None, :]
        else:
            Zs = Z - Z.mean(axis=0, keepdims=True)

        cov = (Zs.T @ Zs) / float(max(1, Zs.shape[0] - 1)) + self.ridge * np.eye(Z.shape[1], dtype=np.float64)
        cov_inv = np.linalg.inv(0.5 * (cov + cov.T))
        G = B.T @ cov_inv @ B
        G = 0.5 * (G + G.T)

        evals, evecs = np.linalg.eigh(G)
        evals = np.maximum(evals, 1e-6)
        G_inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
        mean_diag = float(np.mean(np.diag(G_inv_sqrt)))
        P_orth = G_inv_sqrt / max(mean_diag, 1e-9)

        d_norm = np.sqrt(np.maximum(np.diag(G), 1e-12))
        R_corr = G / np.outer(d_norm, d_norm)

        self.cov_inv_ = cov_inv
        self.G_riem_ = G
        self.P_orth_ = P_orth
        self.R_corr_ = R_corr
        self.center_ = (
            np.zeros(M, dtype=np.float64)
            if center is None
            else np.asarray(center, dtype=np.float64).ravel()
        )
        if self.center_.shape != (M,):
            raise ValueError(f"center must have length {M}, got {self.center_.shape}")
        return self

    def project(self, u_raw: Sequence[float], *, relax: float = 0.0) -> ControlProjectionResult:
        """Project raw control vector `u_raw` with continuous `relax in [0, 1]`."""
        if self.center_ is None or self.G_riem_ is None or self.P_orth_ is None:
            raise RuntimeError("SigmaInvControlProjector must be fitted before project().")
        u = np.asarray(u_raw, dtype=np.float64).ravel()
        if u.shape != self.center_.shape:
            raise ValueError(f"u_raw length {len(u)} != expected {len(self.center_)}")

        du = u - self.center_
        stress_raw = float(max(0.0, du @ self.G_riem_ @ du))

        du_orth = self.P_orth_ @ du
        s_orth = float(max(0.0, du_orth @ self.G_riem_ @ du_orth))
        cap2 = self.radius_cap ** 2
        if s_orth > cap2:
            du_orth = du_orth * math.sqrt(cap2 / s_orth)

        u_locked = self.center_ + du_orth
        if self.bounds_low is not None:
            u_locked = np.maximum(u_locked, self.bounds_low)
        if self.bounds_high is not None:
            u_locked = np.minimum(u_locked, self.bounds_high)

        rlx = float(np.clip(relax, 0.0, 1.0))
        u_eff = (1.0 - rlx) * u_locked + rlx * u
        du_eff = u_eff - self.center_
        stress_eff = float(max(0.0, du_eff @ self.G_riem_ @ du_eff))
        cut_pct = 100.0 * max(0.0, 1.0 - stress_eff / max(stress_raw, 1e-12)) if stress_raw > 1e-12 else 0.0

        return ControlProjectionResult(
            u_raw=tuple(float(x) for x in u),
            u_eff=tuple(float(x) for x in u_eff),
            stress_raw=round(stress_raw, 6),
            stress_eff=round(stress_eff, 6),
            stress_cut_pct=round(cut_pct, 2),
            relax=round(rlx, 4),
            locked_manifold=bool(rlx < 0.35),
        )

    def to_dict(self) -> Dict[str, Any]:
        if self.center_ is None or self.G_riem_ is None or self.P_orth_ is None:
            raise RuntimeError("SigmaInvControlProjector must be fitted before to_dict().")
        return {
            "control_names": list(self.control_names) if self.control_names is not None else None,
            "center": [round(float(x), 6) for x in self.center_],
            "riemannian_gram": [[round(float(v), 6) for v in row] for row in self.G_riem_],
            "P_orth": [[round(float(v), 6) for v in row] for row in self.P_orth_],
            "radius_cap": float(self.radius_cap),
            "bounds_low": None if self.bounds_low is None else [float(x) for x in self.bounds_low],
            "bounds_high": None if self.bounds_high is None else [float(x) for x in self.bounds_high],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SigmaInvControlProjector":
        obj = cls(
            radius_cap=float(data.get("radius_cap", 2.2)),
            bounds_low=data.get("bounds_low"),
            bounds_high=data.get("bounds_high"),
            control_names=data.get("control_names"),
        )
        obj.center_ = np.asarray(data["center"], dtype=np.float64)
        obj.G_riem_ = np.asarray(data["riemannian_gram"], dtype=np.float64)
        obj.P_orth_ = np.asarray(data["P_orth"], dtype=np.float64)
        d_norm = np.sqrt(np.maximum(np.diag(obj.G_riem_), 1e-12))
        obj.R_corr_ = obj.G_riem_ / np.outer(d_norm, d_norm)
        return obj


class OrthogonalCraftAxisOperator:
    """Empirical orthogonal micro-variation / craft axis (`LIVE!` / `HAND-MADE!`).

    Extracts a craft/expressive variation direction from high-vs-low quartile contrast on
    `craft_scores` and projects it into the Riemannian `Sigma^{-1}`-conjugate complement of
    `primary_dir` (`v_vis` / `v_hit`) so steering craft preserves the primary coordinate exactly.
    """

    def __init__(self, *, quartile_frac: float = 0.25, ridge: float = 0.08, standardize: bool = False) -> None:
        self.quartile_frac = float(np.clip(quartile_frac, 0.05, 0.45))
        self.ridge = max(1e-6, float(ridge))
        self.standardize = bool(standardize)

        self.mu_: Optional[np.ndarray] = None
        self.sd_: Optional[np.ndarray] = None
        self.v_craft_raw_: Optional[np.ndarray] = None
        self.v_craft_orth_: Optional[np.ndarray] = None
        self.primary_dir_: Optional[np.ndarray] = None
        self.raw_angle_to_primary_deg_: float = 90.0
        self.orth_angle_to_primary_deg_: float = 90.0

    def fit(
        self,
        Z_cloud: Any,
        craft_scores: Sequence[float],
        *,
        primary_dir: Optional[Sequence[float]] = None,
    ) -> "OrthogonalCraftAxisOperator":
        Z = np.asarray(Z_cloud, dtype=np.float64)
        scores = np.asarray(craft_scores, dtype=np.float64).ravel()
        if Z.ndim != 2 or Z.shape[0] < 4:
            raise ValueError(f"Z_cloud must be 2D with N >= 4, got {Z.shape}")
        if len(scores) != Z.shape[0]:
            raise ValueError(f"craft_scores length {len(scores)} != N={Z.shape[0]}")

        self.mu_ = Z.mean(axis=0)
        if self.standardize:
            raw_sd = Z.std(axis=0)
            self.sd_ = np.where(raw_sd > 1e-8, raw_sd, 1.0)
            Zs = np.where(raw_sd[None, :] > 1e-8, (Z - self.mu_[None, :]) / self.sd_[None, :], 0.0)
        else:
            self.sd_ = np.ones(Z.shape[1], dtype=np.float64)
            Zs = Z - self.mu_[None, :]

        hi_thr = float(np.percentile(scores, 100.0 * (1.0 - self.quartile_frac)))
        lo_thr = float(np.percentile(scores, 100.0 * self.quartile_frac))
        hi = np.where(scores >= hi_thr)[0]
        lo = np.where(scores <= lo_thr)[0]
        diff = Zs[hi].mean(axis=0) - Zs[lo].mean(axis=0)
        dn = float(np.linalg.norm(diff))
        if dn < 1e-12:
            raise ValueError("craft_scores produced a zero-norm contrast vector.")
        v_raw = diff / dn
        self.v_craft_raw_ = v_raw

        if primary_dir is None:
            self.primary_dir_ = None
            self.v_craft_orth_ = v_raw.copy()
            self.raw_angle_to_primary_deg_ = 90.0
            self.orth_angle_to_primary_deg_ = 90.0
            return self

        u = np.asarray(primary_dir, dtype=np.float64).ravel()
        if u.shape != (Z.shape[1],):
            raise ValueError(f"primary_dir length {len(u)} != D={Z.shape[1]}")
        u_s = u / self.sd_
        un = float(np.linalg.norm(u_s))
        if un < 1e-12:
            raise ValueError("primary_dir has zero norm.")
        u_hat = u_s / un
        self.primary_dir_ = u_hat

        self.raw_angle_to_primary_deg_ = float(
            math.degrees(math.acos(float(np.clip(abs(np.dot(v_raw, u_hat)), 0.0, 1.0))))
        )

        # Riemannian Σ-natural orthogonal complement strictly preserving `u_hat^T v_orth == 0`
        cov = (Zs.T @ Zs) / float(max(1, Zs.shape[0] - 1)) + self.ridge * np.eye(Z.shape[1], dtype=np.float64)
        g_nat = cov @ v_raw
        sig_u = cov @ u_hat
        denom = float(np.dot(u_hat, sig_u))
        v_orth = g_nat - (float(np.dot(u_hat, g_nat)) / max(denom, 1e-12)) * sig_u
        # Guard against numerical cancellation if v_raw was nearly parallel to u_hat
        if float(np.linalg.norm(v_orth)) < 1e-9:
            v_orth = v_raw - float(np.dot(v_raw, u_hat)) * u_hat
        v_orth = v_orth / max(float(np.linalg.norm(v_orth)), 1e-12)
        # Re-enforce exact Euclidean orthogonality to primary coordinate `u_hat`
        v_orth = v_orth - float(np.dot(v_orth, u_hat)) * u_hat
        v_orth = v_orth / max(float(np.linalg.norm(v_orth)), 1e-12)

        self.v_craft_orth_ = v_orth
        self.orth_angle_to_primary_deg_ = float(
            math.degrees(math.acos(float(np.clip(abs(np.dot(v_orth, u_hat)), 0.0, 1.0))))
        )
        return self

    def apply(self, z: Any, *, amount: float = 1.0) -> Tuple[np.ndarray, Dict[str, float]]:
        """Steer `z` along the orthogonal micro-craft axis by `amount` (zero primary-axis drift)."""
        if self.mu_ is None or self.sd_ is None or self.v_craft_orth_ is None:
            raise RuntimeError("OrthogonalCraftAxisOperator must be fitted before apply().")
        z_arr = np.asarray(z, dtype=np.float64).ravel()
        zs = (z_arr - self.mu_) / self.sd_
        zs_out = zs + float(amount) * self.v_craft_orth_
        z_out = zs_out * self.sd_ + self.mu_
        drift = (
            abs(float(np.dot(zs_out - zs, self.primary_dir_)))
            if self.primary_dir_ is not None
            else 0.0
        )
        return z_out, {
            "craft_amount": float(amount),
            "primary_coord_drift": float(drift),
            "raw_angle_to_primary_deg": round(self.raw_angle_to_primary_deg_, 2),
            "orth_angle_to_primary_deg": round(self.orth_angle_to_primary_deg_, 2),
        }


__all__ = [
    "ControlProjectionResult",
    "OrthogonalCraftAxisOperator",
    "SigmaInvControlProjector",
]
