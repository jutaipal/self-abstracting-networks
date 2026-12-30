"""Prior-Effort Masking Field (`san.visionary.field`).

Pure stdlib + NumPy geometric model of what prior efforts (existing canon, models,
commercial hits, or training corpora) already cover in an abstract representation
space `Z in R^{N x D}` — separating:

  1. The local Sell-Out Field `v_sell(z0) = grad_z log p_prior(z0)` (consensus gravity),
  2. The covered prior-effort subspace `U_known` (spiked PCs that mask orthogonal signals),
  3. Uninhabitable zero-variance constraints (`~realizable_mask`) vs. genuinely
     **realizable roads less travelled** (axes with real residual variance above noise
     and low prior-spike coverage, plus negative-PMI forbidden-hole combinations),
  4. Outward bulge / tail directional cues `u_perp` (orthogonalized against `v_sell`),
  5. Directional prior-effort horizon `H_prior(z0, d)` so escape jumps strictly clear
     the already-explored region.
"""
from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple
import numpy as np


class PriorEffortField:
    """Domain-agnostic geometry of prior-effort coverage & masking in `R^D`."""

    def __init__(
        self,
        *,
        min_std: float = 1e-6,
        road_bias: float = 1.0,
        bandwidth: Optional[float] = None,
        max_spiked_rank: Optional[int] = None,
        pmi_threshold: float = -0.25,
    ) -> None:
        self.min_std = float(min_std)
        self.road_bias = float(road_bias)
        self.bandwidth = bandwidth
        self.max_spiked_rank = max_spiked_rank
        self.pmi_threshold = float(pmi_threshold)

        self.is_fitted_: bool = False
        self.n_samples_: int = 0
        self.dim_: int = 0
        self.mu_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.sd_: np.ndarray = np.ones(0, dtype=np.float64)
        self.Z_std_: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.weights_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.realizable_mask_: np.ndarray = np.zeros(0, dtype=bool)
        self.confounder_mask_: np.ndarray = np.zeros(0, dtype=bool)
        self.active_mask_: np.ndarray = np.zeros(0, dtype=bool)
        self.U_known_: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.spiked_eigenvalues_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.covered_frac_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.resid_var_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.road_weights_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.bandwidth_: float = 1.0
        self.forbidden_pairs_: List[Tuple[int, int, float]] = []

    def fit(
        self,
        Z_prior: Any,
        *,
        salience_weights: Optional[Any] = None,
        confounder_cols: Optional[Sequence[int]] = None,
    ) -> "PriorEffortField":
        """Fit the prior-effort geometry from unlabeled prior cloud `Z_prior: (N, D)`."""
        Z = np.asarray(Z_prior, dtype=np.float64)
        if Z.ndim != 2 or Z.shape[0] < 2 or Z.shape[1] < 1:
            raise ValueError(f"Z_prior must be 2D with N >= 2 and D >= 1, got shape {Z.shape}")
        N, D = Z.shape
        self.n_samples_ = N
        self.dim_ = D

        if salience_weights is None:
            w = np.full(N, 1.0 / float(N), dtype=np.float64)
        else:
            w_raw = np.asarray(salience_weights, dtype=np.float64).ravel()
            if len(w_raw) != N:
                raise ValueError(f"salience_weights length {len(w_raw)} != N={N}")
            w_raw = np.maximum(w_raw, 0.0)
            s = float(np.sum(w_raw))
            w = (w_raw / s) if s > 1e-12 else np.full(N, 1.0 / float(N), dtype=np.float64)
        self.weights_ = w

        # Weighted mean & standard deviation
        mu = w @ Z
        Zc = Z - mu[None, :]
        var = w @ (Zc * Zc)
        raw_sd = np.sqrt(np.maximum(var, 0.0))

        # Distinguish uninhabitable zero-variance constraints from realizable axes
        realizable = raw_sd > self.min_std
        conf_mask = np.zeros(D, dtype=bool)
        if confounder_cols is not None:
            for c in confounder_cols:
                ci = int(c)
                if 0 <= ci < D:
                    conf_mask[ci] = True
        active_mask = realizable & (~conf_mask)

        sd = np.where(realizable, raw_sd, 1.0)
        Z_std = np.where(realizable[None, :], Zc / sd[None, :], 0.0)

        self.mu_ = mu
        self.sd_ = sd
        self.Z_std_ = Z_std
        self.realizable_mask_ = realizable
        self.confounder_mask_ = conf_mask
        self.active_mask_ = active_mask

        # Weighted covariance on realizable non-confounder subspace -> spiked PCs U_known
        active_idx = np.where(active_mask)[0]
        d_act = len(active_idx)
        U_known = np.zeros((D, 0), dtype=np.float64)
        spiked_eigs = np.zeros(0, dtype=np.float64)
        covered_frac = np.zeros(D, dtype=np.float64)

        if d_act >= 2:
            Za = Z_std[:, active_idx]
            cov = (Za.T * w[None, :]) @ Za
            cov = 0.5 * (cov + cov.T)
            evals, evecs = np.linalg.eigh(cov)
            order = np.argsort(-evals)
            evals = np.maximum(evals[order], 0.0)
            evecs = evecs[:, order]

            # Effective sample size for weighted Marchenko-Pastur upper edge
            n_eff = max(2.0, 1.0 / max(float(np.sum(w * w)), 1e-12))
            q = float(d_act) / float(n_eff)
            bulk_med = float(np.median(evals)) if len(evals) > 0 else 1.0
            mp_edge = max(1.5, bulk_med * ((1.0 + math.sqrt(q)) ** 2))

            max_r = (
                min(int(self.max_spiked_rank), d_act - 1)
                if self.max_spiked_rank is not None
                else max(1, min(d_act - 1, d_act // 2))
            )
            r_spike = int(np.sum(evals > mp_edge))
            r_spike = min(r_spike, max_r)
            if r_spike > 0:
                U_sub = evecs[:, :r_spike]
                U_known = np.zeros((D, r_spike), dtype=np.float64)
                U_known[active_idx, :] = U_sub
                spiked_eigs = evals[:r_spike].copy()
                # Fraction of each standardized axis's variance explained by spiked prior PCs
                proj_var = np.sum((U_sub * np.sqrt(spiked_eigs)[None, :]) ** 2, axis=1)
                covered_frac[active_idx] = np.clip(proj_var, 0.0, 1.0)

        resid_var = np.where(active_mask, np.maximum(1.0 - covered_frac, 0.0), 0.0)

        # Realizable road-less-travelled axis weights (zero on uninhabitable & confounders)
        road_raw = np.zeros(D, dtype=np.float64)
        if np.any(active_mask):
            # Axes with real residual variance & lower spike coverage receive higher weight
            eps = 0.08
            road_raw[active_mask] = (resid_var[active_mask] + eps) / (
                (covered_frac[active_mask] + eps) ** max(self.road_bias, 0.0)
            )
            rs = float(np.sum(road_raw))
            road_weights = (road_raw / rs) if rs > 1e-12 else (active_mask.astype(np.float64) / float(np.sum(active_mask)))
        else:
            road_weights = np.zeros(D, dtype=np.float64)

        self.U_known_ = U_known
        self.spiked_eigenvalues_ = spiked_eigs
        self.covered_frac_ = covered_frac
        self.resid_var_ = resid_var
        self.road_weights_ = road_weights

        # Silverman-like isotropic KDE bandwidth in standardized active subspace
        if self.bandwidth is not None and float(self.bandwidth) > 0.0:
            self.bandwidth_ = float(self.bandwidth)
        else:
            d_eff = max(1.0, float(d_act))
            self.bandwidth_ = max(0.5, math.sqrt(d_eff) * (float(N) ** (-1.0 / (d_eff + 4.0))))

        # Negative-PMI forbidden-hole pairs among realizable active axes
        self.forbidden_pairs_ = self._compute_forbidden_pairs(Z_std, w, active_idx)
        self.is_fitted_ = True
        return self

    def _compute_forbidden_pairs(
        self,
        Z_std: np.ndarray,
        w: np.ndarray,
        active_idx: np.ndarray,
    ) -> List[Tuple[int, int, float]]:
        """Identify pairs of individually active axes with depleted joint occupancy (PMI < 0)."""
        d_act = len(active_idx)
        if d_act < 2 or Z_std.shape[0] < 10:
            return []
        # Cap pair scan at top 64 most active/road-weighted axes for O(N * 64^2) speed
        if d_act > 64:
            sub_order = np.argsort(-self.road_weights_[active_idx])[:64]
            scan_idx = active_idx[sub_order]
        else:
            scan_idx = active_idx
        # Binary high-excursion indicator: |z_std| > 0.85 (captures both tails symmetrically)
        A = (np.abs(Z_std[:, scan_idx]) > 0.85).astype(np.float64)
        p_marg = w @ A  # (K,)
        p_joint = (A.T * w[None, :]) @ A  # (K, K)
        K = len(scan_idx)
        pairs: List[Tuple[int, int, float]] = []
        eps = 1e-4
        for a in range(K):
            if p_marg[a] < 0.08:
                continue
            for b in range(a + 1, K):
                if p_marg[b] < 0.08:
                    continue
                pmi = math.log2((float(p_joint[a, b]) + eps) / (float(p_marg[a] * p_marg[b]) + eps))
                if pmi <= self.pmi_threshold:
                    pairs.append((int(scan_idx[a]), int(scan_idx[b]), float(pmi)))
        pairs.sort(key=lambda t: t[2])
        return pairs[:32]

    def _check_fitted(self) -> None:
        if not self.is_fitted_:
            raise RuntimeError("PriorEffortField has not been fitted yet; call fit() first.")

    def to_std(self, z: Any) -> np.ndarray:
        """Transform point(s) from domain coordinates into standardized field coordinates."""
        self._check_fitted()
        arr = np.asarray(z, dtype=np.float64)
        return np.where(self.realizable_mask_, (arr - self.mu_) / self.sd_, 0.0)

    def from_std(self, z_std: Any, *, anchor_raw: Optional[np.ndarray] = None) -> np.ndarray:
        """Transform point(s) from standardized field coordinates back to domain coordinates.

        Uninhabitable zero-variance coordinates are held at `anchor_raw` (or `mu_`).
        """
        self._check_fitted()
        arr = np.asarray(z_std, dtype=np.float64)
        base = self.mu_ if anchor_raw is None else np.asarray(anchor_raw, dtype=np.float64)
        return np.where(self.realizable_mask_, arr * self.sd_ + self.mu_, base)

    def sellout_direction(
        self,
        z0: Any,
        *,
        bandwidth: Optional[float] = None,
        return_norm: bool = False,
    ) -> Any:
        """Exact local KDE log-density gradient `v_sell(z0) = grad_z log p_prior(z0)` in std space.

        Returns unit vector (or `(unit_vec, grad_norm)` if `return_norm=True`), zeroed on
        uninhabitable and confounder coordinates.
        """
        self._check_fitted()
        z0_s = self.to_std(np.asarray(z0, dtype=np.float64).ravel())
        if not np.any(self.active_mask_):
            zero = np.zeros(self.dim_, dtype=np.float64)
            return (zero, 0.0) if return_norm else zero

        h = self.bandwidth_ if bandwidth is None else max(float(bandwidth), 1e-4)
        diff = (self.Z_std_ - z0_s[None, :]) * self.active_mask_[None, :]
        sq_d = np.sum(diff * diff, axis=1)
        log_k = -0.5 * sq_d / (h * h)
        log_w = np.log(np.maximum(self.weights_, 1e-300)) + log_k
        m = float(np.max(log_w))
        post = np.exp(log_w - m)
        ps = float(np.sum(post))
        if ps <= 1e-300 or not math.isfinite(ps):
            # Fallback far outside cloud: point toward weighted prior centroid (0 in std space)
            shift = (-z0_s) * self.active_mask_
            grad = shift / (h * h)
            shift_norm = float(np.linalg.norm(shift))
            noise_floor = 0.0
        else:
            post /= ps
            shift = (post @ diff) * self.active_mask_
            grad = shift / (h * h)
            shift_norm = float(np.linalg.norm(shift))
            n_eff = max(1.0, 1.0 / max(float(np.sum(post * post)), 1e-12))
            d_act = float(np.sum(self.active_mask_))
            # Statistical noise floor of local mean shift at a symmetric mode: sqrt(D_act / N_eff)
            noise_floor = 1.5 * math.sqrt(d_act / n_eff)

        gnorm = float(np.linalg.norm(grad))
        if gnorm <= 1e-12 or shift_norm <= noise_floor:
            # Statistically at a symmetric mode/centroid -> no directional sell-out pull
            zero = np.zeros(self.dim_, dtype=np.float64)
            return (zero, 0.0) if return_norm else zero
        unit = grad / gnorm
        return (unit, gnorm) if return_norm else unit

    def prior_horizon(
        self,
        z0: Any,
        direction: np.ndarray,
        *,
        quantile: float = 0.90,
    ) -> float:
        """Estimate local prior-effort boundary radius `H_prior(z0, d)` along unit direction `d`
        (in standardized coordinates) so escape jumps strictly clear the existing prior cloud/bulge."""
        self._check_fitted()
        z0_s = self.to_std(np.asarray(z0, dtype=np.float64).ravel())
        d = np.asarray(direction, dtype=np.float64).ravel() * self.active_mask_
        dn = float(np.linalg.norm(d))
        if dn <= 1e-12:
            return 0.0
        d = d / dn
        diff = (self.Z_std_ - z0_s[None, :]) * self.active_mask_[None, :]
        proj = diff @ d
        pos = proj[proj > 0.0]
        if len(pos) == 0:
            return 0.0
        q = float(np.clip(quantile, 0.5, 0.99))
        return float(np.quantile(pos, q))

    def orthogonalize_against_sellout(
        self,
        vec: np.ndarray,
        v_sell: np.ndarray,
        *,
        max_sellout_cos: float = 0.35,
        active_dims: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """Project vector `vec` so it stays on active realizable coordinates and satisfies
        `|cos(vec, v_sell)| <= max_sellout_cos` (never collapsing into +v_sell or -v_sell)."""
        self._check_fitted()
        v = np.asarray(vec, dtype=np.float64).ravel().copy()
        v *= self.active_mask_
        if active_dims is not None:
            mask = np.zeros(self.dim_, dtype=np.float64)
            mask[list(active_dims)] = 1.0
            v *= mask
        vn = float(np.linalg.norm(v))
        if vn <= 1e-12:
            return np.zeros(self.dim_, dtype=np.float64)
        v /= vn

        vs = np.asarray(v_sell, dtype=np.float64).ravel().copy()
        if active_dims is not None:
            mask = np.zeros(self.dim_, dtype=np.float64)
            mask[list(active_dims)] = 1.0
            vs *= mask
        vsn = float(np.linalg.norm(vs))
        if vsn <= 1e-12:
            return v

        vs_unit = vs / vsn
        c = float(np.dot(v, vs_unit))
        # When subspace is 1D (s == 1), orthogonalizing inside the 1D span would zero the vector;
        # keep the 1D axis as-is and let the Destructor enforce global anti-sell-out!
        if abs(c) <= float(max_sellout_cos) or abs(c) >= 1.0 - 1e-9:
            return v

        # Soft-project just enough to bring |cos| inside max_sellout_cos (or exact 0 if max_sellout_cos == 0)
        v_orth = v - c * vs_unit
        on = float(np.linalg.norm(v_orth))
        if on <= 1e-12:
            return v
        v_orth /= on
        target_c = math.copysign(min(abs(c), max(0.0, float(max_sellout_cos))), c)
        res = target_c * vs_unit + math.sqrt(max(0.0, 1.0 - target_c * target_c)) * v_orth
        rn = float(np.linalg.norm(res))
        return (res / rn) if rn > 1e-12 else v_orth

    def outward_bulge_cue(
        self,
        z0: Any,
        *,
        residual_weights: Optional[Any] = None,
        top_frac: float = 0.20,
    ) -> Tuple[Optional[np.ndarray], float]:
        """Extract a coarse outward directional cue `u_perp` (unit vector in std space)
        from either high-residual tails or asymmetric outer-tail bulges of `Z_prior`.

        The cue is projected orthogonal to `v_sell(z0)` and zeroed on uninhabitable /
        confounder axes. Returns `(u_perp, cue_strength)` where `cue_strength >= 0`
        measures SNR of the outward bulge (0.0 if no coherent bulge exists).
        """
        self._check_fitted()
        if not np.any(self.active_mask_):
            return None, 0.0
        z0_s = self.to_std(np.asarray(z0, dtype=np.float64).ravel())
        v_sell = self.sellout_direction(z0)
        diff = (self.Z_std_ - z0_s[None, :]) * self.active_mask_[None, :]

        if residual_weights is not None:
            rw = np.asarray(residual_weights, dtype=np.float64).ravel()
            if len(rw) != self.n_samples_:
                raise ValueError(f"residual_weights length {len(rw)} != N={self.n_samples_}")
            # Combine signed or magnitude tail contrast: focus on top_frac tail residuals
            abs_rw = np.abs(rw)
            thr = float(np.quantile(abs_rw, max(0.0, 1.0 - float(top_frac))))
            tail = abs_rw >= thr
            if not np.any(tail):
                return None, 0.0
            wt = abs_rw[tail]
            wt_sum = float(np.sum(wt))
            if wt_sum <= 1e-12:
                return None, 0.0
            wt = wt / wt_sum
            raw_cue = wt @ diff[tail]
            # Project out sell-out axis
            raw_cue = raw_cue - float(np.dot(raw_cue, v_sell)) * v_sell
            raw_cue *= self.active_mask_
            cn = float(np.linalg.norm(raw_cue))
            if cn <= 1e-9:
                return None, 0.0
            u_perp = raw_cue / cn
            # SNR proxy: ratio of projected tail mean to tail std
            proj_tail = diff[tail] @ u_perp
            snr = abs(float(np.mean(proj_tail))) / (float(np.std(proj_tail)) + 1e-6)
            return u_perp, float(snr)

        # Unsupervised sparse outward bulge: F46 noise-shell-thresholded per-coordinate skewness
        # on the sell-out-orthogonalized cloud (avoids sqrt(D) Euclidean-norm dilution in high D!).
        diff_orth = diff - np.outer(diff @ v_sell, v_sell)
        diff_orth *= self.active_mask_[None, :]
        sd_o = np.std(diff_orth, axis=0)
        valid_o = self.active_mask_ & (sd_o > 1e-8)
        if not np.any(valid_o):
            return None, 0.0
        z_o = np.zeros_like(diff_orth)
        z_o[:, valid_o] = (diff_orth[:, valid_o] - np.mean(diff_orth[:, valid_o], axis=0, keepdims=True)) / sd_o[valid_o][None, :]
        skew = np.mean(z_o ** 3, axis=0)
        # Conformal / universal Gaussian skewness noise-shell radius: se = sqrt(6 / N)
        d_act = max(2, int(np.sum(valid_o)))
        se_skew = math.sqrt(6.0 / float(max(self.n_samples_, 6)))
        tau_skew = max(2.0, math.sqrt(2.0 * math.log(float(d_act)))) * se_skew
        # Push noise coordinates inside the skewness shell to exact zero (F46!)
        bulge_vec = np.sign(skew) * np.maximum(0.0, np.abs(skew) - tau_skew)
        bulge_vec = np.where(valid_o, bulge_vec, 0.0)
        # Project out any residual sell-out component
        bulge_vec = bulge_vec - float(np.dot(bulge_vec, v_sell)) * v_sell
        bulge_vec *= self.active_mask_
        bn = float(np.linalg.norm(bulge_vec))
        if bn <= 1e-9:
            return None, 0.0
        return bulge_vec / bn, float(bn / max(se_skew, 1e-6))


__all__ = ["PriorEffortField"]
