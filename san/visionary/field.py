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
        self.rob_sd_std_: np.ndarray = np.ones(0, dtype=np.float64)
        self.Z_std_: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.weights_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.group_ids_: Optional[np.ndarray] = None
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
        group_ids: Optional[Sequence[Any]] = None,
    ) -> "PriorEffortField":
        """Fit the prior-effort geometry from unlabeled prior cloud `Z_prior: (N, D)`.

        Optional `group_ids` (length N, e.g., artist/gene/study IDs) enables multi-group
        `N_eff` pile-up validation inside `outward_bulge_cue` / `outward_bulge_modes` so
        lone-group extreme outliers cannot hijack an outward bulge direction.
        """
        Z = np.asarray(Z_prior, dtype=np.float64)
        if Z.ndim != 2 or Z.shape[0] < 2 or Z.shape[1] < 1:
            raise ValueError(f"Z_prior must be 2D with N >= 2 and D >= 1, got shape {Z.shape}")
        N, D = Z.shape
        self.n_samples_ = N
        self.dim_ = D

        if group_ids is not None:
            g_arr = np.asarray(list(group_ids))
            if len(g_arr) != N:
                raise ValueError(f"group_ids length {len(g_arr)} != N={N}")
            self.group_ids_ = g_arr
        else:
            self.group_ids_ = None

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

        # Robust per-axis scale in Z_std coordinates (immune to bimodal off-axis clusters inflating global sd)
        med_s = np.median(Z_std, axis=0)
        mad_s = 1.4826 * np.median(np.abs(Z_std - med_s[None, :]), axis=0)
        iqr_s = (np.quantile(Z_std, 0.75, axis=0) - np.quantile(Z_std, 0.25, axis=0)) / 1.349
        rob_sd_std = np.where(mad_s > 1e-6, mad_s, np.where(iqr_s > 1e-6, iqr_s, 1.0))

        self.mu_ = mu
        self.sd_ = sd
        self.rob_sd_std_ = np.where(realizable, np.clip(rob_sd_std, 0.10, 2.0), 1.0)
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
        transverse_sigma: Optional[float] = 1.5,
    ) -> float:
        """Estimate local prior-effort boundary radius `H_prior(z0, d)` along unit direction `d`
        (in standardized coordinates) using transverse-distance Gaussian tube weighting around ray `d`.

        Transverse tube weighting (`exp(-r_perp^2 / (2 * sigma_perp^2))`, log-sum-exp stabilized)
        prevents far off-axis clusters in the half-space `diff @ d > 0` from inflating the
        directional horizon along ray `d`. Set `transverse_sigma=None` to recover raw unweighted
        half-space projection.
        """
        self._check_fitted()
        z0_s = self.to_std(np.asarray(z0, dtype=np.float64).ravel())
        d = np.asarray(direction, dtype=np.float64).ravel() * self.active_mask_
        dn = float(np.linalg.norm(d))
        if dn <= 1e-12:
            return 0.0
        d = d / dn
        diff = (self.Z_std_ - z0_s[None, :]) * self.active_mask_[None, :]
        proj = diff @ d
        pos_mask = proj > 0.0
        if not np.any(pos_mask):
            return 0.0

        pos_proj = proj[pos_mask]
        q = float(np.clip(quantile, 0.5, 0.99))

        if transverse_sigma is None or float(transverse_sigma) <= 0.0:
            return float(np.quantile(pos_proj, q))

        sig = float(transverse_sigma)
        diff_pos = diff[pos_mask]
        v_perp = diff_pos - np.outer(pos_proj, d)
        # Scale transverse coordinates by robust MAD scale so bimodal off-axis clusters cannot
        # hide by inflating global `sd_` on their own axis!
        v_perp_rob = v_perp / self.rob_sd_std_[None, :]
        r_perp_sq = np.sum(v_perp_rob * v_perp_rob, axis=1)

        # Log-sum-exp stabilized Gaussian tube weights around ray `d`
        w_base = np.maximum(self.weights_[pos_mask], 1e-300)
        log_w = np.log(w_base) - 0.5 * r_perp_sq / (sig * sig)
        log_w -= float(np.max(log_w))
        w_tube = np.exp(log_w)
        ws = float(np.sum(w_tube))
        if ws <= 1e-300 or not math.isfinite(ws):
            return float(np.quantile(pos_proj, q))
        w_tube /= ws

        # Exact weighted quantile of positive projections inside the transverse tube
        order = np.argsort(pos_proj)
        sp = pos_proj[order]
        sw = w_tube[order]
        cdf = np.cumsum(sw)
        idx = int(np.searchsorted(cdf, q, side="left"))
        idx = min(max(idx, 0), len(sp) - 1)
        return float(sp[idx])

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

    @staticmethod
    def _effective_group_count(group_ids: Optional[np.ndarray], mask: np.ndarray) -> float:
        """Inverse-Simpson effective number of distinct groups `N_eff = (sum c_g)^2 / sum c_g^2`
        within boolean sample mask `mask`. Returns `sum(mask)` when `group_ids` is None."""
        n_sel = int(np.sum(mask))
        if n_sel == 0:
            return 0.0
        if group_ids is None:
            return float(n_sel)
        _, counts = np.unique(group_ids[mask], return_counts=True)
        c = counts.astype(np.float64)
        denom = float(np.sum(c * c))
        return float((np.sum(c) ** 2) / max(denom, 1e-12))

    def _resolve_groups(self, group_ids: Optional[Sequence[Any]]) -> Optional[np.ndarray]:
        if group_ids is not None:
            arr = np.asarray(list(group_ids))
            if len(arr) != self.n_samples_:
                raise ValueError(f"group_ids length {len(arr)} != N={self.n_samples_}")
            return arr
        return self.group_ids_

    def outward_bulge_modes(
        self,
        z0: Any,
        *,
        top_m: int = 3,
        residual_weights: Optional[Any] = None,
        group_ids: Optional[Sequence[Any]] = None,
        min_bulge_groups: float = 2.0,
        min_bulge_samples: int = 4,
        winsor_z: float = 3.5,
        top_frac: float = 0.20,
        merge_cos: float = 0.80,
    ) -> List[Tuple[np.ndarray, float, Dict[str, Any]]]:
        """Discover up to `top_m` distinct, outlier-resistant outward bulge modes `(u_perp, strength, info)`.

        Hardened against three real-world failure modes identified in Stage 23 empirical audits:
          1. **Single-outlier cubic hijack:** replaces unbounded cubic skewness with winsorized
             (`|z| <= winsor_z`) quantile-tail asymmetry (`q90/q10` & `q95/q05`) + trimmed outer-tail
             ray clustering, so 0.3% extreme outliers cannot hijack the bulge vector.
          2. **Lone-group / lone-artist illusion:** when `group_ids` is provided (at `fit` or call
             time), verifies inverse-Simpson `N_eff_groups >= min_bulge_groups` inside each bulge
             cone, rejecting lone-group spikes while preserving true multi-group horizon pile-ups.
          3. **Opposing-shoulder cancellation:** separates `+` and `-` outer-tail cones before
             aggregating so opposing shoulders (`+u` and `-u`) are returned as distinct modes
             rather than cancelling each other to zero!
        """
        self._check_fitted()
        if not np.any(self.active_mask_) or int(top_m) <= 0:
            return []

        z0_s = self.to_std(np.asarray(z0, dtype=np.float64).ravel())
        v_sell = self.sellout_direction(z0)
        g_ids = self._resolve_groups(group_ids)
        diff = (self.Z_std_ - z0_s[None, :]) * self.active_mask_[None, :]
        # Project out sell-out axis once for all points
        diff_orth = diff - np.outer(diff @ v_sell, v_sell)
        diff_orth *= self.active_mask_[None, :]

        # --- Supervised / residual-weighted mode ---
        if residual_weights is not None:
            rw = np.asarray(residual_weights, dtype=np.float64).ravel()
            if len(rw) != self.n_samples_:
                raise ValueError(f"residual_weights length {len(rw)} != N={self.n_samples_}")
            # Winsorize coordinates to prevent 1 extreme X outlier from dominating residual tails
            sd_o = np.where(np.std(diff_orth, axis=0) > 1e-8, np.std(diff_orth, axis=0), 1.0)
            diff_w = np.clip(diff_orth / sd_o[None, :], -winsor_z, winsor_z) * sd_o[None, :]
            abs_rw = np.abs(rw)
            thr = float(np.quantile(abs_rw, max(0.0, 1.0 - float(top_frac))))
            tail = abs_rw >= thr
            if int(np.sum(tail)) < max(2, int(min_bulge_samples)):
                return []
            n_eff_g = self._effective_group_count(g_ids, tail)
            if g_ids is not None and n_eff_g < float(min_bulge_groups):
                return []
            wt = np.minimum(abs_rw[tail], float(np.quantile(abs_rw[tail], 0.95)) + 1e-12)
            wt_sum = float(np.sum(wt))
            if wt_sum <= 1e-12:
                return []
            wt = wt / wt_sum
            raw_cue = wt @ diff_w[tail]
            raw_cue = raw_cue - float(np.dot(raw_cue, v_sell)) * v_sell
            raw_cue *= self.active_mask_
            cn = float(np.linalg.norm(raw_cue))
            if cn <= 1e-9:
                return []
            u_perp = raw_cue / cn
            proj_tail = diff_w[tail] @ u_perp
            snr = abs(float(np.mean(proj_tail))) / (float(np.std(proj_tail)) + 1e-6)
            return [(u_perp, float(snr), {"n_points": int(np.sum(tail)), "n_eff_groups": round(n_eff_g, 2), "kind": "residual_tail"})]

        # --- Unsupervised multi-mode robust outward bulge detection ---
        # Robust per-coordinate standardization via median & MAD (immune to 0.3% extreme outliers!)
        med = np.median(diff_orth, axis=0)
        mad = np.median(np.abs(diff_orth - med[None, :]), axis=0)
        rob_sd = 1.4826 * mad
        # Fallback to IQR/1.349 if MAD is zero on discrete/sparse coordinates
        iqr_sd = (np.quantile(diff_orth, 0.75, axis=0) - np.quantile(diff_orth, 0.25, axis=0)) / 1.349
        rob_sd = np.where(rob_sd > 1e-8, rob_sd, np.where(iqr_sd > 1e-8, iqr_sd, np.std(diff_orth, axis=0)))
        valid_o = self.active_mask_ & (rob_sd > 1e-8)
        if not np.any(valid_o):
            return []

        z_rob = np.zeros_like(diff_orth)
        z_rob[:, valid_o] = (diff_orth[:, valid_o] - med[valid_o][None, :]) / rob_sd[valid_o][None, :]
        # Hard winsorize at +-winsor_z so a tiny 0.3% extreme outlier burst has bounded influence!
        z_win = np.clip(z_rob, -float(winsor_z), float(winsor_z))

        N = self.n_samples_
        d_act = max(2, int(np.sum(valid_o)))
        min_pts = max(int(min_bulge_samples), int(math.ceil(0.025 * float(N))))

        # 1. Quantile asymmetry (Bowley-90 & 95) -> detects genuine asymmetric one-sided bulges
        q05 = np.quantile(z_rob, 0.05, axis=0)
        q10 = np.quantile(z_rob, 0.10, axis=0)
        q50 = np.quantile(z_rob, 0.50, axis=0)
        q90 = np.quantile(z_rob, 0.90, axis=0)
        q95 = np.quantile(z_rob, 0.95, axis=0)
        asym90 = (q90 + q10 - 2.0 * q50) / np.maximum(q90 - q10, 1e-6)
        asym95 = (q95 + q05 - 2.0 * q50) / np.maximum(q95 - q05, 1e-6)
        # Excess beyond Gaussian quantile-tail benchmark (q90=1.2816, q95=1.6449) per sign!
        # Checking BOTH + and - tails separately preserves opposing shoulders (+u and -u)!
        pos_excess = np.maximum(0.0, 0.5 * ((q90 - 1.2816) + (q95 - 1.6449)))
        neg_excess = np.maximum(0.0, 0.5 * ((-q10 - 1.2816) + (-q05 - 1.6449)))
        se_q = 1.85 / math.sqrt(float(max(N, 10)))
        tau_q = max(2.2, math.sqrt(2.0 * math.log(2.0 * float(d_act)))) * se_q

        # Collect candidate seed rays from:
        #   (a) Global quantile-asymmetry vector (if significant),
        #   (b) Individual signed heavy-tail axes (captures opposing shoulders +e_j AND -e_j!).
        seed_rays: List[Tuple[np.ndarray, np.ndarray, float]] = []

        # (a) Winsorized quantile-asymmetry composite vector (zero-thresholded noise shell!)
        asym_comb = 0.5 * (asym90 + asym95)
        tau_asym = max(2.2, math.sqrt(2.0 * math.log(float(d_act)))) * (1.25 / math.sqrt(float(max(N, 10))))
        asym_vec = np.sign(asym_comb) * np.maximum(0.0, np.abs(asym_comb) - tau_asym)
        asym_vec = np.where(valid_o, asym_vec, 0.0)
        asym_vec = asym_vec - float(np.dot(asym_vec, v_sell)) * v_sell
        asym_vec *= self.active_mask_
        an = float(np.linalg.norm(asym_vec))
        if an > 1e-9:
            u_a = asym_vec / an
            proj_a = z_win @ u_a
            # Outer pile-up mask along u_a
            thr_a = max(1.5, float(np.quantile(proj_a, 0.88)))
            mask_a = proj_a >= thr_a
            seed_rays.append((u_a, mask_a, float(an / max(1.25 / math.sqrt(float(max(N, 10))), 1e-6))))

        # (b) Signed per-axis heavy-tail pile-ups (separately for + and - so opposing shoulders NEVER cancel!)
        for j in np.where(valid_o)[0]:
            for sign, exc in ((+1.0, float(pos_excess[j])), (-1.0, float(neg_excess[j]))):
                if exc <= tau_q:
                    continue
                mask_js = (sign * z_rob[:, j]) >= 1.8
                if int(np.sum(mask_js)) < min_pts:
                    continue
                # Mean winsorized vector of this signed pile-up (recovers multi-axis tilted shoulders too!)
                ray = np.mean(z_win[mask_js], axis=0)
                ray = np.where(valid_o, ray, 0.0)
                # Keep only coordinates coherently active in this pile-up (suppresses noise coordinates)
                ray_se = 1.0 / math.sqrt(float(np.sum(mask_js)))
                ray_thr = max(2.0, math.sqrt(2.0 * math.log(float(d_act)))) * ray_se
                ray = np.sign(ray) * np.maximum(0.0, np.abs(ray) - ray_thr)
                ray = ray - float(np.dot(ray, v_sell)) * v_sell
                ray *= self.active_mask_
                rn = float(np.linalg.norm(ray))
                if rn <= 1e-9:
                    continue
                seed_rays.append((ray / rn, mask_js, float(exc / max(se_q, 1e-6))))

        if not seed_rays:
            return []

        # Validate every candidate ray on (1) multi-sample support, (2) multi-group N_eff pile-up,
        # and (3) deduplicate nearly collinear rays (cos > merge_cos) while preserving opposing rays (cos < 0)!
        validated: List[Tuple[np.ndarray, float, Dict[str, Any]]] = []
        # Sort strongest first
        seed_rays.sort(key=lambda t: t[2], reverse=True)
        for u_cand, mask_c, raw_strength in seed_rays:
            # Evaluate support and multi-group N_eff strictly on the bulge tail itself
            # (never diluting a lone-group spike with bulk Gaussian points!)
            proj_c = z_win @ u_cand
            tail_thr = max(2.0, float(np.quantile(proj_c, 0.94)))
            cone_mask = proj_c >= tail_thr
            if int(np.sum(cone_mask)) < min_pts:
                cone_mask = mask_c
            n_pts = int(np.sum(cone_mask))
            if n_pts < min_pts:
                continue
            n_eff_g = self._effective_group_count(g_ids, cone_mask)
            if g_ids is not None and n_eff_g < float(min_bulge_groups):
                continue
            # Check deduplication against already-accepted modes (NOTE: signed cos > merge_cos,
            # so opposing shoulders with cos ~ -1.0 are KEPT as distinct modes!)
            if any(float(np.dot(u_cand, u_prev)) > float(merge_cos) for u_prev, _, _ in validated):
                continue
            validated.append(
                (
                    u_cand,
                    float(raw_strength),
                    {
                        "n_points": n_pts,
                        "n_eff_groups": round(n_eff_g, 2),
                        "kind": "robust_quantile_bulge",
                    },
                )
            )
            if len(validated) >= int(top_m):
                break
        return validated

    def outward_bulge_cue(
        self,
        z0: Any,
        *,
        residual_weights: Optional[Any] = None,
        group_ids: Optional[Sequence[Any]] = None,
        min_bulge_groups: float = 2.0,
        top_frac: float = 0.20,
        top_m: int = 1,
        return_modes: bool = False,
    ) -> Any:
        """Extract outlier-resistant, multi-group-checked outward bulge cue(s) orthogonal to `v_sell(z0)`.

        - Default (`return_modes=False`): returns `(u_perp, cue_strength)` for the strongest
          surviving bulge mode (or `(None, 0.0)` if none survives), preserving full backward compatibility.
        - With `return_modes=True` (and `top_m >= 2`): returns up to `top_m` distinct bulge modes
          `List[Tuple[np.ndarray, float, Dict[str, Any]]]` so opposing shoulders (`+u` and `-u`)
          do not cancel!
        """
        modes = self.outward_bulge_modes(
            z0,
            top_m=max(1, int(top_m)) if return_modes else 1,
            residual_weights=residual_weights,
            group_ids=group_ids,
            min_bulge_groups=min_bulge_groups,
            top_frac=top_frac,
        )
        if return_modes:
            return modes
        if not modes:
            return None, 0.0
        return modes[0][0], modes[0][1]


__all__ = ["PriorEffortField"]
