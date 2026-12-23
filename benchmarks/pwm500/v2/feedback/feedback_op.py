"""Reversible matrix feedback operator on learned convolutional detector gradients.

Explicit dimensions (for PWM500 v2):
  M = 628  detectors (conv filters)
  4        DNA channels (A, C, G, T)
  W = 16   filter width
  D = 4*W = 64  flattened detector-coordinate dimension
  C = 8    expression contexts

Gradient modification (matrix form):
  G  in R^{M x D}   raw detector gradient matrix (reshaped from (M, 4, W))
  Q  in R^{D x D}   symmetric PSD contraction (0 <= Q < I_D) spanning already
                    explained learning directions:
                      - direct:          Q_t = P_t
                      - memory_mediated: Q_t = M_t,  M_t = rho * M_{t-1} + (1 - rho) * P_t
                      - combined:        Q_t = beta * P_t + (1 - beta) * M_t
  A  = diag(alpha_1, ..., alpha_M) in R^{M x M},
       alpha_m = lam * (1 - pi_m) in [0, lam],  0 <= lam < 1,
       where pi_m in [0, 1] is detector m's independent residual predictive protection.

Forward suppression:
  G' = G - A G Q     (reduces to G' = G (I_D - lam Q) when A = lam I_M).

Exact matrix inverse (using eigendecomposition Q = V diag(sigma) V^T):
  G  = ((G' V) / (1 - alpha sigma^T)) V^T,
  strictly well-conditioned because 1 - alpha_m sigma_k >= 1 - lam > 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import torch


def reverse_complement_permutation(channels: int = 4, width: int = 16,
                                   device: torch.device | None = None,
                                   dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact orthogonal permutation matrix R_rc in R^{D x D} for (channels, width) flip."""
    dim = channels * width
    idx = torch.arange(dim, device=device).reshape(channels, width).flip((0, 1)).reshape(-1)
    mat = torch.zeros((dim, dim), device=device, dtype=dtype)
    mat[torch.arange(dim, device=device), idx] = 1.0
    return mat


def centered_unit_filters(conv_weight: torch.Tensor) -> torch.Tensor:
    """Zero-center across bases (matching Net.encode) and row-normalize to R^{M x D}."""
    w = conv_weight.detach()
    w = w - w.mean(dim=1, keepdim=True)
    flat = w.reshape(w.shape[0], -1)
    norms = flat.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return flat / norms


def signed_zscores(z: torch.Tensor, y: torch.Tensor,
                   scale_z: torch.Tensor | None = None,
                   eps: float = 1e-8) -> torch.Tensor:
    """Context-wise signed z-scores S in R^{M x C} without removing cross-context means.

    Under the null (independent z and y), each entry S_{m, c} has mean 0 and unit variance.
    If scale_z is supplied (e.g. original detector column L2 norm when z is a residualized
    activation), near-zero residual columns are naturally attenuated rather than amplified.
    """
    zc = z - z.mean(dim=0, keepdim=True)
    yc = y - y.mean(dim=0, keepdim=True)
    z_norm = (zc * zc).sum(dim=0).sqrt() if scale_z is None else scale_z
    y_var = (yc * yc).mean(dim=0)
    denom = z_norm[:, None] * y_var[None, :].sqrt() + eps
    return (zc.T @ yc) / denom


def two_hit_agreement(s1: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """Combine cross-context mean and peak signed agreement across two independent splits.

    s1, s2 in R^{M x C}. Positive only when both partitions agree on sign.
    Captures both all-context ('all'), group ('family'), and single-context ('private') effects.
    """
    prod = s1 * s2
    mean_agree = prod.mean(dim=1)
    peak_agree = prod.max(dim=1).values
    return torch.maximum(mean_agree, peak_agree / 3.0)


def smooth_threshold(score: torch.Tensor, threshold: float, scale: float) -> torch.Tensor:
    """Zero-grounded C^1 gate in [0, 1): identically 0 for score <= threshold."""
    excess = (score - threshold).clamp_min(0.0)
    sq = excess * excess
    return sq / (sq + scale * scale)


@dataclass
class FeedbackConfig:
    """Hyperparameters for the reversible detector-gradient feedback operator."""
    mode: str = 'none'       # 'none', 'direct', 'memory', 'combined'
    lam: float = 0.75        # maximum suppression strength in [0, 1); strict bound < 1
    rho: float = 0.80        # EMA retention factor for M_t = rho M_{t-1} + (1-rho) P_t
    beta: float = 0.50       # blend weight in combined mode: Q_t = beta P_t + (1-beta) M_t
    tau_p: float = 1.0       # ridge damping in P_t = C_t (C_t + tau_p I)^{-1}
    tau_exp: float = 3.5     # two-hit threshold for confirmed explanatory evidence
    temp_exp: float = 2.0    # scale for confirmed explanatory evidence gate
    tau_res: float = 2.5     # two-hit threshold for independent residual protection
    temp_res: float = 1.5    # scale for independent residual protection gate
    gamma_res: float = 0.02  # light ridge damping for Frisch-Waugh-Lovell residualization
    warmup_epochs: int = 1   # epochs before first feedback activation
    strand_symmetric: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ('none', 'direct', 'memory', 'combined'):
            raise ValueError(f'Unknown feedback mode: {self.mode}')
        if not (0.0 <= self.lam < 1.0):
            raise ValueError(f'lam must be in [0, 1) for reversibility, got {self.lam}')
        if not (0.0 <= self.rho < 1.0):
            raise ValueError(f'rho must be in [0, 1), got {self.rho}')
        if not (0.0 <= self.beta <= 1.0):
            raise ValueError(f'beta must be in [0, 1], got {self.beta}')
        if self.tau_p <= 0.0:
            raise ValueError(f'tau_p must be positive, got {self.tau_p}')


class DetectorGradientFeedback:
    """Stateful, bounded, reversible matrix feedback operator on detector gradients.

    Separates three distinct quantities:
      1. Activation variance (frequency/energy alone never triggers suppression).
      2. Two-hit predictive confirmation e_t in [0, 1]^M and independent residual
         predictive protection pi_t in [0, 1]^M from two disjoint observation partitions.
      3. Historical representation-direction memory M_t in R^{D x D}.
    """

    def __init__(self, num_detectors: int, channels: int = 4, width: int = 16,
                 cfg: FeedbackConfig | None = None,
                 device: torch.device | str = 'cpu',
                 dtype: torch.dtype = torch.float32) -> None:
        self.cfg = cfg or FeedbackConfig()
        self.num_detectors = int(num_detectors)
        self.channels = int(channels)
        self.width = int(width)
        self.dim = self.channels * self.width
        self.device = torch.device(device)
        self.dtype = dtype

        self.rc_perm = reverse_complement_permutation(
            self.channels, self.width, device=self.device, dtype=self.dtype
        )
        self.reset()

    def reset(self) -> None:
        D = self.dim
        M = self.num_detectors
        self.P = torch.zeros((D, D), device=self.device, dtype=self.dtype)
        self.M_mem = torch.zeros((D, D), device=self.device, dtype=self.dtype)
        self.Q = torch.zeros((D, D), device=self.device, dtype=self.dtype)
        self.Q_eigvals = torch.zeros(D, device=self.device, dtype=self.dtype)
        self.Q_eigvecs = torch.eye(D, device=self.device, dtype=self.dtype)
        self.evidence = torch.zeros(M, device=self.device, dtype=self.dtype)
        self.explained_weight = torch.zeros(M, device=self.device, dtype=self.dtype)
        self.protection = torch.zeros(M, device=self.device, dtype=self.dtype)
        self.alpha = torch.zeros(M, device=self.device, dtype=self.dtype)
        self.update_count = 0

    def _decompose_Q(self) -> None:
        """Symmetrize Q, clip eigenvalues to [0, 1 - 1e-6], and cache eigendecomposition."""
        Q_sym = 0.5 * (self.Q + self.Q.T)
        eigvals, eigvecs = torch.linalg.eigh(Q_sym)
        eigvals = eigvals.clamp(0.0, 1.0 - 1e-6)
        self.Q_eigvals = eigvals
        self.Q_eigvecs = eigvecs
        self.Q = (eigvecs * eigvals[None, :]) @ eigvecs.T

    def _select_Q(self) -> torch.Tensor:
        mode = self.cfg.mode
        if mode == 'none':
            return torch.zeros_like(self.P)
        if mode == 'direct':
            return self.P.clone()
        if mode == 'memory':
            return self.M_mem.clone()
        return self.cfg.beta * self.P + (1.0 - self.cfg.beta) * self.M_mem

    @torch.no_grad()
    def update_from_partitions(
        self,
        conv_weight: torch.Tensor,
        head_weight: torch.Tensor,
        z1: torch.Tensor,
        y1: torch.Tensor,
        z2: torch.Tensor,
        y2: torch.Tensor,
        active: bool = True,
    ) -> dict[str, float]:
        """Update P_t, M_t, Q_t, and per-detector residual protection pi_t.

        Args:
          conv_weight: (M, 4, W) convolutional detector weights.
          head_weight: (C, M) linear head weights (used only to measure each detector's
                       current predictive contribution energy; never modified here).
          z1, y1:      (n1, M), (n1, C) frozen activations and targets on partition 1.
          z2, y2:      (n2, M), (n2, C) frozen activations and targets on partition 2.
          active:      if False (e.g. during warmup), computes diagnostics only and leaves
                       suppression inactive (Q=0, alpha=0).
        """
        cfg = self.cfg
        # Compute in float64 for clean conditioning on small/medium partitions, then cast back.
        z1_d = z1.detach().to(device=self.device, dtype=torch.float64)
        y1_d = y1.detach().to(device=self.device, dtype=torch.float64)
        z2_d = z2.detach().to(device=self.device, dtype=torch.float64)
        y2_d = y2.detach().to(device=self.device, dtype=torch.float64)
        hw_d = head_weight.detach().to(device=self.device, dtype=torch.float64)
        M = self.num_detectors

        # Standardize activations using combined partition stats (still strictly within Q1 U Q2).
        z_all = torch.cat([z1_d, z2_d], dim=0)
        z_mean = z_all.mean(dim=0, keepdim=True)
        z_std = z_all.std(dim=0, keepdim=True).clamp_min(1e-4)
        z1_s = (z1_d - z_mean) / z_std
        z2_s = (z2_d - z_mean) / z_std

        # 1. Two-hit predictive confirmation across disjoint partitions (Q1, Q2).
        s1 = signed_zscores(z1_s, y1_d)
        s2 = signed_zscores(z2_s, y2_d)
        agree = two_hit_agreement(s1, s2)
        evidence = smooth_threshold(agree, cfg.tau_exp, cfg.temp_exp)

        # 2. Distinguish activation variance from established predictive contribution.
        #    contribution_m = ||head_weight[:, m]||_2^2 * Var(z_m)
        z_var = z_all.var(dim=0, unbiased=False)
        contrib = (hw_d * hw_d).sum(dim=0) * z_var
        med_contrib = contrib.median().clamp_min(1e-8)
        contrib_gate = contrib / (contrib + med_contrib)
        explained_w = evidence * contrib_gate

        # 3. Confirmed redundant subspace projector P_t in R^{D x D}.
        w_unit = centered_unit_filters(conv_weight).to(device=self.device, dtype=torch.float64)
        C_mat = (w_unit.T * explained_w[None, :]) @ w_unit
        if cfg.strand_symmetric:
            rc = self.rc_perm.to(dtype=torch.float64)
            C_mat = 0.5 * (C_mat + rc @ C_mat @ rc.T)
        C_mat = 0.5 * (C_mat + C_mat.T)
        eig_c, vec_c = torch.linalg.eigh(C_mat)
        eig_c = eig_c.clamp_min(0.0)
        eig_p = eig_c / (eig_c + cfg.tau_p)
        P_new = (vec_c * eig_p[None, :]) @ vec_c.T

        # 4. Cross-fitted Frisch-Waugh-Lovell residual protection pi_t in [0, 1]^M.
        #    Fit explained predictor and feature projection on Q1 -> residualize Q2, and vice versa.
        #    Protects detectors carrying independent residual predictive power (including
        #    rare strong motifs and nested specialisations).
        if float(explained_w.sum()) > 1e-6:
            sqrt_w = explained_w.clamp_min(0.0).sqrt()
            eye_m = torch.eye(M, device=self.device, dtype=torch.float64)

            def cross_residualize(za: torch.Tensor, ya: torch.Tensor,
                                  zb: torch.Tensor, yb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                na = za.shape[0]
                za_c = za - za.mean(dim=0, keepdim=True)
                ya_c = ya - ya.mean(dim=0, keepdim=True)
                zb_c = zb - zb.mean(dim=0, keepdim=True)
                yb_c = yb - yb.mean(dim=0, keepdim=True)

                za_e = za_c * sqrt_w[None, :]
                zb_e = zb_c * sqrt_w[None, :]
                gram = (za_e.T @ za_e) / max(1, na) + cfg.gamma_res * eye_m
                # Solve jointly for target regression B and activation projection K.
                rhs_y = (za_e.T @ ya_c) / max(1, na)
                rhs_z = (za_e.T @ za_c) / max(1, na)
                sol = torch.linalg.solve(gram, torch.cat([rhs_y, rhs_z], dim=1))
                b_hat = sol[:, :ya.shape[1]]
                k_hat = sol[:, ya.shape[1]:]
                r_b = yb_c - zb_e @ b_hat
                z_perp_b = zb_c - zb_e @ k_hat
                return z_perp_b, r_b

            z2_perp, r2 = cross_residualize(z1_s, y1_d, z2_s, y2_d)
            z1_perp, r1 = cross_residualize(z2_s, y2_d, z1_s, y1_d)

            # Use original column L2 norms in the denominator so near-zero residualized
            # copycat columns are attenuated toward 0 rather than amplified by noise.
            scale1 = (z1_s - z1_s.mean(dim=0, keepdim=True)).pow(2).sum(dim=0).sqrt().clamp_min(1e-6)
            scale2 = (z2_s - z2_s.mean(dim=0, keepdim=True)).pow(2).sum(dim=0).sqrt().clamp_min(1e-6)
            s1_res = signed_zscores(z1_perp, r1, scale_z=scale1)
            s2_res = signed_zscores(z2_perp, r2, scale_z=scale2)
            res_agree = two_hit_agreement(s1_res, s2_res)
            protection = smooth_threshold(res_agree, cfg.tau_res, cfg.temp_res)
        else:
            res_agree = torch.zeros(M, device=self.device, dtype=torch.float64)
            protection = torch.zeros(M, device=self.device, dtype=torch.float64)

        # 5. Update state tensors.
        self.evidence = evidence.to(dtype=self.dtype)
        self.explained_weight = explained_w.to(dtype=self.dtype)
        self.protection = protection.to(dtype=self.dtype)

        if active and cfg.mode != 'none':
            self.P = P_new.to(dtype=self.dtype)
            self.M_mem = cfg.rho * self.M_mem + (1.0 - cfg.rho) * self.P
            self.Q = self._select_Q()
            self._decompose_Q()
            self.alpha = (cfg.lam * (1.0 - self.protection)).clamp(0.0, cfg.lam)
            self.update_count += 1
        else:
            # Diagnostics are still recorded, while suppression remains strictly off.
            self.P = P_new.to(dtype=self.dtype)
            self.Q.zero_()
            self.Q_eigvals.zero_()
            self.Q_eigvecs = torch.eye(self.dim, device=self.device, dtype=self.dtype)
            self.alpha.zero_()

        p_trace = float(torch.trace(self.P).item())
        m_trace = float(torch.trace(self.M_mem).item())
        q_trace = float(torch.trace(self.Q).item())
        q_max = float(self.Q_eigvals.max().item()) if self.Q_eigvals.numel() else 0.0
        q_eff_rank = float((self.Q_eigvals.sum().square() / (self.Q_eigvals.square().sum() + 1e-12)).item())
        return dict(
            active=float(bool(active and cfg.mode != 'none')),
            mean_evidence=float(self.evidence.mean().item()),
            confirmed_count=float((self.evidence >= 0.5).sum().item()),
            mean_explained_w=float(self.explained_weight.mean().item()),
            mean_protection=float(self.protection.mean().item()),
            protected_count=float((self.protection >= 0.5).sum().item()),
            mean_alpha=float(self.alpha.mean().item()),
            max_alpha=float(self.alpha.max().item()),
            p_trace=p_trace,
            m_trace=m_trace,
            q_trace=q_trace,
            q_max_eig=q_max,
            q_eff_rank=q_eff_rank,
            max_agree=float(agree.max().item()),
            max_res_agree=float(res_agree.max().item()),
        )

    @torch.no_grad()
    def apply_matrix(self, grad_mat: torch.Tensor) -> torch.Tensor:
        """Apply forward reversible suppression: G' = G - diag(alpha) G Q."""
        if self.cfg.mode == 'none' or self.update_count == 0:
            return grad_mat.clone()
        return grad_mat - self.alpha[:, None] * (grad_mat @ self.Q)

    @torch.no_grad()
    def invert_matrix(self, suppressed_mat: torch.Tensor) -> torch.Tensor:
        """Exact matrix inverse recovering G from G' = G - diag(alpha) G Q."""
        if self.cfg.mode == 'none' or self.update_count == 0:
            return suppressed_mat.clone()
        # G' V = (G V) * (1 - alpha sigma^T)  =>  G = ((G' V) / (1 - alpha sigma^T)) V^T
        denom = (1.0 - self.alpha[:, None] * self.Q_eigvals[None, :]).clamp_min(1.0 - self.cfg.lam)
        proj = suppressed_mat @ self.Q_eigvecs
        return (proj / denom) @ self.Q_eigvecs.T

    @torch.no_grad()
    def apply_to_conv_grad(self, conv_weight: torch.Tensor) -> dict[str, float]:
        """Apply feedback in-place to conv_weight.grad (shape M x 4 x W).

        Returns scalar summary of raw vs suppressed gradient norms.
        """
        if conv_weight.grad is None:
            return dict(raw_norm=0.0, mod_norm=0.0, suppressed_frac=0.0)
        g = conv_weight.grad.reshape(self.num_detectors, self.dim)
        raw_sq = float((g * g).sum().item())
        if self.cfg.mode == 'none' or self.update_count == 0:
            norm = math.sqrt(raw_sq)
            return dict(raw_norm=norm, mod_norm=norm, suppressed_frac=0.0)
        g_mod = self.apply_matrix(g)
        mod_sq = float((g_mod * g_mod).sum().item())
        diff_sq = float(((g - g_mod) ** 2).sum().item())
        conv_weight.grad.copy_(g_mod.reshape_as(conv_weight.grad))
        return dict(
            raw_norm=math.sqrt(raw_sq),
            mod_norm=math.sqrt(mod_sq),
            suppressed_frac=diff_sq / (raw_sq + 1e-12),
        )

    def state_dict(self) -> dict[str, object]:
        return dict(
            P=self.P.cpu(),
            M_mem=self.M_mem.cpu(),
            Q=self.Q.cpu(),
            Q_eigvals=self.Q_eigvals.cpu(),
            Q_eigvecs=self.Q_eigvecs.cpu(),
            evidence=self.evidence.cpu(),
            explained_weight=self.explained_weight.cpu(),
            protection=self.protection.cpu(),
            alpha=self.alpha.cpu(),
            update_count=self.update_count,
        )

    def load_state_dict(self, state: dict[str, object]) -> None:
        for key in ('P', 'M_mem', 'Q', 'Q_eigvals', 'Q_eigvecs',
                    'evidence', 'explained_weight', 'protection', 'alpha'):
            setattr(self, key, state[key].to(device=self.device, dtype=self.dtype).clone())
        self.update_count = int(state['update_count'])
