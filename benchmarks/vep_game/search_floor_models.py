"""Biophysical Search-Floor + Finite-TF-Reservoir and Pure Discrete C=10 Occupancy Models.

Implements and compares three occupancy physics regimes on identical scanned PWM inputs:
  1. Continuous (FootprintC10BoltzmannNet in footprint_layer.py):
       smooth sigmoid/exp binding without a hard search-energy dead-zone.
  2. SearchFloorReservoirC10Net (piecewise-smooth biophysical equilibrium):
       w_eff(k, s, g) = ReLU(exp(a) - exp(tau_ns_k))            [exact zero below search floor!]
       p(k, s, g)     = w_eff / (Z_ns_k / N_k + w_eff
                                 + ReLU(D_k - w_eff) / N_k      [finite TF copy-number reservoir!]
                                 + kappa * c_net)               [C=10 3D steric exclusion!]
     - Below the nonspecific search floor tau_ns_k: exact 0.0 occupancy and exact 0.0 SNV delta!
     - Above the search floor: smooth, graded, differentiable occupancy with finite-molecule cap
       sum_{s, g} p(k, s, g) <= N_k and C=10 steric competition.
  3. DiscreteC10OccupancyNet (pure discrete model):
     - Hard threshold above search floor tau_ns_k -> binary 0/1 candidate hits.
     - Discrete integer greedy competitive placement: highest affinity binds first, enforcing
       at most N_k (integer) copies per TF and discrete steric clash exclusion (using C=10
       footprint clash overlap or exact discrete PFMC2 v0.3 rules), plus discrete opposite-groove
       co-occupancy synergy readout.
     - Supports both:
         (a) `discrete_hard`: discrete placement + closed-form ridge readout (zero backprop through step),
         (b) `discrete_ste`: straight-through estimator (STE) training with hard 0/1 forward occupancy.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from footprint_layer import (
    B_TWIST,
    N_CHANNELS,
    N_GROOVE_CH,
    N_SECTOR_CH,
    RC_PERM_10,
    SECTOR_ANGLES_DEG,
    StrandTiedScanner,
    params_from_footprint,
    seqs_to_onehot,
)


class NucleosomeCompetitionField(nn.Module):
    """Weak, distributed, concentration-scaled nucleosome specificity + Mirny collaborative competition.

    Features:
      - Strictly reverse-complement symmetric sequence specificity combining:
          (1) GC vs. AT base-pair stiffness (SS - WW),
          (2) poly(dA:dT) tract exclusion (AA / TT dinucleotide runs),
          (3) 10.5-bp helical rotational phasing (WW vs. SS dinucleotides with zero-mean cosine).
      - Adjustable concentration-like scale `alpha_nuc = softplus(raw_alpha_nuc)`, initialized
        very low (`init_alpha_nuc=0.02`) so nucleosomes barely perturb naked-DNA tasks and
        can smoothly grow on chromatin data or shrink toward 0 when not needed.
      - Per-TF nucleosome sensitivity `s_nuc_k = sigmoid(raw_nuc_sens_k)` so pioneer TFs can
        learn lower sensitivity while non-pioneers compete collaboratively against nucleosomes.
      - Exact Mirny (2010) collaborative eviction: TFs inside a nucleosome footprint multiply
        `(1 + q_i)` into `Z_TF_window`, exponentially displacing the nucleosome when 2+ TFs co-bind.
    """

    def __init__(
        self,
        K: int,
        *,
        nuc_half_window: int = 24,
        init_alpha_nuc: float = 0.02,
        two_zone: bool = False,
        core_half_window: int = 36,
    ) -> None:
        super().__init__()
        self.K = int(K)
        self.half_window = int(nuc_half_window)
        self.two_zone = bool(two_zone)
        self.core_half_window = min(int(core_half_window), max(self.half_window - 1, 1))
        k_len = 2 * self.half_window + 1
        d = np.arange(-self.half_window, self.half_window + 1, dtype=np.float64)

        # Even envelope (normalized to sum=1) and zero-mean 10.5-bp helical rotational phasing kernel.
        sigma = max(4.0, 0.55 * self.half_window)
        h_env = np.exp(-0.5 * (d / sigma) ** 2)
        h_env = h_env / h_env.sum()

        h_rot = h_env * np.cos(2.0 * math.pi * d / 10.5)
        h_rot = h_rot - h_rot.mean()
        h_rot = h_rot / max(float(np.abs(h_rot).sum()), 1e-8)

        # Even nucleosome footprint occupancy boxcar + two-zone split:
        #   inner H3/H4 tetrasome core: |d| <= core_half_window (73 bp when core_half_window=36)
        #   outer H2A/H2B peelable arms: core_half_window < |d| <= half_window (~37 bp each end)
        h_occ = np.ones(k_len, dtype=np.float64)
        h_occ_avg = h_occ / float(k_len)
        h_core = (np.abs(d) <= self.core_half_window).astype(np.float64)
        h_arm = (np.abs(d) > self.core_half_window).astype(np.float64)
        h_arm_norm = h_arm / max(float(h_arm.sum()), 1.0)

        self.register_buffer("h_env", torch.tensor(h_env, dtype=torch.float32).view(1, 1, k_len))
        self.register_buffer("h_rot", torch.tensor(h_rot, dtype=torch.float32).view(1, 1, k_len))
        self.register_buffer("h_occ", torch.tensor(h_occ, dtype=torch.float32).view(1, 1, k_len))
        self.register_buffer("h_occ_avg", torch.tensor(h_occ_avg, dtype=torch.float32).view(1, 1, k_len))
        self.register_buffer("h_core", torch.tensor(h_core, dtype=torch.float32).view(1, 1, k_len))
        self.register_buffer("h_arm", torch.tensor(h_arm, dtype=torch.float32).view(1, 1, k_len))
        self.register_buffer("h_arm_norm", torch.tensor(h_arm_norm, dtype=torch.float32).view(1, 1, k_len))

        # Separate nucleosome chemical potential `mu_nuc` (midpoint vs log Z_TF_window) from
        # low-weight adjustable coupling gate `alpha_nuc = softplus(raw_alpha_nuc - alpha_shift)`
        # so nucleosome coverage stays responsive (~0.5) even with 32-48 TFs while initial
        # perturbation remains small (~init_alpha_nuc) and weight decay never inflates alpha_nuc.
        a0 = max(float(init_alpha_nuc), 1e-4)
        alpha_shift = -math.log(max(math.exp(a0) - 1.0, 1e-6))
        self.register_buffer("alpha_shift", torch.tensor(alpha_shift, dtype=torch.float32))
        self.raw_alpha_nuc = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.mu_nuc = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        # Weak biophysical specificity priors (all learnable, O(1) scale on random DNA).
        self.w_gc = nn.Parameter(torch.tensor(0.50, dtype=torch.float32))
        self.w_polyA = nn.Parameter(torch.tensor(0.60, dtype=torch.float32))
        self.w_rot = nn.Parameter(torch.tensor(0.30, dtype=torch.float32))

        if self.two_zone:
            # Outer ~36-bp H2A/H2B arm weights relative to inner ~73-bp H3/H4 core (init 0.5).
            self.raw_w_arm_evict = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.raw_w_arm_mask = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.w_polyA_arm = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        else:
            self.register_parameter("raw_w_arm_evict", None)
            self.register_parameter("raw_w_arm_mask", None)
            self.register_parameter("w_polyA_arm", None)

        # Per-TF sensitivity to nucleosome exclusion (sigmoid(+1.0) ~= 0.73 by default; pioneers -> 0).
        self.raw_nuc_sens = nn.Parameter(torch.full((self.K,), 1.0, dtype=torch.float32))

    def alpha_nuc(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha_nuc - self.alpha_shift)

    def evict_kernel(self) -> torch.Tensor:
        if not self.two_zone:
            return self.h_occ
        w_arm = torch.sigmoid(self.raw_w_arm_evict)
        return self.h_core + w_arm * self.h_arm

    def mask_kernel(self) -> torch.Tensor:
        if not self.two_zone:
            return self.h_occ_avg
        w_arm = torch.sigmoid(self.raw_w_arm_mask)
        k = self.h_core + w_arm * self.h_arm
        return k / k.sum().clamp_min(1e-6)

    def sequence_affinity(self, x_oh: torch.Tensor) -> torch.Tensor:
        """Compute strictly RC-symmetric nucleosome log-affinity field [B, 1, L]."""
        # x_oh: [B, 4, L] with channels (A, C, G, T).
        x_a, x_c, x_g, x_t = x_oh[:, 0, :], x_oh[:, 1, :], x_oh[:, 2, :], x_oh[:, 3, :]
        ww = x_a + x_t
        ss = x_c + x_g
        gc_minus_at = (ss - ww).unsqueeze(1)  # [B, 1, L]

        # Symmetrized dinucleotide fields so rc(x) maps strictly to flip(field).
        def _sym_dimer(pair: torch.Tensor) -> torch.Tensor:
            return 0.5 * (F.pad(pair, (0, 1)) + F.pad(pair, (1, 0)))

        aa_tt = _sym_dimer(x_a[:, :-1] * x_a[:, 1:] + x_t[:, :-1] * x_t[:, 1:]).unsqueeze(1) - 0.125
        ww_di = _sym_dimer(ww[:, :-1] * ww[:, 1:])
        ss_di = _sym_dimer(ss[:, :-1] * ss[:, 1:])
        rot_di = (ww_di - ss_di).unsqueeze(1)

        pad = self.half_window
        f_gc = F.conv1d(gc_minus_at, self.h_env, padding=pad)
        f_polyA = F.conv1d(aa_tt, self.h_env, padding=pad)
        f_rot = F.conv1d(rot_di, self.h_rot, padding=pad)

        # Factor 5.0 puts distributed weak nucleosome features at O(1) log-affinity scale.
        a_nuc = 5.0 * (self.w_gc * f_gc - self.w_polyA * f_polyA + self.w_rot * f_rot)
        if self.two_zone:
            f_polyA_arm = F.conv1d(aa_tt, self.h_arm_norm, padding=pad)
            a_nuc = a_nuc - 5.0 * self.w_polyA_arm * f_polyA_arm
        return a_nuc.clamp(-6.0, 6.0)

    def log_boltzmann_weight(self, x_oh: torch.Tensor) -> torch.Tensor:
        """Log nucleosome Boltzmann weight log w_nuc(d) = mu_nuc + a_nuc(d)."""
        return (self.mu_nuc + self.sequence_affinity(x_oh)).clamp(-12.0, 12.0)

    def boltzmann_weight(self, x_oh: torch.Tensor) -> torch.Tensor:
        """Concentration-scaled nucleosome Boltzmann weight alpha_nuc * exp(mu_nuc + a_nuc(d))."""
        return self.alpha_nuc() * torch.exp(self.log_boltzmann_weight(x_oh))

    def apply_competition(
        self,
        log_w_nuc: torch.Tensor,
        q: torch.Tensor,
        *,
        left_pad: int = 0,
        right_pad: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply exact Mirny collaborative nucleosome-TF competition scaled by coupling alpha_nuc.

        Args:
            log_w_nuc: [B, 1, L_ext] log nucleosome Boltzmann weights (mu_nuc + a_nuc) on flanked DNA.
            q:         [B, 2K, L] pre-nucleosome TF binding odds >= 0 on the variable insert (exact 0 below floor).
            left_pad, right_pad: constant flank lengths around the variable insert (L_ext == left_pad + L + right_pad).

        Returns:
            p:       [B, 2K, L] post-nucleosome TF occupancy (strictly <= q/(1+q), exact 0 when q==0).
            cov_nuc: [B, L]     nucleosome masking coverage over the variable insert (averaged across all
                                nucleosome dyads whose footprint covers each insert position).
        """
        pad = self.half_window
        L = q.shape[2]
        q_pos = q.clamp_min(0.0)
        ell_tf = torch.log1p(q_pos).sum(dim=1, keepdim=True)  # [B, 1, L]
        if left_pad > 0 or right_pad > 0:
            ell_tf_ext = F.pad(ell_tf, (left_pad, right_pad))  # [B, 1, L_ext]
        else:
            ell_tf_ext = ell_tf
        h_ev = self.evict_kernel()
        h_mk = self.mask_kernel()
        log_z_tf = F.conv1d(ell_tf_ext, h_ev, padding=pad)  # [B, 1, L_ext]

        # Mirny dyad occupancy p_nuc(d) = sigmoid(mu_nuc + a_nuc(d) - log_z_tf(d))
        diff = (log_w_nuc - log_z_tf).clamp(-20.0, 20.0)
        p_nuc_dyad = torch.sigmoid(diff)  # [B, 1, L_ext]
        cov_ext = F.conv1d(p_nuc_dyad, h_mk, padding=pad).squeeze(1)  # [B, L_ext]
        cov_nuc = cov_ext[:, left_pad : left_pad + L]

        # Leave-self-out nucleosome competition odds scaled by adjustable coupling alpha_nuc.
        alpha = self.alpha_nuc()
        ratio_d = torch.exp(diff.clamp(-30.0, 12.0))  # [B, 1, L_ext]
        r_nuc_ext = F.conv1d(ratio_d, h_mk, padding=pad)  # [B, 1, L_ext]
        r_nuc = r_nuc_ext[:, :, left_pad : left_pad + L]
        sens = torch.sigmoid(self.raw_nuc_sens)  # [K]
        s2 = torch.cat([sens, sens])[None, :, None]  # [1, 2K, 1]
        B_nuc = (alpha * s2 * (r_nuc * (1.0 + q_pos)).clamp(0.0, 100.0)).clamp(0.0, 1e4)

        p = q_pos / (1.0 + q_pos + B_nuc + 1e-8)
        return p, cov_nuc


class SearchFloorReservoirC10Net(nn.Module):
    """Search-floor dead-zone + finite TF copy-number reservoir + C=10 3D steric competition.

    Optionally includes `NucleosomeCompetitionField` (`use_nucleosome=True`) with a weak,
    adjustable concentration-like coupling `alpha_nuc` (default `0.02`) and Mirny collaborative
    nucleosome eviction.

    When `ste_binary=True`, uses a Straight-Through Estimator (STE) to emit exact binary
    {0, 1} site occupancies in the forward pass while keeping smooth search-floor gradients
    in the backward pass.
    """

    def __init__(
        self,
        scanner: StrandTiedScanner,
        footprints: list[dict | None] | None = None,
        *,
        out_dim: int = 1,
        half_window: int = 8,
        n_steps: int = 2,
        train_footprints: bool = False,
        ste_binary: bool = False,
        init_tau_ns: float = 0.0,
        init_copy_number: float = 2.0,
        use_nucleosome: bool = False,
        init_alpha_nuc: float = 0.02,
        nuc_half_window: int = 24,
        nuc_two_zone: bool = False,
        nuc_core_half_window: int = 36,
        left_flank: str = "",
        right_flank: str = "",
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.scanner = scanner
        self.K = scanner.K
        self.out_dim = out_dim
        self.half_window = half_window
        self.k_len = 2 * half_window + 1
        self.n_steps = n_steps
        self.train_footprints = train_footprints
        self.ste_binary = bool(ste_binary)
        self.use_nucleosome = bool(use_nucleosome)
        self.left_pad = len(left_flank)
        self.right_pad = len(right_flank)

        rng = np.random.default_rng(seed)
        groove_logits = rng.normal(0.0, 0.3, size=(self.K, N_GROOVE_CH, self.k_len))
        body_d_min = rng.uniform(-3.5, -1.5, size=self.K)
        body_d_max = rng.uniform(1.5, 3.5, size=self.K)
        angs = rng.uniform(0.0, 2.0 * math.pi, size=self.K)
        phi_cos = np.cos(angs)
        phi_sin = np.sin(angs)
        logit_h = np.zeros(self.K, dtype=np.float64)
        has_prior = np.zeros(self.K, dtype=bool)

        if footprints is not None:
            for k, fp in enumerate(footprints):
                if fp is None:
                    continue
                p = params_from_footprint(fp, half_window=half_window)
                groove_logits[k] = p["groove_logits"]
                body_d_min[k] = p["body_d_min"]
                body_d_max[k] = p["body_d_max"]
                phi_cos[k] = p["phi_cos"]
                phi_sin[k] = p["phi_sin"]
                logit_h[k] = p["logit_h"]
                has_prior[k] = True

        self.groove_logits = nn.Parameter(torch.tensor(groove_logits, dtype=torch.float32), requires_grad=train_footprints)
        self.body_d_min = nn.Parameter(torch.tensor(body_d_min, dtype=torch.float32), requires_grad=train_footprints)
        self.body_d_max = nn.Parameter(torch.tensor(body_d_max, dtype=torch.float32), requires_grad=train_footprints)
        self.phi_cos = nn.Parameter(torch.tensor(phi_cos, dtype=torch.float32), requires_grad=train_footprints)
        self.phi_sin = nn.Parameter(torch.tensor(phi_sin, dtype=torch.float32), requires_grad=train_footprints)
        self.logit_h = nn.Parameter(torch.tensor(logit_h, dtype=torch.float32), requires_grad=train_footprints)

        self.register_buffer("has_prior", torch.tensor(has_prior, dtype=torch.bool))
        self.register_buffer("prior_groove_logits", self.groove_logits.detach().clone())
        self.register_buffer("prior_body_d_min", self.body_d_min.detach().clone())
        self.register_buffer("prior_body_d_max", self.body_d_max.detach().clone())
        self.register_buffer("prior_phi_cos", self.phi_cos.detach().clone())
        self.register_buffer("prior_phi_sin", self.phi_sin.detach().clone())
        self.register_buffer("prior_logit_h", self.logit_h.detach().clone())

        deltas = np.arange(-half_window, half_window + 1, dtype=np.float64)
        alpha_rad = np.deg2rad(SECTOR_ANGLES_DEG[:, None] + B_TWIST * deltas[None, :])
        self.register_buffer("deltas", torch.tensor(deltas, dtype=torch.float32))
        self.register_buffer("cos_a", torch.tensor(np.cos(alpha_rad), dtype=torch.float32))
        self.register_buffer("sin_a", torch.tensor(np.sin(alpha_rad), dtype=torch.float32))
        self.register_buffer("rc_perm", torch.tensor(RC_PERM_10, dtype=torch.long))

        if self.left_pad > 0:
            self.register_buffer("left_flank_oh", seqs_to_onehot([left_flank]))
        else:
            self.register_buffer("left_flank_oh", None)
        if self.right_pad > 0:
            self.register_buffer("right_flank_oh", seqs_to_onehot([right_flank]))
        else:
            self.register_buffer("right_flank_oh", None)

        # Biophysical search-floor & finite-reservoir parameters per TF:
        #   tau_ns_k : log-affinity search floor (sites with a <= tau_ns_k have EXACT 0 excess!)
        #   N_k      : finite TF molecule budget >= 1.0 (1 + softplus(raw_N))
        #   Z_ns_k   : background search partition scale > 0 (softplus(raw_Z))
        self.tau_ns = nn.Parameter(torch.full((self.K,), float(init_tau_ns), dtype=torch.float32))
        raw_n_init = math.log(max(math.exp(max(init_copy_number - 1.0, 0.1)) - 1.0, 1e-3))
        self.raw_N = nn.Parameter(torch.full((self.K,), raw_n_init, dtype=torch.float32))
        self.raw_Z = nn.Parameter(torch.full((self.K,), 0.5, dtype=torch.float32))

        self.raw_clash = nn.Parameter(torch.tensor([0.5, 0.5, -1.0, 0.2], dtype=torch.float32))
        self.raw_kappa = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.w_opp_groove = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.w_adj_body = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.w_syn_opp = nn.Parameter(torch.zeros(out_dim, dtype=torch.float32))
        self.aff_scale = nn.Parameter(torch.ones(self.K))
        self.aff_bias = nn.Parameter(torch.zeros(self.K))
        self.readout_w = nn.Parameter(torch.zeros(self.K, out_dim))
        self.readout_b = nn.Parameter(torch.zeros(out_dim))

        if self.use_nucleosome:
            self.nucleosome = NucleosomeCompetitionField(
                self.K,
                nuc_half_window=nuc_half_window,
                init_alpha_nuc=init_alpha_nuc,
                two_zone=nuc_two_zone,
                core_half_window=nuc_core_half_window,
            )
            self.w_nuc_basal = nn.Parameter(torch.zeros(out_dim, dtype=torch.float32))
        else:
            self.nucleosome = None
            self.register_parameter("w_nuc_basal", None)

    def copy_numbers(self) -> torch.Tensor:
        return 1.0 + F.softplus(self.raw_N)

    @torch.no_grad()
    def calibrate_search_floor_from_dna(self, x_oh: torch.Tensor, quantile: float = 0.97) -> None:
        """Initialize per-TF search floor tau_ns (and nucleosome midpoint mu_nuc) from unlabeled DNA.

        Uses ONLY unlabeled sequences (zero label information) so every TF starts at the upper
        edge of its nonspecific DNA background distribution and nucleosome occupancy starts in
        its responsive midpoint (~0.5) regardless of motif count K or width.
        """
        a_raw = self.scanner(x_oh)  # [B, 2K, L]
        K = self.K
        s2 = torch.cat([self.aff_scale, self.aff_scale])[None, :, None]
        b2 = torch.cat([self.aff_bias, self.aff_bias])[None, :, None]
        a = (s2 * a_raw + b2).clamp(-12.0, 12.0)
        a_tf = torch.cat([a[:, :K, :], a[:, K:, :]], dim=2).permute(1, 0, 2).reshape(K, -1)
        q = torch.quantile(a_tf, float(quantile), dim=1).clamp(-5.5, 6.0)
        self.tau_ns.copy_(q)

        if self.nucleosome is not None:
            tau2 = torch.cat([self.tau_ns, self.tau_ns])[None, :, None].clamp(-6.0, 8.0)
            N_k = self.copy_numbers()
            Z_k = F.softplus(self.raw_Z) + 1e-3
            N2 = torch.cat([N_k, N_k])[None, :, None]
            Z_over_N = torch.cat([Z_k / N_k, Z_k / N_k])[None, :, None]
            w_eff = F.relu(torch.exp(a) - torch.exp(tau2))
            D_k = w_eff[:, :K, :].sum(dim=2) + w_eff[:, K:, :].sum(dim=2)
            D2 = torch.cat([D_k, D_k], dim=1)[:, :, None]
            q_init = w_eff / (Z_over_N + F.relu(D2 - w_eff) / N2 + 1e-8)
            ell_tf = torch.log1p(q_init.clamp_min(0.0)).sum(dim=1, keepdim=True)
            if self.left_pad > 0 or self.right_pad > 0:
                ell_tf = F.pad(ell_tf, (self.left_pad, self.right_pad))
            log_z = F.conv1d(ell_tf, self.nucleosome.evict_kernel(), padding=self.nucleosome.half_window)
            L = x_oh.shape[2]
            med_lz = float(log_z[:, :, self.left_pad : self.left_pad + L].median().item())
            self.nucleosome.mu_nuc.fill_(float(np.clip(med_lz, -2.0, 10.0)))

    def render_kernels(self) -> torch.Tensor:
        F_grv = torch.sigmoid(self.groove_logits)
        g_ax = torch.sigmoid((self.deltas[None, :] - self.body_d_min[:, None]) / 0.5) * torch.sigmoid((self.body_d_max[:, None] - self.deltas[None, :]) / 0.5)
        norm = torch.sqrt(self.phi_cos.pow(2) + self.phi_sin.pow(2) + 1e-12)
        c_hat, s_hat = self.phi_cos / norm, self.phi_sin / norm
        h_rad = (math.pi / 180.0) * (10.0 + 165.0 * torch.sigmoid(self.logit_h))
        dot_ang = c_hat[:, None, None] * self.cos_a[None, :, :] + s_hat[:, None, None] * self.sin_a[None, :, :]
        g_ang = torch.sigmoid((dot_ang - torch.cos(h_rad)[:, None, None]) / 0.15)
        F_pos = torch.cat([F_grv, g_ax[:, None, :] * g_ang], dim=1)
        F_neg = F_pos.index_select(1, self.rc_perm).flip(2)
        return torch.cat([F_pos, F_neg], dim=0)

    def _equilibrium(
        self,
        a: torch.Tensor,
        F_kern: torch.Tensor,
        F_clash: torch.Tensor,
        log_w_nuc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        K = self.K
        tau2 = torch.cat([self.tau_ns, self.tau_ns])[None, :, None].clamp(-6.0, 8.0)
        N_k = self.copy_numbers()  # [K], >= 1.0
        Z_k = F.softplus(self.raw_Z) + 1e-3  # [K], > 0
        N2 = torch.cat([N_k, N_k])[None, :, None]
        Z_over_N = torch.cat([Z_k / N_k, Z_k / N_k])[None, :, None]

        # Exact search-floor dead-zone: w_eff == 0 identically whenever a <= tau_ns!
        w_spec = torch.exp(a.clamp(-12.0, 12.0))
        w_ns = torch.exp(tau2)
        w_eff = F.relu(w_spec - w_ns)

        # Total sequence-wide specific demand D_k per TF across both strands.
        D_k = w_eff[:, :K, :].sum(dim=2) + w_eff[:, K:, :].sum(dim=2)  # [B, K]
        D2 = torch.cat([D_k, D_k], dim=1)[:, :, None]  # [B, 2K, 1]
        other_demand = F.relu(D2 - w_eff) / N2

        # Local 3D steric competition in the C=10 field (automatically 0 for sub-floor positions!).
        O_w = F.conv_transpose1d(w_eff, F_clash, padding=self.half_window)
        c_net = F.relu(F.conv1d(O_w, F_clash, padding=self.half_window) - w_eff)
        kappa = F.softplus(self.raw_kappa)

        denom_other = Z_over_N + other_demand + kappa * c_net + 1e-8
        p_nuc: torch.Tensor | None = None
        if self.nucleosome is not None and log_w_nuc is not None:
            q1 = w_eff / denom_other
            p, p_nuc = self.nucleosome.apply_competition(
                log_w_nuc, q1, left_pad=self.left_pad, right_pad=self.right_pad
            )
        else:
            p = w_eff / (denom_other + w_eff)

        if self.n_steps >= 2:
            M_coop = self.raw_clash.new_zeros((N_CHANNELS, N_CHANNELS))
            M_coop[0, 1] = self.w_opp_groove
            M_coop[1, 0] = self.w_opp_groove
            for m in range(N_SECTOR_CH):
                c1, c2 = N_GROOVE_CH + m, N_GROOVE_CH + ((m + 1) % N_SECTOR_CH)
                M_coop[c1, c2] = M_coop[c1, c2] + self.w_adj_body
                M_coop[c2, c1] = M_coop[c2, c1] + self.w_adj_body
            MF_coop = torch.einsum("cd,udj->ucj", M_coop, F_kern)
            S_coop = torch.einsum("ucj,ucj->u", F_kern, MF_coop)
            O_p = F.conv_transpose1d(p, F_kern, padding=self.half_window)
            MO_p = torch.einsum("cd,bdl->bcl", M_coop, O_p)
            E_coop = (F.conv1d(MO_p, F_kern, padding=self.half_window) - p * S_coop[None, :, None]).clamp(-6.0, 6.0)
            a_eff = (a + E_coop).clamp(-12.0, 12.0)
            w_eff2 = F.relu(torch.exp(a_eff) - w_ns)
            D_k2 = w_eff2[:, :K, :].sum(dim=2) + w_eff2[:, K:, :].sum(dim=2)
            D2_2 = torch.cat([D_k2, D_k2], dim=1)[:, :, None]
            other_demand2 = F.relu(D2_2 - w_eff2) / N2
            O_w2 = F.conv_transpose1d(w_eff2, F_clash, padding=self.half_window)
            c_net2 = F.relu(F.conv1d(O_w2, F_clash, padding=self.half_window) - w_eff2)
            denom_other2 = Z_over_N + other_demand2 + kappa * c_net2 + 1e-8
            if self.nucleosome is not None and log_w_nuc is not None:
                q2 = w_eff2 / denom_other2
                p, p_nuc = self.nucleosome.apply_competition(
                    log_w_nuc, q2, left_pad=self.left_pad, right_pad=self.right_pad
                )
            else:
                p = w_eff2 / (denom_other2 + w_eff2)

        if self.ste_binary:
            p_hard = (p >= 0.5).to(p.dtype)
            p = p + (p_hard - p).detach()
        return p, p_nuc

    def _extend_with_flanks(self, x_oh: torch.Tensor) -> torch.Tensor:
        if self.left_pad == 0 and self.right_pad == 0:
            return x_oh
        B = x_oh.shape[0]
        parts = []
        if self.left_flank_oh is not None:
            parts.append(self.left_flank_oh.expand(B, -1, -1))
        parts.append(x_oh)
        if self.right_flank_oh is not None:
            parts.append(self.right_flank_oh.expand(B, -1, -1))
        return torch.cat(parts, dim=2)

    def forward_full(self, x_oh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Forward pass returning (y, p_tf [B, 2K, L], cov_nuc [B, L] or None)."""
        a_raw = self.scanner(x_oh)
        K = self.K
        s2 = torch.cat([self.aff_scale, self.aff_scale])[None, :, None]
        b2 = torch.cat([self.aff_bias, self.aff_bias])[None, :, None]
        a = (s2 * a_raw + b2).clamp(-12.0, 12.0)

        F_kern = self.render_kernels()
        lam4 = F.softplus(self.raw_clash)
        lam_c = torch.stack([lam4[0], lam4[1], lam4[2], lam4[2],
                             lam4[3], lam4[3], lam4[3], lam4[3], lam4[3], lam4[3]])
        F_w = F_kern * torch.sqrt(lam_c + 1e-12)[None, :, None]
        F_clash = F_w / torch.sqrt(F_w.pow(2).sum(dim=(1, 2), keepdim=True).clamp_min(1e-6))

        if self.nucleosome is not None:
            x_nuc = self._extend_with_flanks(x_oh)
            log_w_nuc = self.nucleosome.log_boltzmann_weight(x_nuc)
        else:
            log_w_nuc = None
        p, p_nuc = self._equilibrium(a, F_kern, F_clash, log_w_nuc=log_w_nuc)

        O_fin = F.conv_transpose1d(p, F_kern, padding=self.half_window)
        F01_self = (F_kern[:, 0, :] * F_kern[:, 1, :]).sum(dim=1)
        syn = (O_fin[:, 0, :] * O_fin[:, 1, :]).sum(dim=1) - torch.einsum("bul,u->b", p * p, F01_self)
        p_sum = p[:, :K, :].sum(dim=2) + p[:, K:, :].sum(dim=2)
        y = p_sum @ self.readout_w + self.readout_b[None, :] + syn[:, None] * self.w_syn_opp[None, :]
        if self.w_nuc_basal is not None and p_nuc is not None and self.nucleosome is not None:
            y = y - self.nucleosome.alpha_nuc() * p_nuc.mean(dim=1, keepdim=True) * self.w_nuc_basal[None, :]
        if self.out_dim == 1:
            y = y.squeeze(1)
        return y, p, p_nuc

    def forward_with_occupancy(self, x_oh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y, p, _ = self.forward_full(x_oh)
        return y, p

    def forward(self, x_oh: torch.Tensor) -> torch.Tensor:
        y, _, _ = self.forward_full(x_oh)
        return y


class PureDiscreteC10Model:
    """Pure discrete biophysical model: hard search threshold + integer TF budgets + discrete 3D clashes.

    No continuous sigmoid tails anywhere:
      1. Candidate sites must strictly exceed per-TF search floor `tau_ns[k]`.
      2. Candidate sites are placed greedily in descending log-affinity order:
           - Reject if TF k has already used its integer molecule budget `max_copies[k]`.
           - Reject if the C=10 3D clash overlap with any already-bound site exceeds `clash_thr`
             (opposite-groove sites have near-zero same-groove clash overlap and co-bind!).
      3. Features are exact integer bound counts per TF + discrete opposite-groove co-bound pair count,
         fitted with closed-form ridge (or logistic regression for classification).
    """

    def __init__(
        self,
        scanner: StrandTiedScanner,
        F_kern_np: np.ndarray,
        tau_ns_np: np.ndarray,
        max_copies_np: np.ndarray,
        *,
        aff_scale_np: np.ndarray | None = None,
        aff_bias_np: np.ndarray | None = None,
        clash_thr: float = 0.45,
        opp_thr: float = 0.50,
        is_classification: bool = False,
    ) -> None:
        self.scanner = scanner
        self.K = scanner.K
        self.F_kern = np.asarray(F_kern_np, dtype=np.float64)  # [2K, 10, L_K]
        self.half_window = self.F_kern.shape[2] // 2
        # Normalize C=10 clash kernels (Major, Minor, Body weighted; backbone lightly weighted).
        w_ch = np.array([1.0, 1.0, 0.25, 0.25, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6], dtype=np.float64)
        Fw = self.F_kern * np.sqrt(w_ch)[None, :, None]
        norms = np.sqrt(np.sum(Fw ** 2, axis=(1, 2), keepdims=True).clip(1e-6))
        self.F_clash = Fw / norms  # [2K, 10, L_K]
        self.tau_ns = np.asarray(tau_ns_np, dtype=np.float64)
        self.max_copies = np.maximum(1, np.rint(max_copies_np).astype(int))
        self.aff_scale = np.ones(self.K, dtype=np.float64) if aff_scale_np is None else np.asarray(aff_scale_np, dtype=np.float64)
        self.aff_bias = np.zeros(self.K, dtype=np.float64) if aff_bias_np is None else np.asarray(aff_bias_np, dtype=np.float64)
        self.clash_thr = float(clash_thr)
        self.opp_thr = float(opp_thr)
        self.is_classification = bool(is_classification)
        self.coef: np.ndarray | None = None
        self.intercept: float = 0.0

    @classmethod
    def from_reservoir_net(
        cls,
        net: SearchFloorReservoirC10Net,
        *,
        tau_shift: float = 0.0,
        clash_thr: float = 0.45,
        opp_thr: float = 0.50,
        is_classification: bool = False,
    ) -> "PureDiscreteC10Model":
        """Construct a pure discrete model directly from a trained SearchFloorReservoirC10Net."""
        with torch.no_grad():
            F_kern_np = net.render_kernels().detach().cpu().numpy()
            tau_np = net.tau_ns.detach().cpu().numpy().clip(-6.0, 8.0) + float(tau_shift)
            copies_np = net.copy_numbers().detach().cpu().numpy()
            s_np = net.aff_scale.detach().cpu().numpy()
            b_np = net.aff_bias.detach().cpu().numpy()
        return cls(
            scanner=net.scanner,
            F_kern_np=F_kern_np,
            tau_ns_np=tau_np,
            max_copies_np=copies_np,
            aff_scale_np=s_np,
            aff_bias_np=b_np,
            clash_thr=clash_thr,
            opp_thr=opp_thr,
            is_classification=is_classification,
        )

    def _pair_overlap(self, u1: int, pos1: int, u2: int, pos2: int) -> tuple[float, float]:
        """Exact C=10 clash overlap and opposite-groove overlap between two discrete placements."""
        shift = pos2 - pos1
        L_K = self.F_clash.shape[2]
        if abs(shift) >= L_K:
            return 0.0, 0.0
        if shift >= 0:
            a1 = self.F_clash[u1, :, shift:]
            a2 = self.F_clash[u2, :, : L_K - shift]
            g1 = self.F_kern[u1, :2, shift:]
            g2 = self.F_kern[u2, :2, : L_K - shift]
        else:
            s = -shift
            a1 = self.F_clash[u1, :, : L_K - s]
            a2 = self.F_clash[u2, :, s:]
            g1 = self.F_kern[u1, :2, : L_K - s]
            g2 = self.F_kern[u2, :2, s:]
        clash_ov = float(np.sum(a1 * a2))
        opp_ov = float(np.sum(g1[0] * g2[1] + g1[1] * g2[0]))
        return clash_ov, opp_ov

    @torch.no_grad()
    def extract_discrete_features(self, x_oh: torch.Tensor) -> np.ndarray:
        """Map [B, 4, L] -> discrete integer feature matrix [B, K + 1] (bound TF counts + opp-groove pairs)."""
        a_raw = self.scanner(x_oh).cpu().numpy()  # [B, 2K, L]
        B, _, L = a_raw.shape
        K = self.K
        s2 = np.concatenate([self.aff_scale, self.aff_scale])[None, :, None]
        b2 = np.concatenate([self.aff_bias, self.aff_bias])[None, :, None]
        a = np.clip(s2 * a_raw + b2, -12.0, 12.0)
        feats = np.zeros((B, K + 1), dtype=np.float64)
        tau2 = np.concatenate([self.tau_ns, self.tau_ns])  # [2K]

        for bi in range(B):
            # Collect all discrete candidate sites strictly above search floor.
            above_u, above_g = np.where(a[bi] > tau2[:, None])
            if above_u.size == 0:
                continue
            scores = a[bi, above_u, above_g]
            order = np.argsort(-scores)
            if order.size > 64:
                order = order[:64]
            placed: list[tuple[int, int, int]] = []  # (u, k, pos)
            used_k = np.zeros(K, dtype=int)
            opp_pairs = 0

            for idx in order:
                u = int(above_u[idx])
                pos = int(above_g[idx])
                k = u % K
                if used_k[k] >= self.max_copies[k]:
                    continue
                clashed = False
                new_opp = 0
                for pu, _, ppos in placed:
                    cl_ov, op_ov = self._pair_overlap(u, pos, pu, ppos)
                    if cl_ov >= self.clash_thr:
                        clashed = True
                        break
                    if op_ov >= self.opp_thr:
                        new_opp += 1
                if not clashed:
                    placed.append((u, k, pos))
                    used_k[k] += 1
                    opp_pairs += new_opp

            feats[bi, :K] = used_k
            feats[bi, K] = opp_pairs
        return feats

    def fit(self, X_tr_oh: torch.Tensor, y_tr: np.ndarray, X_va_oh: torch.Tensor, y_va: np.ndarray) -> None:
        F_tr = self.extract_discrete_features(X_tr_oh)
        F_va = self.extract_discrete_features(X_va_oh)
        y_tr = np.asarray(y_tr, dtype=np.float64)
        y_va = np.asarray(y_va, dtype=np.float64)

        if not self.is_classification:
            mu_y = float(y_tr.mean())
            mu_f = F_tr.mean(axis=0)
            Fc_tr = F_tr - mu_f[None, :]
            yc_tr = y_tr - mu_y
            gram = (Fc_tr.T @ Fc_tr) / max(1, len(Fc_tr))
            rhs = (Fc_tr.T @ yc_tr) / max(1, len(Fc_tr))
            best_loss = float("inf")
            best_w = np.zeros(F_tr.shape[1])
            for lam in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
                w = np.linalg.solve(gram + lam * np.eye(F_tr.shape[1]), rhs)
                pred_v = (F_va - mu_f[None, :]) @ w + mu_y
                loss = float(np.mean((pred_v - y_va) ** 2))
                if loss < best_loss:
                    best_loss = loss
                    best_w = w
            self.coef = best_w
            self.intercept = float(mu_y - float(mu_f @ best_w))
        else:
            # L2-regularized logistic regression via fast PyTorch LBFGS/Adam on discrete features.
            Ft = torch.tensor(F_tr, dtype=torch.float32)
            yt = torch.tensor(y_tr, dtype=torch.float32)
            Fv = torch.tensor(F_va, dtype=torch.float32)
            yv = torch.tensor(y_va, dtype=torch.float32)
            best_loss = float("inf")
            best_pair = (np.zeros(F_tr.shape[1]), 0.0)
            for lam in (1e-4, 1e-3, 1e-2, 1e-1):
                lin = nn.Linear(F_tr.shape[1], 1)
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
                opt = torch.optim.Adam(lin.parameters(), lr=0.1)
                for _ in range(150):
                    opt.zero_grad()
                    loss = F.binary_cross_entropy_with_logits(lin(Ft).squeeze(1), yt) + lam * lin.weight.pow(2).sum()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    vloss = float(F.binary_cross_entropy_with_logits(lin(Fv).squeeze(1), yv).item())
                if vloss < best_loss:
                    best_loss = vloss
                    best_pair = (lin.weight.detach().numpy()[0].copy(), float(lin.bias.detach().item()))
            self.coef, self.intercept = best_pair

    def predict(self, x_oh: torch.Tensor) -> np.ndarray:
        feats = self.extract_discrete_features(x_oh)
        return (feats @ self.coef + self.intercept).astype(np.float64)
