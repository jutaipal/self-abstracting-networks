"""Self-contained PyTorch C=10 3D footprint co-occupancy models for DNA sequence scoring.

Consumes TFin3D's compact PFMC2 v0.3 atlas (`atlas_v03_compact.json`) and provides four
capacity-matched, RC-equivariant architectures operating on the exact same DNA input:

  1. AdditivePWMNet           - independent per-motif sigmoid occupancy sum (no co-occupancy)
  2. Overlap1DBoltzmannNet    - 1D-only axial Boltzmann competition (ablation: ignores 3D groove/azimuth)
  3. FootprintC10BoltzmannNet - TFin3D C=10 dual-shell 3D-footprint Boltzmann co-occupancy layer
                                (frozen PFMC2 v0.3 prior, prior-anchored fine-tuning, or de-novo)
  4. UnconstrainedPWMCNN      - unconstrained 1D CNN over the exact same scanned PWM occupancy map

All models share the exact same strand-tied log-odds PWM scanner (fixed from atlas PFMs or
learned conv1d filters when no human PFM prior applies, e.g., yeast DREAM).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

B_TWIST = 360.0 / 10.5
RC_PERM_10 = [0, 1, 3, 2, 7, 6, 5, 4, 9, 8]
SECTOR_ANGLES_DEG = np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0], dtype=np.float64)
N_GROOVE_CH = 4
N_SECTOR_CH = 6
N_CHANNELS = 10
LUT = {"A": 0, "C": 1, "G": 2, "T": 3}


def seqs_to_onehot(seqs: list[str], device: torch.device | str = "cpu") -> torch.Tensor:
    """Convert equal-length ACGT strings to [B, 4, L] float32 one-hot tensor."""
    L = len(seqs[0])
    arr = np.zeros((len(seqs), 4, L), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(s):
            idx = LUT.get(ch)
            if idx is not None:
                arr[i, idx, j] = 1.0
    return torch.from_numpy(arr).to(device)


def pfm_to_centered_pwm(pfm: list[list[float]], width_pad: int, pseudocount: float = 0.5) -> np.ndarray:
    """Convert 4 x W PFM counts into a centered [4, width_pad] log2-odds filter (padded with 0)."""
    mat = np.asarray(pfm, dtype=np.float64) + pseudocount
    probs = mat / mat.sum(axis=0, keepdims=True)
    log_odds = np.log2(np.clip(probs / 0.25, 1e-6, None))
    w = log_odds.shape[1]
    out = np.zeros((4, width_pad), dtype=np.float32)
    start = (width_pad - w) // 2
    if w <= width_pad:
        out[:, start : start + w] = log_odds.astype(np.float32)
    else:
        trim = (w - width_pad) // 2
        out[:, :] = log_odds[:, trim : trim + width_pad].astype(np.float32)
    return out


def params_from_footprint(fp: dict, half_window: int = 8, logit_scale: float = 3.0) -> dict:
    """Exact match to TFin3D diff_footprint.params_from_pfmc2_footprint."""
    w = int(fp["width"])
    env = fp["envelope"]
    masks = fp["col_masks"]
    center = 0.5 * (w + 1.0)
    k_len = 2 * half_window + 1
    deltas = np.arange(-half_window, half_window + 1, dtype=np.float64)

    g_prob = np.full((N_GROOVE_CH, k_len), 0.05, dtype=np.float64)
    for col_1based, m in enumerate(masks, 1):
        j = int(round((col_1based - center) + half_window))
        if 0 <= j < k_len and m != "ND" and m is not None:
            mi = int(m)
            for b in range(4):
                g_prob[b, j] = 0.95 if (mi & (1 << b)) else 0.05

    dna_min = env.get("dna_pos_min")
    dna_max = env.get("dna_pos_max")
    if dna_min is not None and dna_max is not None:
        d_lo, d_hi = dna_min - center, dna_max - center
        for j, dv in enumerate(deltas):
            col_est = dv + center
            if (col_est < 1.0 or col_est > w) and (d_lo - 0.5 <= dv <= d_hi + 0.5):
                g_prob[2, j] = max(g_prob[2, j], 0.5)
                g_prob[3, j] = max(g_prob[3, j], 0.5)

    groove_logits = np.clip(np.log(g_prob / (1.0 - g_prob)), -logit_scale, logit_scale)

    b_min = env.get("body_pos_min")
    b_max = env.get("body_pos_max")
    body_d_min, body_d_max = (-2.5, 2.5) if (b_min is None or b_max is None) else (float(b_min - center), float(b_max - center))

    phi_start = env.get("phi_start")
    phi_span = env.get("phi_span")
    if phi_start is None or phi_span is None:
        phi_center_deg, half_span_deg = 90.0, 60.0
    else:
        phi_pfm1_mid = (float(phi_start) + 0.5 * float(phi_span)) % 360.0
        phi_center_deg = (phi_pfm1_mid - B_TWIST * (center - 1.0)) % 360.0
        half_span_deg = float(np.clip(0.5 * float(phi_span), 15.0, 170.0))

    phi_rad = math.radians(phi_center_deg)
    frac_h = float(np.clip((half_span_deg - 10.0) / 165.0, 0.02, 0.98))
    return dict(
        groove_logits=groove_logits,
        body_d_min=body_d_min,
        body_d_max=body_d_max,
        phi_cos=math.cos(phi_rad),
        phi_sin=math.sin(phi_rad),
        logit_h=math.log(frac_h / (1.0 - frac_h)),
    )


def load_compact_atlas(path: Path | str, max_motifs: int | None = None) -> tuple[list[dict], np.ndarray]:
    """Load compact TFin3D PFMC2 v0.3 atlas -> (entries, pwm_filters [K, 4, W_pad])."""
    data = json.loads(Path(path).read_text())
    entries = data["entries"]
    if max_motifs is not None:
        entries = entries[:max_motifs]
    w_pad = max(int(e["width"]) for e in entries)
    if w_pad % 2 == 0:
        w_pad += 1  # odd width gives exact same-length padding in conv1d
    pwms = np.stack([pfm_to_centered_pwm(e["pfm"], w_pad) for e in entries], axis=0)
    return entries, pwms


class StrandTiedScanner(nn.Module):
    """Scan [B, 4, L] DNA one-hot with K strand-tied PWMs -> centered log-odds [B, 2*K, L]."""

    def __init__(self, init_pwms: np.ndarray | None = None, K: int = 32, width: int = 11,
                 trainable: bool = False, seed: int = 0) -> None:
        super().__init__()
        if init_pwms is not None:
            K, _, width = init_pwms.shape
            w_init = torch.tensor(init_pwms, dtype=torch.float32)
            # Threshold calibrated to 65% of max PWM score so background scores are negative.
            max_sc = w_init.amax(dim=1).sum(dim=1)
            thr_init = 0.65 * max_sc
        else:
            g = torch.Generator().manual_seed(seed)
            w_init = torch.randn((K, 4, width), generator=g) * 0.3
            thr_init = torch.full((K,), 1.5, dtype=torch.float32)

        self.K = int(K)
        self.width = int(width)
        self.pad = self.width // 2
        self.trainable = bool(trainable)
        self.weight = nn.Parameter(w_init, requires_grad=trainable)
        self.threshold = nn.Parameter(thr_init, requires_grad=True)

    def forward(self, x_oh: torch.Tensor) -> torch.Tensor:
        w = self.weight
        if self.trainable:
            w = w - w.mean(dim=1, keepdim=True)
        w_rc = w.flip((1, 2))
        f = torch.cat([w, w_rc], dim=0)  # [2K, 4, W]
        raw = F.conv1d(x_oh, f, padding=self.pad)
        # Ensure output length equals input length L even for even filter widths.
        if raw.shape[2] > x_oh.shape[2]:
            raw = raw[:, :, : x_oh.shape[2]]
        thr2 = torch.cat([self.threshold, self.threshold])[None, :, None]
        return raw - thr2


class AdditivePWMNet(nn.Module):
    """Baseline 1: Independent per-motif sigmoid occupancy sum (no co-occupancy interaction)."""

    def __init__(self, scanner: StrandTiedScanner, out_dim: int = 1) -> None:
        super().__init__()
        self.scanner = scanner
        K = scanner.K
        self.aff_scale = nn.Parameter(torch.ones(K))
        self.aff_bias = nn.Parameter(torch.zeros(K))
        self.readout_w = nn.Parameter(torch.zeros(K, out_dim))
        self.readout_b = nn.Parameter(torch.zeros(out_dim))
        self.out_dim = out_dim

    def forward(self, x_oh: torch.Tensor) -> torch.Tensor:
        a_raw = self.scanner(x_oh)
        s2 = torch.cat([self.aff_scale, self.aff_scale])[None, :, None]
        b2 = torch.cat([self.aff_bias, self.aff_bias])[None, :, None]
        p = torch.sigmoid(s2 * a_raw + b2)
        K = self.scanner.K
        p_sum = p[:, :K, :].sum(dim=2) + p[:, K:, :].sum(dim=2)
        y = p_sum @ self.readout_w + self.readout_b[None, :]
        return y.squeeze(1) if self.out_dim == 1 else y


class Overlap1DBoltzmannNet(nn.Module):
    """Baseline 2: 1D-only axial Boltzmann steric competition (ignores 3D groove & azimuth)."""

    def __init__(self, scanner: StrandTiedScanner, footprints: list[dict | None] | None = None,
                 out_dim: int = 1, half_window: int = 8) -> None:
        super().__init__()
        self.scanner = scanner
        self.K = scanner.K
        self.out_dim = out_dim
        self.half_window = half_window
        deltas = np.arange(-half_window, half_window + 1, dtype=np.float32)
        d_min = np.full(self.K, -3.0, dtype=np.float32)
        d_max = np.full(self.K, 3.0, dtype=np.float32)
        if footprints is not None:
            for k, fp in enumerate(footprints):
                if fp is None:
                    continue
                p = params_from_footprint(fp, half_window=half_window)
                d_min[k] = p["body_d_min"]
                d_max[k] = p["body_d_max"]
        self.register_buffer("deltas", torch.tensor(deltas))
        self.register_buffer("d_min", torch.tensor(d_min))
        self.register_buffer("d_max", torch.tensor(d_max))
        self.raw_kappa = nn.Parameter(torch.tensor(-1.5))
        self.aff_scale = nn.Parameter(torch.ones(self.K))
        self.aff_bias = nn.Parameter(torch.zeros(self.K))
        self.readout_w = nn.Parameter(torch.zeros(self.K, out_dim))
        self.readout_b = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x_oh: torch.Tensor) -> torch.Tensor:
        a_raw = self.scanner(x_oh)
        K = self.K
        s2 = torch.cat([self.aff_scale, self.aff_scale])[None, :, None]
        b2 = torch.cat([self.aff_bias, self.aff_bias])[None, :, None]
        a = (s2 * a_raw + b2).clamp(-15.0, 15.0)
        w = torch.exp(a)
        # Occupancy-gated competing mass: sub-threshold background (p0 << 1) exerts ~0 steric clash.
        w_comp = torch.sigmoid(a) * w

        # C=1 axial kernel [2K, 1, L_K] normalized to unit L2 energy.
        g_pos = torch.sigmoid((self.deltas[None, :] - self.d_min[:, None]) / 0.5) * torch.sigmoid((self.d_max[:, None] - self.deltas[None, :]) / 0.5)
        g_pos = g_pos[:, None, :]  # [K, 1, L_K]
        g_neg = g_pos.flip(2)
        F1 = torch.cat([g_pos, g_neg], dim=0)
        F1 = F1 / torch.sqrt(F1.pow(2).sum(dim=(1, 2), keepdim=True).clamp_min(1e-6))

        O_w = F.conv_transpose1d(w_comp, F1, padding=self.half_window)
        c_net = F.relu(F.conv1d(O_w, F1, padding=self.half_window) - w_comp)
        kappa = F.softplus(self.raw_kappa)
        p = w / (1.0 + w + kappa * c_net)

        p_sum = p[:, :K, :].sum(dim=2) + p[:, K:, :].sum(dim=2)
        y = p_sum @ self.readout_w + self.readout_b[None, :]
        return y.squeeze(1) if self.out_dim == 1 else y


class FootprintC10BoltzmannNet(nn.Module):
    """TFin3D C=10 3D-footprint Boltzmann co-occupancy sequence network."""

    def __init__(
        self,
        scanner: StrandTiedScanner,
        footprints: list[dict | None] | None = None,
        *,
        out_dim: int = 1,
        half_window: int = 8,
        n_steps: int = 2,
        train_footprints: bool = False,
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

        self.raw_clash = nn.Parameter(torch.tensor([0.5, 0.5, -1.0, 0.2], dtype=torch.float32))
        self.raw_kappa = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
        self.w_opp_groove = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.w_adj_body = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.w_syn_opp = nn.Parameter(torch.zeros(out_dim, dtype=torch.float32))
        self.aff_scale = nn.Parameter(torch.ones(self.K))
        self.aff_bias = nn.Parameter(torch.zeros(self.K))
        self.readout_w = nn.Parameter(torch.zeros(self.K, out_dim))
        self.readout_b = nn.Parameter(torch.zeros(out_dim))

    def set_footprints_trainable(self, flag: bool) -> None:
        self.train_footprints = bool(flag)
        for p in (self.groove_logits, self.body_d_min, self.body_d_max,
                  self.phi_cos, self.phi_sin, self.logit_h):
            p.requires_grad_(self.train_footprints)

    def prior_anchor_loss(self) -> torch.Tensor:
        if not bool(self.has_prior.any()):
            return self.raw_clash.new_tensor(0.0)
        m = self.has_prior
        return (
            (self.groove_logits[m] - self.prior_groove_logits[m]).pow(2).mean()
            + (self.body_d_min[m] - self.prior_body_d_min[m]).pow(2).mean()
            + (self.body_d_max[m] - self.prior_body_d_max[m]).pow(2).mean()
            + (self.phi_cos[m] - self.prior_phi_cos[m]).pow(2).mean()
            + (self.phi_sin[m] - self.prior_phi_sin[m]).pow(2).mean()
            + (self.logit_h[m] - self.prior_logit_h[m]).pow(2).mean()
        )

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

    def forward(self, x_oh: torch.Tensor) -> torch.Tensor:
        a_raw = self.scanner(x_oh)
        K = self.K
        s2 = torch.cat([self.aff_scale, self.aff_scale])[None, :, None]
        b2 = torch.cat([self.aff_bias, self.aff_bias])[None, :, None]
        a = (s2 * a_raw + b2).clamp(-15.0, 15.0)
        w = torch.exp(a)
        w_comp = torch.sigmoid(a) * w

        F_kern = self.render_kernels()
        lam4 = F.softplus(self.raw_clash)
        lam_c = torch.stack([lam4[0], lam4[1], lam4[2], lam4[2],
                             lam4[3], lam4[3], lam4[3], lam4[3], lam4[3], lam4[3]])
        F_w = F_kern * torch.sqrt(lam_c + 1e-12)[None, :, None]
        F_clash = F_w / torch.sqrt(F_w.pow(2).sum(dim=(1, 2), keepdim=True).clamp_min(1e-6))

        O_w = F.conv_transpose1d(w_comp, F_clash, padding=self.half_window)
        c_net = F.relu(F.conv1d(O_w, F_clash, padding=self.half_window) - w_comp)
        kappa = F.softplus(self.raw_kappa)
        p = w / (1.0 + w + kappa * c_net)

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
            E_coop = (F.conv1d(MO_p, F_kern, padding=self.half_window) - p * S_coop[None, :, None]).clamp(-8.0, 8.0)
            a_eff = (a + E_coop).clamp(-15.0, 15.0)
            w_eff = torch.exp(a_eff)
            w_eff_comp = torch.sigmoid(a_eff) * w_eff
            O_w2 = F.conv_transpose1d(w_eff_comp, F_clash, padding=self.half_window)
            c_net2 = F.relu(F.conv1d(O_w2, F_clash, padding=self.half_window) - w_eff_comp)
            p = w_eff / (1.0 + w_eff + kappa * c_net2)

        O_fin = F.conv_transpose1d(p, F_kern, padding=self.half_window)
        F01_self = (F_kern[:, 0, :] * F_kern[:, 1, :]).sum(dim=1)
        syn = (O_fin[:, 0, :] * O_fin[:, 1, :]).sum(dim=1) - torch.einsum("bul,u->b", p * p, F01_self)
        p_sum = p[:, :K, :].sum(dim=2) + p[:, K:, :].sum(dim=2)
        y = p_sum @ self.readout_w + self.readout_b[None, :] + syn[:, None] * self.w_syn_opp[None, :]
        return y.squeeze(1) if self.out_dim == 1 else y


class UnconstrainedPWMCNN(nn.Module):
    """Baseline 3: Unconstrained 1D CNN over the exact same scanned PWM occupancy map."""

    def __init__(self, scanner: StrandTiedScanner, hidden: int = 24, k_len: int = 15, out_dim: int = 1) -> None:
        super().__init__()
        self.scanner = scanner
        self.out_dim = out_dim
        self.conv = nn.Conv1d(2 * scanner.K, hidden, k_len, padding=k_len // 2)
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x_oh: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(self.scanner(x_oh))
        h = F.relu(self.conv(p)).sum(dim=2)
        y = self.head(h)
        return y.squeeze(1) if self.out_dim == 1 else y
