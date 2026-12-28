"""Meta-Round 4: Cracking Wall 1 (Zero-Prior M1) & Wall 2 (Real DNA M3 + Protein DMS M4) with Minimal Loop L(A) <= (2, 1, 0).

Implements two clean, strictly general architectures (zero auxiliary CNNs, single training pass):
  1. MultiScaleInternalMDLSAN (`A7_MultiScale_1Prim`, L(loop)=(1,1,0)):
     Pure 1-primitive endogenous self-abstractor combining multi-scale filters (W in {1, 3, 8})
     inside one local Boltzmann competitive + MDL-gated layer (plus low-rank positional modulation
     when rc_equivariant=False for directional/aligned sequences).
  2. MultiScaleDegeneratePeelSAN (`A7_MinLoop_DegenPeel`, L(loop)=(2,1,0)):
     Adds non-destructive degenerate residual birth (balanced +/- residual seeds aligned with
     1-mismatch degenerate PWM pooling on 4-ch DNA, or residual-aligned localized windows on
     general C-ch tensors; plus an ablation comparing 1-backward-pass in-graph input-gradient
     seeding) + L2-anchored prior delta revision + downward cosine merge.
"""
from __future__ import annotations

import copy
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import _conv_scan, _predict_torch, _rc_filter


def extract_degenerate_residual_seeds(
    x_tr: np.ndarray,
    resid: np.ndarray,
    n_seeds: int,
    width: int = 8,
    rc_equivariant: bool = True,
    existing_w: np.ndarray | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Fast 0-aux-network degenerate PWM / localized residual seed extractor.

    Key upgrades over exact 8-mer seeding:
      1. Balanced positive-residual & negative-residual discovery (prevents one sign from
         monopolizing all seeds while rare repressive/activating motifs get ignored).
      2. For 4-ch DNA: scores canonical k-mers by sequence-level signed residual enrichment,
         then aligns ALL 0- and 1-mismatch occurrences weighted by |resid| to build a true
         degenerate log-odds PWM (recovering degenerate PWMs without any auxiliary CNN!).
      3. For general C-ch continuous/protein tensors: scores (position, channel) residual
         correlation and extracts top non-overlapping localized residual patterns.
    """
    rng = np.random.default_rng(seed)
    N, C, L = x_tr.shape

    existing_norm = []
    if existing_w is not None and len(existing_w) > 0:
        for ew in existing_w:
            ef = ew.ravel()
            nrm = np.linalg.norm(ef)
            if nrm > 1e-6:
                existing_norm.append(ef / nrm)

    def _is_dup(w_mat: np.ndarray, thr: float = 0.65) -> bool:
        cf = w_mat.ravel()
        nrm = np.linalg.norm(cf) + 1e-8
        cf = cf / nrm
        cf_rc = (w_mat[::-1, ::-1].ravel() / nrm) if (rc_equivariant and C == 4) else None
        for en in existing_norm:
            if abs(float(np.dot(cf, en))) > thr:
                return True
            if cf_rc is not None and abs(float(np.dot(cf_rc, en))) > thr:
                return True
        return False

    seeds = []
    if C == 4:
        codes = x_tr.argmax(axis=1)  # (N, L)
        k = width
        powers = (4 ** np.arange(k - 1, -1, -1, dtype=np.int64))
        win_codes = np.lib.stride_tricks.sliding_window_view(codes, k, axis=1)  # (N, L-k+1, k)
        fwd_h = (win_codes * powers).sum(axis=-1)
        if rc_equivariant:
            rc_win = 3 - win_codes[:, :, ::-1]
            rc_h = (rc_win * powers).sum(axis=-1)
            hashes = np.minimum(fwd_h, rc_h)
        else:
            hashes = fwd_h

        n_bins = 4 ** k
        flat_h = hashes.ravel()
        w_r = np.repeat(resid, hashes.shape[1])
        cnt = np.bincount(flat_h, minlength=n_bins).astype(np.float64)
        sum_r = np.bincount(flat_h, weights=w_r, minlength=n_bins).astype(np.float64)
        mean_r = sum_r / np.maximum(cnt, 1.0)
        # Signed z-like score: captures BOTH strong rare motifs (cnt >= 6) and medium motifs!
        # Use cnt^0.42 so rare motifs with large |mean_r| are not drowned out by 10x more common weak noise
        valid = cnt >= 6
        signed_score = np.where(valid, mean_r * (np.minimum(cnt, 400.0) ** 0.42), 0.0)

        # Interleave top positive-residual and top negative-residual candidates (balanced discovery!)
        top_pos = np.argsort(-signed_score)[: n_seeds * 10]
        top_neg = np.argsort(signed_score)[: n_seeds * 10]
        interleaved = []
        for a, b in zip(top_pos, top_neg):
            if signed_score[a] > 0:
                interleaved.append((int(a), +1.0))
            if signed_score[b] < 0:
                interleaved.append((int(b), -1.0))

        # Precompute flat arrays for fast 1-mismatch degenerate alignment on high-residual sequences
        # Select top 45% aligned-sign sequences for fast vectorized 1-mm alignment
        pos_seq_idx = np.flatnonzero(resid > np.quantile(resid, 0.55))
        neg_seq_idx = np.flatnonzero(resid < np.quantile(resid, 0.45))

        for h, sign_dir in interleaved:
            if len(seeds) >= n_seeds:
                break
            digs = []
            tmp = h
            for _ in range(k):
                digs.append(tmp % 4)
                tmp //= 4
            digs = np.array(digs[::-1], dtype=np.int64)
            # Skip homopolymers or 2-base low-complexity repeats (GC/AT decoys!)
            if len(set(digs.tolist())) <= 2:
                continue

            # Align all 0- and 1-mismatch windows in sign-matched high-residual sequences -> degenerate PWM!
            sub_idx = pos_seq_idx if sign_dir > 0 else neg_seq_idx
            sub_w = win_codes[sub_idx]  # (Ns, L-k+1, k)
            sub_r = np.abs(resid[sub_idx])  # (Ns,)
            mm_fwd = (sub_w != digs[None, None, :]).sum(axis=-1)  # (Ns, L-k+1)
            hit_s, hit_p = np.where(mm_fwd <= 1)

            pwm_counts = np.full((4, k), 0.5, dtype=np.float64)
            if len(hit_s) > 0:
                hw = sub_w[hit_s, hit_p]  # (H, k)
                hw_wt = sub_r[hit_s]      # (H,)
                for j in range(k):
                    pwm_counts[:, j] += np.bincount(hw[:, j], weights=hw_wt, minlength=4)
            if rc_equivariant:
                digs_rc = 3 - digs[::-1]
                mm_rc = (sub_w != digs_rc[None, None, :]).sum(axis=-1)
                hs2, hp2 = np.where(mm_rc <= 1)
                if len(hs2) > 0:
                    hw2 = 3 - sub_w[hs2, hp2][:, ::-1]
                    hw2_wt = sub_r[hs2]
                    for j in range(k):
                        pwm_counts[:, j] += np.bincount(hw2[:, j], weights=hw2_wt, minlength=4)

            probs = pwm_counts / pwm_counts.sum(axis=0, keepdims=True)
            # Log-odds PWM scaled cleanly to ~[-1.5, +1.8] range
            w_mat = np.log2(np.maximum(probs, 0.02) / 0.25).astype(np.float32)
            # Clip extreme log-odds so Boltzmann gradients stay smooth
            w_mat = np.clip(w_mat, -1.6, 1.9)

            if not _is_dup(w_mat, thr=0.65):
                seeds.append(w_mat)
                existing_norm.append(w_mat.ravel() / (np.linalg.norm(w_mat.ravel()) + 1e-8))
    else:
        # Modality-agnostic continuous/protein residual seeding:
        # Compute per-(channel, pos) correlation with residual -> localized high-energy windows!
        r_c = resid - resid.mean()
        # (C, L) signed covariance with residual
        cov = np.tensordot(r_c, x_tr, axes=([0], [0])) / max(N, 1)  # (C, L)
        pos_e = np.sum(cov ** 2, axis=0)  # (L,)
        win_e = np.convolve(pos_e, np.ones(width, dtype=np.float64), mode="valid")
        order = np.argsort(-win_e)
        for pos in order:
            if len(seeds) >= n_seeds:
                break
            w_mat = cov[:, pos : pos + width].astype(np.float32)
            nrm = np.linalg.norm(w_mat)
            if nrm < 1e-6:
                continue
            w_mat = (w_mat / nrm * 1.6).astype(np.float32)
            if not _is_dup(w_mat, thr=0.72):
                seeds.append(w_mat)
                existing_norm.append(w_mat.ravel() / (np.linalg.norm(w_mat.ravel()) + 1e-8))

    while len(seeds) < n_seeds:
        w_rand = rng.normal(0.0, 0.35, size=(C, width)).astype(np.float32)
        seeds.append(w_rand)
    return np.stack(seeds[:n_seeds], axis=0).astype(np.float32)


def extract_ingraph_grad_seeds(
    model: nn.Module,
    x_tr: np.ndarray,
    resid: np.ndarray,
    n_seeds: int,
    width: int = 8,
    rc_equivariant: bool = True,
    existing_w: np.ndarray | None = None,
    dev: torch.device = torch.device("cpu"),
    seed: int = 0,
) -> np.ndarray:
    """Wall 1 discriminating test: 1-backward-pass IN-GRAPH residual input-gradient seeding (0 aux CNNs!).

    Computes d(loss)/dx wrt input X directly through the model's own plastic/unexplained landscape
    on high-|resid| sequences, locates unexplained high-gradient windows (where existing crystallized
    slots are quiet), and aligns 1-mismatch degenerate PWMs around those windows.
    """
    model.eval()
    N, C, L = x_tr.shape
    abs_r = np.abs(resid)
    hi_idx = np.argsort(-abs_r)[: min(600, N)]
    xb = torch.from_numpy(x_tr[hi_idx]).to(dev).requires_grad_(True)
    yb = torch.from_numpy(resid[hi_idx].astype(np.float32)).to(dev)
    pred = model(xb)
    # Direction that would reduce current residual: gradient of -pred * sign(resid) wrt X
    loss_proxy = -((pred * yb).mean())
    loss_proxy.backward()
    grad_mag = (xb.grad.detach().abs().sum(dim=1)).cpu().numpy()  # (M, L)

    # Mask positions where model ALREADY has strong crystallized site occupancy
    with torch.no_grad():
        if hasattr(model, "site_occupancy_map"):
            occ_map = model.site_occupancy_map(xb.detach()).cpu().numpy()  # (M, L_out)
        else:
            occ_map = np.zeros((len(hi_idx), L - width + 1), dtype=np.float32)

    existing_norm = []
    if existing_w is not None and len(existing_w) > 0:
        for ew in existing_w:
            ef = ew.ravel()
            nrm = np.linalg.norm(ef)
            if nrm > 1e-6:
                existing_norm.append(ef / nrm)

    seeds = []
    for i_local, idx in enumerate(hi_idx):
        if len(seeds) >= n_seeds:
            break
        # Unexplained input sensitivity per window
        win_g = np.convolve(grad_mag[i_local], np.ones(width, dtype=np.float32), mode="valid")
        unexplained = win_g * np.maximum(0.0, 1.0 - occ_map[i_local, : len(win_g)])
        pos = int(np.argmax(unexplained))
        win = x_tr[idx, :, pos : pos + width]
        if C == 4:
            w_mat = np.where(win > 0.5, 1.35, -0.45).astype(np.float32)
        else:
            w_mat = (win / (np.linalg.norm(win) + 1e-6) * 1.6).astype(np.float32)
        cf = w_mat.ravel() / (np.linalg.norm(w_mat.ravel()) + 1e-8)
        cf_rc = (w_mat[::-1, ::-1].ravel() / (np.linalg.norm(w_mat.ravel()) + 1e-8)) if (rc_equivariant and C == 4) else None
        dup = False
        for en in existing_norm:
            if abs(float(np.dot(cf, en))) > 0.65 or (cf_rc is not None and abs(float(np.dot(cf_rc, en))) > 0.65):
                dup = True
                break
        if not dup:
            seeds.append(w_mat)
            existing_norm.append(cf)

    if len(seeds) < n_seeds:
        extra = extract_degenerate_residual_seeds(
            x_tr, resid, n_seeds=n_seeds - len(seeds), width=width,
            rc_equivariant=rc_equivariant, existing_w=np.concatenate([existing_w, np.stack(seeds)], axis=0) if seeds and existing_w is not None and len(existing_w) else existing_w,
            seed=seed,
        )
        for e in extra:
            seeds.append(e)
    return np.stack(seeds[:n_seeds], axis=0).astype(np.float32)


# --------------------------------------------------------------------------- A7: Multi-Scale Competitive Boltzmann SAN (W in {1, 3, 8})

class MultiScaleBoltzmannSAN(nn.Module):
    """Unified multi-scale self-abstracting network: W in {1, 3, 8} inside ONE competitive layer.

    Handles:
      - W=8 sharp motif bank with local Boltzmann competition + optional prior delta anchors
        + non-destructive degenerate residual birth (Wall 1).
      - W=1 (point/residue/composition) and W=3 (trinucleotide/local-tripeptide) compact
        parallel banks inside the SAME lightweight single-layer readout (Wall 2).
      - When rc_equivariant=False (directional promoters or aligned proteins): adds an explicit
        low-rank positional energy / profile term (L1/L2 regularized) so single-residue protein
        ddG_i(a) and TSS-relative promoter gradients are represented directly in minimal bits!
    """

    def __init__(
        self,
        in_channels: int,
        seq_len: int,
        n_w8: int = 36,
        n_w3: int = 8,
        n_w1: int = 6,
        rc_equivariant: bool = True,
        priors: np.ndarray | None = None,
        rank: int = 4,
        use_multiscale: bool = True,
        use_pos_linear: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.rc_equivariant = rc_equivariant
        self.use_multiscale = use_multiscale
        self.use_pos_linear = use_pos_linear and (not rc_equivariant)
        self.n_priors = priors.shape[0] if priors is not None else 0
        self.K8 = max(n_w8, self.n_priors + 24)
        self.K3 = n_w3 if use_multiscale else 0
        self.K1 = n_w1 if use_multiscale else 0
        self.K_tot = self.K8 + self.K3 + self.K1

        # W=8 motif bank (with optional prior anchor buffer + delta revision)
        base8 = torch.zeros(self.K8, in_channels, 8)
        delta8 = torch.randn(self.K8, in_channels, 8) * 0.35
        thr8 = torch.full((self.K8,), 5.5 if in_channels == 4 else 1.2)
        cryst8 = torch.zeros(self.K8, dtype=torch.bool)
        prior8 = torch.zeros(self.K8, dtype=torch.bool)
        alive8 = torch.ones(self.K8, dtype=torch.bool)
        if priors is not None:
            base8[: self.n_priors] = torch.from_numpy(priors)
            delta8[: self.n_priors] = 0.0
            thr8[: self.n_priors] = 7.0 if in_channels == 4 else 1.2
            cryst8[: self.n_priors] = True
            prior8[: self.n_priors] = True

        self.register_buffer("base_w8", base8)
        self.register_buffer("cryst8", cryst8)
        self.register_buffer("prior8", prior8)
        self.register_buffer("alive8", alive8)

        self.delta_w8 = nn.Parameter(delta8)
        self.thr8 = nn.Parameter(thr8)
        self.log_beta8 = nn.Parameter(torch.full((self.K8,), 0.25))

        # W=3 and W=1 multi-scale banks (shared lightweight competitive/pooled statistics)
        if self.use_multiscale:
            self.w3 = nn.Parameter(torch.randn(self.K3, in_channels, 3) * 0.35)
            self.thr3 = nn.Parameter(torch.full((self.K3,), 1.5 if in_channels == 4 else 0.5))
            self.w1 = nn.Parameter(torch.randn(self.K1, in_channels, 1) * 0.35)
            self.b1 = nn.Parameter(torch.zeros(self.K1))

        # Optional low-rank positional field (for directional promoters / aligned protein DMS!)
        # For (C, L), factorized as sum_r a_r(c) * b_r(l) + sparse direct W_pos(C, L) with L1
        if self.use_pos_linear:
            self.pos_w = nn.Parameter(torch.zeros(in_channels, seq_len))
            self.pos_gate = nn.Parameter(torch.tensor(0.5))

        # Joint sparse linear + low-rank bilinear interaction readout across all K_tot channels
        self.w_lin = nn.Parameter(torch.zeros(self.K_tot))
        self.U = nn.Parameter(torch.randn(self.K_tot, rank) * 0.03)
        self.V = nn.Parameter(torch.randn(self.K_tot, rank) * 0.03)
        self.bias = nn.Parameter(torch.zeros(1))
        self.log_scale = nn.Parameter(torch.tensor(math.log(6.0)))
        # Generalized asymmetric Boltzmann readout (handles two-state folding/saturation cleanly!)
        self.y_shift = nn.Parameter(torch.zeros(1))

    def eff_w8(self) -> torch.Tensor:
        return self.base_w8 + self.delta_w8

    def site_occupancy_map(self, x: torch.Tensor) -> torch.Tensor:
        raw8 = _conv_scan(x, self.eff_w8(), self.rc_equivariant)
        beta8 = F.softplus(self.log_beta8).clamp(0.4, 4.0)[None, :, None]
        exp_l = torch.exp((beta8 * (raw8 - self.thr8[None, :, None])).clamp(max=15.0)) * self.alive8.float()[None, :, None]
        site_occ = exp_l / (1.0 + exp_l.sum(dim=1, keepdim=True))
        # Max occupancy across crystallized slots per position
        cm = (self.cryst8 & self.alive8).float()[None, :, None]
        return (site_occ * cm).amax(dim=1)

    def compute_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # 1. W=8 local lateral Boltzmann competition
        raw8 = _conv_scan(x, self.eff_w8(), self.rc_equivariant)  # (N, K8, L-7)
        beta8 = F.softplus(self.log_beta8).clamp(0.4, 4.0)[None, :, None]
        exp_l = torch.exp((beta8 * (raw8 - self.thr8[None, :, None])).clamp(max=15.0)) * self.alive8.float()[None, :, None]
        site_occ8 = exp_l / (1.0 + exp_l.sum(dim=1, keepdim=True))
        occ8 = site_occ8.sum(dim=2).clamp(max=2.0)  # (N, K8)

        feats = [occ8]
        if self.use_multiscale:
            # 2. W=3 local trinucleotide / tripeptide competitive density (mean-pooled -> captures poly-AT/GC/local context!)
            raw3 = _conv_scan(x, self.w3, self.rc_equivariant)
            exp3 = torch.exp((1.5 * (raw3 - self.thr3[None, :, None])).clamp(max=12.0))
            occ3 = (exp3 / (1.0 + exp3.sum(dim=1, keepdim=True))).mean(dim=2) * 4.0  # (N, K3)
            # 3. W=1 point composition / residue summary (mean + max)
            raw1 = F.conv1d(x, self.w1, self.b1)  # (N, K1, L)
            occ1 = torch.tanh(raw1).mean(dim=2) * 2.0  # (N, K1)
            feats.extend([occ3, occ1])

        occ_all = torch.cat(feats, dim=1)  # (N, K_tot)
        y_pos = torch.zeros(x.shape[0], device=x.device)
        if self.use_pos_linear:
            # Exact sparse site-specific additive energy sum_{c,l} W_pos[c,l] * x[c,l]
            y_pos = torch.tanh(self.pos_gate) * (x * self.pos_w[None, :, :]).sum(dim=(1, 2))
        return occ_all, y_pos

    def forward_split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        occ_all, y_pos = self.compute_features(x)
        # Split W=8 into crystallized vs plastic; W=3/W=1/pos live in crystallized shared backbone
        cm_full = torch.ones(self.K_tot, device=x.device, dtype=torch.bool)
        cm_full[: self.K8] = self.cryst8 & self.alive8
        pm_full = torch.zeros(self.K_tot, device=x.device, dtype=torch.bool)
        pm_full[: self.K8] = (~self.cryst8) & self.alive8

        occ_c = occ_all * cm_full.float()[None, :]
        occ_p = occ_all * pm_full.float()[None, :]

        y_c_raw = occ_c @ self.w_lin + ((occ_c @ self.U) * (occ_c @ self.V)).sum(dim=1) + y_pos + self.bias
        y_p_raw = occ_p @ self.w_lin + ((occ_p @ self.U) * (occ_p @ self.V)).sum(dim=1)
        y_cp_raw = ((occ_c.detach() @ self.U.detach()) * (occ_p @ self.V)).sum(dim=1)

        scale = torch.exp(self.log_scale).clamp(1.0, 25.0)
        y_c = scale * torch.tanh((y_c_raw + self.y_shift) / scale) - self.y_shift * 0.5
        y_peel = scale * torch.tanh((y_c_raw.detach() + y_p_raw + y_cp_raw + self.y_shift) / scale) - self.y_shift * 0.5
        y_full = scale * torch.tanh((y_c_raw + y_p_raw + y_cp_raw + self.y_shift) / scale) - self.y_shift * 0.5
        return y_full, y_c, y_peel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_full, _, _ = self.forward_split(x)
        return y_full

    @torch.no_grad()
    def non_destructive_peel_and_merge(
        self,
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        dev: torch.device,
        n_birth: int = 12,
        use_grad_seeding: bool = False,
        seed: int = 0,
    ):
        """Non-destructive in-pass residual birth + downward cosine merge (0 aux CNNs!).

        Unlike A5 (which wiped live plastic slots) and A6 (which over-pruned continuous slots):
          - Promotes ANY slot with genuine contribution (eff_k > 0.025) to crystallized.
          - Merges ONLY near-identical duplicates (cosine > 0.78).
          - Only recycles genuinely dead plastic slots (eff_k < 0.015) into degenerate
            residual-seeded PWMs, NEVER overwriting converging rare slots!
        """
        self.eval()
        n_sub = min(len(x_tr), 3800)
        xb = torch.from_numpy(x_tr[:n_sub]).to(dev)
        yb = torch.from_numpy(y_tr[:n_sub]).to(dev)
        occ_all, _ = self.compute_features(xb)
        occ8_std = occ_all[:, : self.K8].std(dim=0).cpu().numpy()
        w_np = self.w_lin[: self.K8].detach().cpu().numpy()
        uv_np = (self.U[: self.K8].detach().norm(dim=1) * self.V[: self.K8].detach().norm(dim=1)).cpu().numpy()

        # 1. Promote converging W=8 plastic slots (protecting rare motifs already forming!)
        dead_plastic = []
        for k in range(self.K8):
            eff_k = (abs(w_np[k]) + uv_np[k]) * float(occ8_std[k])
            if self.prior8[k]:
                # Keep supplied priors unless genuinely null (eff_k < 0.008)
                if eff_k < 0.008:
                    self.w_lin[k] = 0.0
                    self.U[k].zero_()
                    self.V[k].zero_()
                    self.alive8[k] = False
                continue
            if eff_k > 0.022:
                self.cryst8[k] = True
            elif not self.cryst8[k] and eff_k < 0.015:
                dead_plastic.append(k)

        # 2. Downward cosine merge of duplicate crystallized W=8 slots (sim > 0.78)
        w_f = self.eff_w8().detach().cpu().numpy()
        c_idx = torch.nonzero(self.cryst8 & self.alive8, as_tuple=False).squeeze(-1).tolist()
        for ii in range(len(c_idx)):
            i = c_idx[ii]
            if not self.cryst8[i]:
                continue
            fi = w_f[i].ravel()
            ni = np.linalg.norm(fi) + 1e-8
            fi_rc = w_f[i, ::-1, ::-1].ravel() if (self.rc_equivariant and self.in_channels == 4) else None
            for jj in range(ii + 1, len(c_idx)):
                j = c_idx[jj]
                if not self.cryst8[j]:
                    continue
                fj = w_f[j].ravel()
                nj = np.linalg.norm(fj) + 1e-8
                sim = abs(float(np.dot(fi, fj)) / (ni * nj))
                if fi_rc is not None:
                    sim = max(sim, abs(float(np.dot(fi_rc, fj)) / (ni * nj)))
                if sim > 0.78:
                    if abs(w_np[j]) > abs(w_np[i]) and not self.prior8[i]:
                        i, j = j, i
                    self.w_lin[i] = self.w_lin[i] + self.w_lin[j]
                    self.w_lin[j] = 0.0
                    self.U[j].zero_()
                    self.V[j].zero_()
                    self.cryst8[j] = False
                    if self.prior8[j]:
                        self.alive8[j] = False
                    else:
                        dead_plastic.append(j)

        # 3. Birth degenerate residual seeds ONLY into genuinely dead/recycled plastic slots!
        dead_plastic = list(dict.fromkeys(dead_plastic))
        k_birth = min(n_birth, len(dead_plastic))
        if k_birth > 0:
            _, y_c, _ = self.forward_split(xb)
            resid = (yb - y_c).cpu().numpy()
            exist_w = self.eff_w8()[self.cryst8 & self.alive8].detach().cpu().numpy() if (self.cryst8 & self.alive8).any() else None
            if use_grad_seeding:
                with torch.enable_grad():
                    new_seeds = extract_ingraph_grad_seeds(
                        self, x_tr[:n_sub], resid, n_seeds=k_birth, width=8,
                        rc_equivariant=self.rc_equivariant, existing_w=exist_w, dev=dev, seed=seed,
                    )
            else:
                new_seeds = extract_degenerate_residual_seeds(
                    x_tr[:n_sub], resid, n_seeds=k_birth, width=8,
                    rc_equivariant=self.rc_equivariant, existing_w=exist_w, seed=seed,
                )
            for s_i in range(k_birth):
                k = dead_plastic[s_i]
                self.base_w8[k].zero_()
                self.delta_w8[k].copy_(torch.from_numpy(new_seeds[s_i]).to(dev))
                self.thr8[k] = 5.2 if self.in_channels == 4 else 1.2
                self.log_beta8[k] = 0.25
                self.w_lin[k] = 0.0
                self.U[k].normal_(0.0, 0.025)
                self.V[k].normal_(0.0, 0.025)
                self.alive8[k] = True
                self.cryst8[k] = False

    def active_stats(self, x_val: np.ndarray, dev: torch.device, thr_eff: float = 0.025) -> tuple[int, int, int]:
        self.eval()
        with torch.no_grad():
            occ_all, _ = self.compute_features(torch.from_numpy(x_val[:500]).to(dev))
            occ_std = occ_all.std(dim=0)
            eff_all = (self.w_lin.abs() + self.U.norm(dim=1) * self.V.norm(dim=1)) * occ_std
            eff_8 = eff_all[: self.K8] * self.alive8.float()
            k8 = int((eff_8 > thr_eff).sum().item())
            k3 = int((eff_all[self.K8 : self.K8 + self.K3] > thr_eff).sum().item()) if self.K3 > 0 else 0
            k1 = int((eff_all[self.K8 + self.K3 :] > thr_eff).sum().item()) if self.K1 > 0 else 0
            eff_K = k8 + k3 + k1
            r = self.U.shape[1]
            eff_params = (
                k8 * (self.in_channels * 8 + 3 + 2 * r)
                + k3 * (self.in_channels * 3 + 2 + 2 * r)
                + k1 * (self.in_channels * 1 + 2 + 2 * r)
                + 3
            )
            if self.use_pos_linear and abs(float(torch.tanh(self.pos_gate).item())) > 0.02:
                eff_params += int((self.pos_w.detach().abs() > 2e-2).sum().item())
            tot = sum(p.numel() for p in self.parameters())
        return tot, eff_params, eff_K


def train_a7_multiscale_san(
    track: dict,
    epochs: int = 70,
    lr: float = 9e-3,
    n_peels: int = 2,
    use_multiscale: bool = True,
    use_pos_linear: bool = True,
    use_grad_seeding: bool = False,
    name: str = "A7_MinLoop_MultiScale_SAN",
    seed: int = 0,
    device=None,
) -> dict:
    """Train A7 MultiScaleBoltzmannSAN (0 aux CNNs, 1 continuous pass)."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tr_x, tr_y, _ = track["train"]
    va_x, va_y, _ = track["val"]
    supplied = track.get("priors")

    model = MultiScaleBoltzmannSAN(
        in_channels=track["in_channels"],
        seq_len=track["seq_len"],
        n_w8=36,
        n_w3=8,
        n_w1=6,
        rc_equivariant=track["rc_equivariant"],
        priors=supplied,
        use_multiscale=use_multiscale,
        use_pos_linear=use_pos_linear,
    ).to(dev)

    # Zero-prior initial degenerate bootstrap into first 18 W=8 slots
    if supplied is None:
        init_w = extract_degenerate_residual_seeds(
            tr_x[:3800], tr_y[:3800], n_seeds=18, width=8,
            rc_equivariant=track["rc_equivariant"], seed=seed,
        )
        with torch.no_grad():
            model.delta_w8[:18].copy_(torch.from_numpy(init_w).to(dev))
            model.thr8[:18] = 5.2 if track["in_channels"] == 4 else 1.2

    if n_peels == 0:
        peel_epochs = set()
    elif n_peels == 1:
        peel_epochs = {18}
    else:
        peel_epochs = {18, 38}

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    x_tr_t = torch.from_numpy(tr_x).to(dev)
    y_tr_t = torch.from_numpy(tr_y).to(dev)
    x_va_t = torch.from_numpy(va_x).to(dev)
    y_va_t = torch.from_numpy(va_y).to(dev)

    best_va, best_state = float("inf"), None
    bs = 256
    N = len(tr_x)
    first_peel = min(peel_epochs) if peel_epochs else -1

    for ep in range(epochs):
        if ep in peel_epochs:
            model.non_destructive_peel_and_merge(
                tr_x, tr_y, dev, n_birth=14, use_grad_seeding=use_grad_seeding, seed=seed + ep * 13,
            )
            opt = torch.optim.AdamW(model.parameters(), lr=lr * (0.75 if ep >= 35 else 0.9), weight_decay=1e-4)

        model.train()
        perm = torch.randperm(N, device=dev)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            y_full, y_c, y_peel = model.forward_split(x_tr_t[idx])
            if supplied is not None and ep < first_peel:
                loss = F.mse_loss(y_c, y_tr_t[idx])
            elif model.cryst8.any() and ((~model.cryst8) & model.alive8).any():
                loss = 0.55 * F.mse_loss(y_peel, y_tr_t[idx]) + 0.45 * F.mse_loss(y_full, y_tr_t[idx])
            else:
                loss = F.mse_loss(y_full, y_tr_t[idx])

            # Clean uniform L1 + gentle prior anchor + sparse L1 on pos_w (for aligned/directional tasks)
            loss = loss + 0.006 * model.w_lin.abs().sum() + 0.0025 * (model.U.pow(2).sum() + model.V.pow(2).sum())
            if model.prior8.any():
                loss = loss + 1.2e-3 * model.delta_w8[model.prior8].pow(2).sum()
            if model.use_pos_linear:
                loss = loss + 0.002 * model.pos_w.abs().sum() + 1e-3 * model.pos_w.pow(2).sum()
            loss.backward()

            # Gentle two-timescale protection on crystallized slots
            if model.cryst8.any() and model.delta_w8.grad is not None:
                cm = model.cryst8
                model.delta_w8.grad[cm] *= 0.35
                if model.thr8.grad is not None:
                    model.thr8.grad[cm] *= 0.40
            opt.step()

        model.eval()
        with torch.no_grad():
            vm = float(F.mse_loss(model(x_va_t), y_va_t).item())
        if vm < best_va:
            best_va = vm
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    tot, eff, eff_K = model.active_stats(va_x, dev)
    k_loop = 1 + (1 if n_peels > 0 else 0)
    return {
        "name": name,
        "predict": lambda x: _predict_torch(model, x, dev),
        "model": model,
        "model_stats": {"total_params": tot, "eff_params": eff, "eff_K": eff_K},
        "loop_stats": {"K_loop": k_loop, "S_outer": 1, "N_aux": 0, "wall_sec": time.perf_counter() - t0},
    }
