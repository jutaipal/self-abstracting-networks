"""Portfolio of 5 Mechanistically Distinct Self-Abstracting Network Families.

All architectures operate generically on (N, C_in, L) sequence tensors (4-ch DNA with
optional RC equivariance, or 25-ch protein DMS delta features) with zero domain hacks.

Families (ordered by Loop Complexity L(A) = (K_loop, S_outer, N_aux)):
  - B0_E2E_CNN              : (0, 1, 0) Standard end-to-end CNN (+ naive concat on priors)
  - A1_Internal_MDL_Gate    : (1, 1, 0) Differentiable MDL gate + local Boltzmann competition
  - A2_Dual_Timescale_SlotPeel : (2, 1, 0) Single-pass crystallized/plastic stop-grad peeling + merge/reseed
  - A3_Orthogonal_Anchor_Inject: (2, 1, 0) Anchor prior path + local delta revision + orthogonal residual E2E
  - A4_Mini_Adversarial_Loop: (5, 3, 2) Heavyweight multi-model adversarial loop (f_BB + 3x r_BB attribution extract)
"""
from __future__ import annotations

import copy
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _rc_tensor(x: torch.Tensor) -> torch.Tensor:
    """Reverse complement for 4-channel ACGT tensor (N, 4, L)."""
    return torch.flip(x, dims=[1, 2])


def _rc_filter(w: torch.Tensor) -> torch.Tensor:
    """Reverse complement for (K, 4, W) conv filter."""
    return torch.flip(w, dims=[1, 2])


def _conv_scan(x: torch.Tensor, weight: torch.Tensor, rc_equivariant: bool) -> torch.Tensor:
    """Scan filters (K, C, W) across (N, C, L). Returns (N, K, L_out) max over strands if RC."""
    fwd = F.conv1d(x, weight)
    if rc_equivariant and x.shape[1] == 4:
        rev = F.conv1d(x, _rc_filter(weight))
        return torch.maximum(fwd, rev)
    return fwd


def _extract_top_residual_windows(
    x_tr: np.ndarray,
    resid: np.ndarray,
    n_seeds: int,
    width: int = 8,
    rc_equivariant: bool = True,
    existing_w: np.ndarray | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Fast modality-agnostic data-driven window seeding from high-|residual| training sequences.

    Works on both 4-ch DNA (scores enriched k-mer/window contrast between top-|resid| and bulk)
    and general C-channel continuous tensors (high-norm delta windows in top-|resid| sequences).
    Returns (n_seeds, C, width) float32 filter initializations.
    """
    rng = np.random.default_rng(seed)
    N, C, L = x_tr.shape
    abs_r = np.abs(resid)
    q = max(float(np.quantile(abs_r, 0.88)), 1e-6)
    hi_idx = np.flatnonzero(abs_r >= q)
    if len(hi_idx) < 20:
        hi_idx = np.argsort(-abs_r)[: max(20, min(N, 200))]

    seeds = []
    if C == 4:
        # Exact fast k-mer enrichment contrast: signed residual enrichment on top vs all sequences!
        # Convert one-hot (N, 4, L) -> integer codes 0..3
        codes = x_tr.argmax(axis=1)  # (N, L)
        k = width
        powers = (4 ** np.arange(k - 1, -1, -1, dtype=np.int64))
        # Vectorized sliding k-mer hash across all sequences
        # Shape: (N, L-k+1)
        win_codes = np.lib.stride_tricks.sliding_window_view(codes, k, axis=1)  # (N, L-k+1, k)
        hashes = (win_codes * powers).sum(axis=-1)  # (N, L-k+1)
        if rc_equivariant:
            rc_win = 3 - win_codes[:, :, ::-1]
            rc_hashes = (rc_win * powers).sum(axis=-1)
            hashes = np.minimum(hashes, rc_hashes)

        n_bins = 4 ** k
        # Presence per sequence (dedup within seq via flat sorting/bincount on unique pairs or fast weighting)
        # Fast approximate sequence-level signed residual sum & count per k-mer
        flat_h = hashes.ravel()
        w_r = np.repeat(resid, hashes.shape[1])
        cnt = np.bincount(flat_h, minlength=n_bins).astype(np.float64)
        sum_r = np.bincount(flat_h, weights=w_r, minlength=n_bins).astype(np.float64)
        # Residual t-like enrichment score: |mean_r| * sqrt(cnt) with min count >= 8
        mean_r = sum_r / np.maximum(cnt, 1.0)
        score = np.where(cnt >= 8, np.abs(mean_r) * np.sqrt(np.minimum(cnt, 400.0)), 0.0)
        # Exclude homopolymers / trivial low-complexity k-mers
        top_hashes = np.argsort(-score)[: n_seeds * 12]

        existing_norm = []
        if existing_w is not None and len(existing_w) > 0:
            for ew in existing_w:
                ew_f = ew.ravel()
                nrm = np.linalg.norm(ew_f)
                if nrm > 1e-6:
                    existing_norm.append(ew_f / nrm)

        for h in top_hashes:
            if score[h] <= 0 or len(seeds) >= n_seeds:
                break
            # Decode k-mer -> sharp centered PWM log-odds initialization
            digs = []
            tmp = int(h)
            for _ in range(k):
                digs.append(tmp % 4)
                tmp //= 4
            digs = digs[::-1]
            if len(set(digs)) <= 1:
                continue
            w_mat = np.full((4, k), -0.45, dtype=np.float32)
            for j, d in enumerate(digs):
                w_mat[d, j] = 1.35
            # Check cosine dedup against existing and newly added seeds (including RC)
            cand_f = w_mat.ravel()
            cand_f = cand_f / (np.linalg.norm(cand_f) + 1e-8)
            cand_rc = w_mat[::-1, ::-1].ravel()
            cand_rc = cand_rc / (np.linalg.norm(cand_rc) + 1e-8)
            dup = False
            for en in existing_norm:
                if abs(float(np.dot(cand_f, en))) > 0.62 or (rc_equivariant and abs(float(np.dot(cand_rc, en))) > 0.62):
                    dup = True
                    break
            if not dup:
                seeds.append(w_mat)
                existing_norm.append(cand_f)
    else:
        # Modality-agnostic continuous/protein window seeding: pick high-energy windows from top-|resid| seqs
        chosen = rng.choice(hi_idx, size=min(len(hi_idx), n_seeds * 4), replace=False)
        for idx in chosen:
            if len(seeds) >= n_seeds:
                break
            xi = x_tr[idx]  # (C, L)
            # Sliding L2 norm to locate mutated/active region
            e = np.sum(xi ** 2, axis=0)
            cs = np.convolve(e, np.ones(width, dtype=np.float32), mode="valid")
            pos = int(np.argmax(cs))
            w_mat = xi[:, pos : pos + width].copy()
            nrm = np.linalg.norm(w_mat) + 1e-6
            seeds.append((w_mat / nrm * 1.5).astype(np.float32))

    # Pad any remaining slots with random orthogonalized init
    while len(seeds) < n_seeds:
        w_rand = rng.normal(0.0, 0.4, size=(C, width)).astype(np.float32)
        seeds.append(w_rand)
    return np.stack(seeds[:n_seeds], axis=0).astype(np.float32)


def _predict_torch(model: nn.Module, x_np: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x_np), batch_size):
            xb = torch.from_numpy(x_np[i : i + batch_size]).to(device)
            preds.append(model(xb).detach().cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32)


def _count_effective_params(model: nn.Module, thr: float = 1e-2) -> tuple[int, int]:
    """Count total parameters and active effective parameters (magnitude > thr)."""
    tot = 0
    eff = 0
    for p in model.parameters():
        if not p.requires_grad:
            continue
        arr = p.detach().abs()
        tot += arr.numel()
        eff += int((arr > thr).sum().item())
    return tot, eff


# --------------------------------------------------------------------------- B0: Standard End-to-End CNN Baseline

class E2ECNN(nn.Module):
    """Standard 1D Dilated Motif CNN baseline (with optional naive prior concatenation)."""

    def __init__(self, in_channels: int, hidden: int = 64, width: int = 8, rc_equivariant: bool = True,
                 priors: np.ndarray | None = None):
        super().__init__()
        self.rc_equivariant = rc_equivariant
        self.conv1 = nn.Conv1d(in_channels, hidden, kernel_size=width, padding=width // 2)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=4, dilation=2)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.has_priors = priors is not None
        n_pr = priors.shape[0] if priors is not None else 0
        if priors is not None:
            self.register_buffer("prior_w", torch.from_numpy(priors))
        self.head = nn.Sequential(
            nn.Linear(hidden * 2 + n_pr, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def _encode_strand(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = h + F.gelu(self.bn2(self.conv2(h)))
        return torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self._encode_strand(x)
        if self.rc_equivariant and x.shape[1] == 4:
            feat = 0.5 * (feat + self._encode_strand(_rc_tensor(x)))
        if self.has_priors:
            ps = _conv_scan(x, self.prior_w, self.rc_equivariant)
            p_occ = torch.sigmoid(1.2 * (ps - 7.5)).sum(dim=2).clamp(max=1.5)
            feat = torch.cat([feat, p_occ], dim=1)
        return self.head(feat).squeeze(-1)


def train_b0_e2e_cnn(track: dict, epochs: int = 40, lr: float = 2e-3, seed: int = 0, device=None) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tr_x, tr_y, _ = track["train"]
    va_x, va_y, _ = track["val"]

    model = E2ECNN(
        in_channels=track["in_channels"], hidden=64, width=8,
        rc_equivariant=track["rc_equivariant"], priors=track.get("priors"),
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    x_tr_t = torch.from_numpy(tr_x).to(dev)
    y_tr_t = torch.from_numpy(tr_y).to(dev)
    x_va_t = torch.from_numpy(va_x).to(dev)
    y_va_t = torch.from_numpy(va_y).to(dev)

    best_va, best_state = float("inf"), None
    bs = 256
    N = len(tr_x)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, device=dev)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            loss = F.mse_loss(model(x_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vm = float(F.mse_loss(model(x_va_t), y_va_t).item())
        if vm < best_va:
            best_va = vm
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    tot, eff = _count_effective_params(model)
    return {
        "name": "B0_E2E_CNN",
        "predict": lambda x: _predict_torch(model, x, dev),
        "model": model,
        "model_stats": {"total_params": tot, "eff_params": eff, "eff_K": 64},
        "loop_stats": {"K_loop": 0, "S_outer": 1, "N_aux": 0, "wall_sec": time.perf_counter() - t0},
    }


# --------------------------------------------------------------------------- A1: Internal Differentiable MDL Gate + Competitive Inhibition

class InternalMDLGateNet(nn.Module):
    """1-primitive endogenous self-abstractor: Boltzmann filter bank + lateral competition + MDL gate.

    Zero outer loop, zero auxiliary networks.
    """

    def __init__(self, in_channels: int, n_slots: int = 48, width: int = 8, rc_equivariant: bool = True,
                 priors: np.ndarray | None = None, rank: int = 4):
        super().__init__()
        self.in_channels = in_channels
        self.width = width
        self.rc_equivariant = rc_equivariant
        self.n_priors = priors.shape[0] if priors is not None else 0
        self.n_slots = n_slots
        self.K = self.n_priors + n_slots

        # Filter bank: if priors exist, initialize first n_priors cleanly with small delta refinement
        w_init = torch.randn(self.K, in_channels, width) * 0.35
        thr_init = torch.full((self.K,), 4.0)
        if priors is not None:
            w_init[: self.n_priors] = torch.from_numpy(priors)
            thr_init[: self.n_priors] = 7.2
            self.register_buffer("prior_anchor", torch.from_numpy(priors))
        else:
            self.prior_anchor = None

        self.filters = nn.Parameter(w_init)
        self.thr = nn.Parameter(thr_init)
        self.log_beta = nn.Parameter(torch.full((self.K,), 0.2))
        # Differentiable MDL gate logits (soft-L0 / group sparsity)
        self.gate_logits = nn.Parameter(torch.full((self.K,), 0.5))
        # Sparse linear + low-rank bilinear interaction readout
        self.w_lin = nn.Parameter(torch.zeros(self.K))
        self.U = nn.Parameter(torch.randn(self.K, rank) * 0.05)
        self.V = nn.Parameter(torch.randn(self.K, rank) * 0.05)
        self.bias = nn.Parameter(torch.zeros(1))
        self.log_scale = nn.Parameter(torch.tensor(math.log(6.0)))

    def compute_occ(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = _conv_scan(x, self.filters, self.rc_equivariant)  # (N, K, L_out)
        beta = F.softplus(self.log_beta).clamp(0.3, 4.0)[None, :, None]
        logits = beta * (raw - self.thr[None, :, None])
        # Local lateral Boltzmann competition across slots at each position:
        # occ_k(p) = exp(logit_k(p)) / (1 + sum_j g_j * exp(logit_j(p)))
        # Prevents unphysical filter superposition and flank clutter!
        g = torch.sigmoid(self.gate_logits)  # (K,)
        exp_l = torch.exp(logits.clamp(max=15.0)) * g[None, :, None]
        denom = 1.0 + exp_l.sum(dim=1, keepdim=True)
        site_occ = exp_l / denom  # in [0, 1], mutually exclusive competition!
        occ = site_occ.sum(dim=2).clamp(max=2.0)  # (N, K)
        return occ, g

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        occ, g = self.compute_occ(x)
        eff_occ = occ * g[None, :]
        y_lin = eff_occ @ self.w_lin + self.bias
        y_int = ((eff_occ @ self.U) * (eff_occ @ self.V)).sum(dim=1)
        scale = torch.exp(self.log_scale).clamp(1.0, 25.0)
        return scale * torch.tanh((y_lin + y_int) / scale)

    def mdl_penalty(self, lam_gate: float = 0.015, lam_w: float = 2e-4, lam_prior_delta: float = 2e-3) -> torch.Tensor:
        g = torch.sigmoid(self.gate_logits)
        # Explicit MDL proxy: active slot count + active filter/readout weight norms
        pen = lam_gate * g.sum()
        f_norm = self.filters.pow(2).sum(dim=(1, 2))
        pen = pen + lam_w * (g * f_norm).sum() + 0.008 * (g * self.w_lin.abs()).sum()
        pen = pen + 0.004 * (self.U.pow(2).sum() + self.V.pow(2).sum())
        if self.prior_anchor is not None:
            # Gentle anchor on prior filters so good priors stay crisp while corrupted ones can shift
            pen = pen + lam_prior_delta * (self.filters[: self.n_priors] - self.prior_anchor).pow(2).sum()
        return pen

    def active_stats(self, thr_eff: float = 0.08) -> tuple[int, int, int]:
        g = torch.sigmoid(self.gate_logits).detach()
        eff_w = (g * self.w_lin.detach().abs()) + g * (self.U.detach().norm(dim=1) * self.V.detach().norm(dim=1))
        active = eff_w > thr_eff
        eff_K = int(active.sum().item())
        per_slot = self.in_channels * self.width + 3 + 1 + 2 * self.U.shape[1]
        tot = sum(p.numel() for p in self.parameters())
        eff_params = eff_K * per_slot + 2
        return tot, eff_params, eff_K


def train_a1_internal_mdl(track: dict, epochs: int = 65, lr: float = 8e-3, seed: int = 0, device=None) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tr_x, tr_y, _ = track["train"]
    va_x, va_y, _ = track["val"]

    model = InternalMDLGateNet(
        in_channels=track["in_channels"], n_slots=48, width=8,
        rc_equivariant=track["rc_equivariant"], priors=track.get("priors"),
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    x_tr_t = torch.from_numpy(tr_x).to(dev)
    y_tr_t = torch.from_numpy(tr_y).to(dev)
    x_va_t = torch.from_numpy(va_x).to(dev)
    y_va_t = torch.from_numpy(va_y).to(dev)

    best_va, best_state = float("inf"), None
    bs = 256
    N = len(tr_x)
    for ep in range(epochs):
        model.train()
        # Mild MDL warmup so filters form before gates prune
        mdl_scale = min(1.0, (ep + 1) / 15.0)
        perm = torch.randperm(N, device=dev)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            pred = model(x_tr_t[idx])
            loss = F.mse_loss(pred, y_tr_t[idx]) + mdl_scale * model.mdl_penalty()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vm = float(F.mse_loss(model(x_va_t), y_va_t).item())
        if vm < best_va:
            best_va = vm
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    tot, eff, eff_K = model.active_stats()
    return {
        "name": "A1_Internal_MDL_Gate",
        "predict": lambda x: _predict_torch(model, x, dev),
        "model": model,
        "model_stats": {"total_params": tot, "eff_params": eff, "eff_K": eff_K},
        "loop_stats": {"K_loop": 1, "S_outer": 1, "N_aux": 0, "wall_sec": time.perf_counter() - t0},
    }


# --------------------------------------------------------------------------- A2: Dual-Timescale Self-Peeling + Merge/Reseed (Inside One Pass!)

class DualTimescaleSlotPeelNet(nn.Module):
    """2-primitive endogenous self-abstractor: crystallized vs plastic slots in ONE continuous pass.

    Primitive 1: Stop-gradient residual peeling (plastic slots fit y - sg(y_cryst)).
    Primitive 2: In-pass crystallization + cosine downward-merge + residual window re-seeding.
    Zero auxiliary networks, single pass (S_outer=1).
    """

    def __init__(self, in_channels: int, n_slots: int = 44, width: int = 8, rc_equivariant: bool = True,
                 priors: np.ndarray | None = None, rank: int = 4):
        super().__init__()
        self.in_channels = in_channels
        self.width = width
        self.rc_equivariant = rc_equivariant
        self.n_priors = priors.shape[0] if priors is not None else 0
        self.K = self.n_priors + n_slots

        w_init = torch.randn(self.K, in_channels, width) * 0.35
        thr_init = torch.full((self.K,), 4.5)
        cryst_mask = torch.zeros(self.K, dtype=torch.bool)
        if priors is not None:
            w_init[: self.n_priors] = torch.from_numpy(priors)
            thr_init[: self.n_priors] = 7.2
            cryst_mask[: self.n_priors] = True
            self.register_buffer("prior_anchor", torch.from_numpy(priors))
        else:
            self.prior_anchor = None

        self.register_buffer("cryst_mask", cryst_mask)
        self.register_buffer("alive_mask", torch.ones(self.K, dtype=torch.bool))
        self.filters = nn.Parameter(w_init)
        self.thr = nn.Parameter(thr_init)
        self.log_beta = nn.Parameter(torch.full((self.K,), 0.2))
        self.w_lin = nn.Parameter(torch.zeros(self.K))
        self.U = nn.Parameter(torch.randn(self.K, rank) * 0.04)
        self.V = nn.Parameter(torch.randn(self.K, rank) * 0.04)
        self.bias = nn.Parameter(torch.zeros(1))
        self.log_scale = nn.Parameter(torch.tensor(math.log(6.0)))

    def _slot_occ(self, x: torch.Tensor) -> torch.Tensor:
        raw = _conv_scan(x, self.filters, self.rc_equivariant)
        beta = F.softplus(self.log_beta).clamp(0.4, 4.0)[None, :, None]
        logits = beta * (raw - self.thr[None, :, None])
        alive = self.alive_mask.float()[None, :, None]
        exp_l = torch.exp(logits.clamp(max=15.0)) * alive
        site_occ = exp_l / (1.0 + exp_l.sum(dim=1, keepdim=True))
        return site_occ.sum(dim=2).clamp(max=2.0)  # (N, K)

    def forward_split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        occ = self._slot_occ(x)
        cm = self.cryst_mask.float()[None, :]
        pm = (self.alive_mask & (~self.cryst_mask)).float()[None, :]

        occ_c = occ * cm
        occ_p = occ * pm
        y_c_raw = occ_c @ self.w_lin + ((occ_c @ self.U) * (occ_c @ self.V)).sum(dim=1) + self.bias
        y_p_raw = occ_p @ self.w_lin + ((occ_p @ self.U) * (occ_p @ self.V)).sum(dim=1)
        # Cross-interaction between crystallized and plastic slots (detached cryst side!)
        y_cp_raw = ((occ_c.detach() @ self.U.detach()) * (occ_p @ self.V)).sum(dim=1)
        scale = torch.exp(self.log_scale).clamp(1.0, 25.0)
        y_c = scale * torch.tanh(y_c_raw / scale)
        y_full = scale * torch.tanh((y_c_raw + y_p_raw + y_cp_raw) / scale)
        y_peel = scale * torch.tanh((y_c_raw.detach() + y_p_raw + y_cp_raw) / scale)
        return y_full, y_c, y_peel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_full, _, _ = self.forward_split(x)
        return y_full

    @torch.no_grad()
    def crystallize_merge_and_reseed(self, x_tr: np.ndarray, y_tr: np.ndarray, dev: torch.device, seed: int = 0):
        """In-pass structural step: promote high-SNR plastic slots, merge cosine duplicates, reseed dead slots."""
        self.eval()
        # Evaluate on up to 2500 training sequences
        n_sub = min(len(x_tr), 2500)
        xb = torch.from_numpy(x_tr[:n_sub]).to(dev)
        yb = torch.from_numpy(y_tr[:n_sub]).to(dev)
        occ = self._slot_occ(xb)  # (n_sub, K)
        _, y_c, _ = self.forward_split(xb)
        resid_c = (yb - y_c).cpu().numpy()

        # 1. Promote plastic slots with strong contribution to residual
        occ_np = occ.cpu().numpy()
        w_np = self.w_lin.detach().cpu().numpy()
        r_std = float(np.std(resid_c)) + 1e-6
        for k in range(self.K):
            if self.cryst_mask[k] or not self.alive_mask[k]:
                continue
            ok = occ_np[:, k]
            if ok.std() < 1e-3:
                continue
            corr = abs(float(np.corrcoef(ok, resid_c)[0, 1]))
            contrib = abs(w_np[k]) * float(ok.std())
            if corr > 0.075 and contrib > 0.04 * r_std:
                self.cryst_mask[k] = True

        # 2. Downward compression: merge redundant crystallized slots (cosine > 0.72)
        c_idx = torch.nonzero(self.cryst_mask & self.alive_mask, as_tuple=False).squeeze(-1).tolist()
        w_f = self.filters.detach().cpu().numpy()
        for idx_i in range(len(c_idx)):
            i = c_idx[idx_i]
            if not self.alive_mask[i]:
                continue
            fi = w_f[i].ravel()
            ni = np.linalg.norm(fi) + 1e-8
            fi_rc = w_f[i, ::-1, ::-1].ravel() if (self.rc_equivariant and self.in_channels == 4) else None
            for idx_j in range(idx_i + 1, len(c_idx)):
                j = c_idx[idx_j]
                if not self.alive_mask[j]:
                    continue
                fj = w_f[j].ravel()
                nj = np.linalg.norm(fj) + 1e-8
                sim = abs(float(np.dot(fi, fj)) / (ni * nj))
                if fi_rc is not None:
                    sim = max(sim, abs(float(np.dot(fi_rc, fj)) / (ni * nj)))
                if sim > 0.72:
                    # Merge j into i (keep stronger slot, recycle j into plastic pool!)
                    if abs(w_np[j]) > abs(w_np[i]):
                        i, j = j, i
                    self.w_lin[i] = self.w_lin[i] + self.w_lin[j]
                    self.w_lin[j] = 0.0
                    self.cryst_mask[j] = False

        # 3. Prune dead crystallized slots (tiny effect -> return to plastic pool)
        for k in range(self.K):
            if self.cryst_mask[k]:
                ok_std = float(occ_np[:, k].std())
                eff_k = abs(float(self.w_lin[k].item())) * ok_std + float(
                    (self.U[k].norm() * self.V[k].norm()).item()
                ) * ok_std
                if eff_k < 0.015:
                    self.cryst_mask[k] = False
                    self.w_lin[k] = 0.0

        # 4. Recompute residual from crystallized slots only and re-seed plastic slots from unexplained data!
        _, y_c2, _ = self.forward_split(xb)
        resid_new = (yb - y_c2).cpu().numpy()
        plastic_idx = torch.nonzero(~self.cryst_mask, as_tuple=False).squeeze(-1).tolist()
        if plastic_idx:
            exist_c = self.filters[self.cryst_mask].detach().cpu().numpy() if self.cryst_mask.any() else None
            new_seeds = _extract_top_residual_windows(
                x_tr[:n_sub], resid_new, n_seeds=len(plastic_idx), width=self.width,
                rc_equivariant=self.rc_equivariant, existing_w=exist_c, seed=seed,
            )
            for s_i, k in enumerate(plastic_idx):
                self.filters[k].copy_(torch.from_numpy(new_seeds[s_i]).to(dev))
                self.thr[k] = 5.5 if self.in_channels == 4 else 1.5
                self.log_beta[k] = 0.2
                self.w_lin[k] = 0.0
                self.U[k].normal_(0.0, 0.03)
                self.V[k].normal_(0.0, 0.03)
                self.alive_mask[k] = True

    def active_stats(self, x_val: np.ndarray, dev: torch.device, thr_eff: float = 0.035) -> tuple[int, int, int]:
        self.eval()
        with torch.no_grad():
            occ = self._slot_occ(torch.from_numpy(x_val[:500]).to(dev))
            occ_std = occ.std(dim=0)
            eff_k = (self.w_lin.abs() + self.U.norm(dim=1) * self.V.norm(dim=1)) * occ_std
            eff_K = int((eff_k > thr_eff).sum().item())
        per_slot = self.in_channels * self.width + 2 + 1 + 2 * self.U.shape[1]
        tot = sum(p.numel() for p in self.parameters())
        return tot, eff_K * per_slot + 2, eff_K


def train_a2_dual_timescale_slotpeel(track: dict, epochs: int = 66, lr: float = 8e-3, seed: int = 0, device=None) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tr_x, tr_y, _ = track["train"]
    va_x, va_y, _ = track["val"]

    model = DualTimescaleSlotPeelNet(
        in_channels=track["in_channels"], n_slots=44, width=8,
        rc_equivariant=track["rc_equivariant"], priors=track.get("priors"),
    ).to(dev)
    # Initial data-driven seed for half of plastic slots right at epoch 0 (zero-overhead bootstrap)
    if track.get("priors") is None:
        init_w = _extract_top_residual_windows(
            tr_x[:2500], tr_y[:2500], n_seeds=20, width=8,
            rc_equivariant=track["rc_equivariant"], seed=seed,
        )
        with torch.no_grad():
            model.filters[:20].copy_(torch.from_numpy(init_w).to(dev))
            model.thr[:20] = 5.5 if track["in_channels"] == 4 else 1.5

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    x_tr_t = torch.from_numpy(tr_x).to(dev)
    y_tr_t = torch.from_numpy(tr_y).to(dev)
    x_va_t = torch.from_numpy(va_x).to(dev)
    y_va_t = torch.from_numpy(va_y).to(dev)

    best_va, best_state = float("inf"), None
    bs = 256
    N = len(tr_x)
    reseed_epochs = {20, 42}
    for ep in range(epochs):
        if ep in reseed_epochs:
            model.crystallize_merge_and_reseed(tr_x, tr_y, dev, seed=seed + ep)
            # Reset optimizer momentum cleanly after structural slot swap
            opt = torch.optim.AdamW(model.parameters(), lr=lr * (0.75 if ep > 30 else 1.0), weight_decay=1e-4)

        model.train()
        perm = torch.randperm(N, device=dev)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            y_full, y_c, y_peel = model.forward_split(x_tr_t[idx])
            # Stop-gradient peeling loss: plastic slots focus purely on residual y - sg(y_c),
            # while joint loss refines crystallized slots + interactions gently!
            loss = 0.6 * F.mse_loss(y_peel, y_tr_t[idx]) + 0.4 * F.mse_loss(y_full, y_tr_t[idx])
            # Sparse L1 penalty on readout weights + gentle prior anchor
            loss = loss + 0.008 * model.w_lin.abs().sum() + 0.003 * (model.U.pow(2).sum() + model.V.pow(2).sum())
            if model.prior_anchor is not None:
                loss = loss + 1.5e-3 * (model.filters[: model.n_priors] - model.prior_anchor).pow(2).sum()
            loss.backward()
            # Two-timescale plasticity: slow down crystallized slots!
            if model.cryst_mask.any():
                cm = model.cryst_mask
                if model.filters.grad is not None:
                    model.filters.grad[cm] *= 0.25
                if model.thr.grad is not None:
                    model.thr.grad[cm] *= 0.35
            opt.step()

        model.eval()
        with torch.no_grad():
            vm = float(F.mse_loss(model(x_va_t), y_va_t).item())
        if vm < best_va:
            best_va = vm
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    tot, eff, eff_K = model.active_stats(va_x, dev)
    return {
        "name": "A2_Dual_Timescale_SlotPeel",
        "predict": lambda x: _predict_torch(model, x, dev),
        "model": model,
        "model_stats": {"total_params": tot, "eff_params": eff, "eff_K": eff_K},
        "loop_stats": {"K_loop": 2, "S_outer": 1, "N_aux": 0, "wall_sec": time.perf_counter() - t0},
    }


# --------------------------------------------------------------------------- A3: Minimal-Damage Orthogonal Anchor Injection + Residual E2E

class OrthogonalAnchorInjectNet(nn.Module):
    """Minimal-damage feature injection + stop-gradient orthogonal E2E residual path.

    - Anchor path: supplied priors (or fast 1-pass variance/kmer seeds when zero-prior)
      with L1-pruned weights (kills null priors!) + L2-penalized local filter delta
      (repairs corrupted exceptions with minimal bits!).
    - Residual E2E path: compact gated CNN trained on stop-gradient residual y - sg(y_anchor),
      suppressed on positions already occupied by active anchors so it never causes flank clutter
      or steals credit from valid priors.
    """

    def __init__(self, in_channels: int, anchor_init: np.ndarray, width: int = 8, rc_equivariant: bool = True,
                 res_hidden: int = 32, rank: int = 4, is_supplied_prior: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.width = width
        self.rc_equivariant = rc_equivariant
        self.n_anc = anchor_init.shape[0]
        self.is_supplied_prior = is_supplied_prior

        self.register_buffer("anchor_base", torch.from_numpy(anchor_init))
        self.anchor_delta = nn.Parameter(torch.zeros_like(self.anchor_base))
        self.anc_thr = nn.Parameter(torch.full((self.n_anc,), 7.0 if (in_channels == 4 and is_supplied_prior) else (5.5 if in_channels == 4 else 1.5)))
        self.anc_log_beta = nn.Parameter(torch.full((self.n_anc,), 0.2))
        self.anc_w = nn.Parameter(torch.zeros(self.n_anc))
        self.anc_U = nn.Parameter(torch.randn(self.n_anc, rank) * 0.04)
        self.anc_V = nn.Parameter(torch.randn(self.n_anc, rank) * 0.04)
        self.bias = nn.Parameter(torch.zeros(1))
        self.log_scale = nn.Parameter(torch.tensor(math.log(6.0)))

        # Compact residual E2E branch (trained on stop-grad residual, zero-init output gate!)
        self.res_conv = nn.Conv1d(in_channels, res_hidden, kernel_size=width, padding=0)
        self.res_thr = nn.Parameter(torch.full((res_hidden,), 3.0 if in_channels == 4 else 1.0))
        self.res_w = nn.Parameter(torch.zeros(res_hidden))
        self.res_U = nn.Parameter(torch.randn(res_hidden, 3) * 0.03)
        self.res_V = nn.Parameter(torch.randn(res_hidden, 3) * 0.03)
        self.res_gate = nn.Parameter(torch.tensor(0.0))  # starts closed -> zero prior damage!

    def _anchor_forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w_eff = self.anchor_base + self.anchor_delta
        raw = _conv_scan(x, w_eff, self.rc_equivariant)  # (N, P, L_out)
        beta = F.softplus(self.anc_log_beta).clamp(0.4, 4.0)[None, :, None]
        site_occ = torch.sigmoid(beta * (raw - self.anc_thr[None, :, None]))
        # Mask where active anchors strongly bind (weighted by |anc_w| > 0.05)
        active_w = torch.sigmoid(10.0 * (self.anc_w.abs() - 0.05))[None, :, None]
        occ_pos = (site_occ * active_w).amax(dim=1, keepdim=True).detach()  # (N, 1, L_out)
        occ = site_occ.sum(dim=2).clamp(max=2.0)
        y_raw = occ @ self.anc_w + ((occ @ self.anc_U) * (occ @ self.anc_V)).sum(dim=1) + self.bias
        return y_raw, occ_pos

    def _residual_forward(self, x: torch.Tensor, occ_pos: torch.Tensor) -> torch.Tensor:
        raw = _conv_scan(x, self.res_conv.weight, self.rc_equivariant) + self.res_conv.bias[None, :, None]
        # Suppress E2E residual activation on sites already explained by an active anchor!
        suppress = (1.0 - 0.85 * occ_pos)
        act = torch.sigmoid(1.5 * (raw - self.res_thr[None, :, None])) * suppress
        occ = act.sum(dim=2).clamp(max=2.0)
        y_res = occ @ self.res_w + ((occ @ self.res_U) * (occ @ self.res_V)).sum(dim=1)
        return torch.tanh(self.res_gate) * y_res

    def forward_split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y_anc_raw, occ_pos = self._anchor_forward(x)
        y_res_raw = self._residual_forward(x, occ_pos)
        scale = torch.exp(self.log_scale).clamp(1.0, 25.0)
        y_anc = scale * torch.tanh(y_anc_raw / scale)
        y_orth = scale * torch.tanh((y_anc_raw.detach() + y_res_raw) / scale)
        y_full = scale * torch.tanh((y_anc_raw + y_res_raw) / scale)
        return y_full, y_anc, y_orth

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_full, _, _ = self.forward_split(x)
        return y_full

    def active_stats(self, x_val: np.ndarray, dev: torch.device, thr_eff: float = 0.025) -> tuple[int, int, int]:
        self.eval()
        with torch.no_grad():
            xb = torch.from_numpy(x_val[:500]).to(dev)
            w_eff = self.anchor_base + self.anchor_delta
            raw_a = _conv_scan(xb, w_eff, self.rc_equivariant)
            beta_a = F.softplus(self.anc_log_beta).clamp(0.4, 4.0)[None, :, None]
            occ_a = torch.sigmoid(beta_a * (raw_a - self.anc_thr[None, :, None])).sum(dim=2).clamp(max=2.0)
            eff_a = (self.anc_w.abs() + self.anc_U.norm(dim=1) * self.anc_V.norm(dim=1)) * occ_a.std(dim=0)
            anc_k = int((eff_a > thr_eff).sum().item())

            raw_r = _conv_scan(xb, self.res_conv.weight, self.rc_equivariant) + self.res_conv.bias[None, :, None]
            occ_r = torch.sigmoid(1.5 * (raw_r - self.res_thr[None, :, None])).sum(dim=2).clamp(max=2.0)
            res_scale = abs(float(torch.tanh(self.res_gate).item()))
            eff_r = (self.res_w.abs() + self.res_U.norm(dim=1) * self.res_V.norm(dim=1)) * occ_r.std(dim=0) * res_scale
            res_k = int((eff_r > thr_eff).sum().item())
            eff_K = anc_k + res_k
            per_slot = self.in_channels * self.width + 2 + 1 + 2 * 4
            tot = sum(p.numel() for p in self.parameters())
            eff = eff_K * per_slot + 3
        return tot, eff, eff_K


def train_a3_orthogonal_anchor_inject(track: dict, epochs: int = 60, lr: float = 8e-3, seed: int = 0, device=None) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tr_x, tr_y, _ = track["train"]
    va_x, va_y, _ = track["val"]

    supplied = track.get("priors")
    if supplied is not None:
        anchor_init = supplied.copy()
        is_sup = True
    else:
        # Zero-prior mode: 1-shot fast residual window bootstrap for anchors
        anchor_init = _extract_top_residual_windows(
            tr_x[:3000], tr_y[:3000], n_seeds=14, width=8,
            rc_equivariant=track["rc_equivariant"], seed=seed,
        )
        is_sup = False

    model = OrthogonalAnchorInjectNet(
        in_channels=track["in_channels"], anchor_init=anchor_init, width=8,
        rc_equivariant=track["rc_equivariant"], res_hidden=32, is_supplied_prior=is_sup,
    ).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    x_tr_t = torch.from_numpy(tr_x).to(dev)
    y_tr_t = torch.from_numpy(tr_y).to(dev)
    x_va_t = torch.from_numpy(va_x).to(dev)
    y_va_t = torch.from_numpy(va_y).to(dev)

    best_va, best_state = float("inf"), None
    bs = 256
    N = len(tr_x)
    # Single pass with clean 2-phase schedule inside: first 15 epochs fit anchor, then seed & open residual!
    for ep in range(epochs):
        if ep == 16:
            # Seed residual branch filters directly from anchor residual windows!
            model.eval()
            with torch.no_grad():
                _, y_anc, _ = model.forward_split(x_tr_t[:3000])
                resid = (y_tr_t[:3000] - y_anc).cpu().numpy()
                exist_w = (model.anchor_base + model.anchor_delta).detach().cpu().numpy()
                res_seeds = _extract_top_residual_windows(
                    tr_x[:3000], resid, n_seeds=32, width=8,
                    rc_equivariant=track["rc_equivariant"], existing_w=exist_w, seed=seed + 16,
                )
                model.res_conv.weight.copy_(torch.from_numpy(res_seeds).to(dev))
                model.res_conv.bias.zero_()
                model.res_thr.fill_(5.5 if track["in_channels"] == 4 else 1.5)
                model.res_gate.fill_(0.5)

        model.train()
        perm = torch.randperm(N, device=dev)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            y_full, y_anc, y_orth = model.forward_split(x_tr_t[idx])
            if ep < 16:
                loss = F.mse_loss(y_anc, y_tr_t[idx])
            else:
                # Orthogonal residual training protects valid anchors while residual branch hunts novel signals
                loss = 0.55 * F.mse_loss(y_orth, y_tr_t[idx]) + 0.45 * F.mse_loss(y_full, y_tr_t[idx])
            # L1 kills null priors; gentle L2 on anchor_delta lets corrupted exceptions repair cleanly
            loss = loss + 0.014 * model.anc_w.abs().sum() + 0.009 * model.res_w.abs().sum()
            loss = loss + 1.2e-3 * model.anchor_delta.pow(2).sum()
            loss = loss + 0.003 * (model.anc_U.pow(2).sum() + model.anc_V.pow(2).sum() +
                                   model.res_U.pow(2).sum() + model.res_V.pow(2).sum())
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            vm = float(F.mse_loss(model(x_va_t), y_va_t).item())
        if vm < best_va:
            best_va = vm
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    tot, eff, eff_K = model.active_stats(va_x, dev)
    return {
        "name": "A3_Orthogonal_Anchor_Inject",
        "predict": lambda x: _predict_torch(model, x, dev),
        "model": model,
        "model_stats": {"total_params": tot, "eff_params": eff, "eff_K": eff_K},
        "loop_stats": {"K_loop": 2, "S_outer": 1, "N_aux": 0, "wall_sec": time.perf_counter() - t0},
    }


# --------------------------------------------------------------------------- A4: Heavyweight Multi-Model Adversarial Self-Abstractor Loop

class ExplicitWhiteBoxBank(nn.Module):
    """Explicit sparse white-box filter bank used inside A4's outer adversarial loop."""

    def __init__(self, init_filters: np.ndarray, rc_equivariant: bool = True, rank: int = 4):
        super().__init__()
        self.rc_equivariant = rc_equivariant
        K, C, W = init_filters.shape
        self.K, self.C, self.W = K, C, W
        self.filters = nn.Parameter(torch.from_numpy(init_filters.copy()))
        self.thr = nn.Parameter(torch.full((K,), 6.0 if C == 4 else 1.5))
        self.log_beta = nn.Parameter(torch.full((K,), 0.2))
        self.w_lin = nn.Parameter(torch.zeros(K))
        self.U = nn.Parameter(torch.randn(K, rank) * 0.04)
        self.V = nn.Parameter(torch.randn(K, rank) * 0.04)
        self.bias = nn.Parameter(torch.zeros(1))
        self.log_scale = nn.Parameter(torch.tensor(math.log(6.0)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = _conv_scan(x, self.filters, self.rc_equivariant)
        beta = F.softplus(self.log_beta).clamp(0.4, 4.0)[None, :, None]
        exp_l = torch.exp((beta * (raw - self.thr[None, :, None])).clamp(max=15.0))
        occ = (exp_l / (1.0 + exp_l.sum(dim=1, keepdim=True))).sum(dim=2).clamp(max=2.0)
        y_raw = occ @ self.w_lin + ((occ @ self.U) * (occ @ self.V)).sum(dim=1) + self.bias
        scale = torch.exp(self.log_scale).clamp(1.0, 25.0)
        return scale * torch.tanh(y_raw / scale)


def _fit_whitebox(init_filters, tr_x, tr_y, va_x, va_y, rc_equivariant, epochs=45, lr=8e-3, seed=0, dev=None):
    torch.manual_seed(seed)
    m = ExplicitWhiteBoxBank(init_filters, rc_equivariant=rc_equivariant).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    x_tr_t, y_tr_t = torch.from_numpy(tr_x).to(dev), torch.from_numpy(tr_y).to(dev)
    x_va_t, y_va_t = torch.from_numpy(va_x).to(dev), torch.from_numpy(va_y).to(dev)
    best_va, best_st = float("inf"), None
    bs = 256
    N = len(tr_x)
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(N, device=dev)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            loss = F.mse_loss(m(x_tr_t[idx]), y_tr_t[idx]) + 0.01 * m.w_lin.abs().sum() + 0.003 * (m.U.pow(2).sum() + m.V.pow(2).sum())
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            vm = float(F.mse_loss(m(x_va_t), y_va_t).item())
        if vm < best_va:
            best_va, best_st = vm, copy.deepcopy(m.state_dict())
    m.load_state_dict(best_st)
    return m, best_va


def _extract_from_rbb_attributions(r_bb: nn.Module, x_tr: np.ndarray, resid: np.ndarray, n_add: int,
                                   width: int, rc_equivariant: bool, existing_w: np.ndarray, dev: torch.device, seed: int):
    """Use Residual Black-Box Hunter r_BB gradient*input attributions to extract top missing seqlets."""
    r_bb.eval()
    n_sub = min(len(x_tr), 1500)
    xb = torch.from_numpy(x_tr[:n_sub]).to(dev).requires_grad_(True)
    out = r_bb(xb)
    # Weight by signed residual alignment so we extract genuinely predictive seqlets
    r_sign = torch.from_numpy(np.sign(resid[:n_sub]).astype(np.float32)).to(dev)
    (out * r_sign).sum().backward()
    attr = (xb.grad * xb).detach().abs().sum(dim=1).cpu().numpy()  # (n_sub, L)

    # Extract peak-attribution windows from top-predicted-residual sequences
    pred_r = out.detach().cpu().numpy()
    hi_seq = np.argsort(-np.abs(pred_r))[:300]
    C = x_tr.shape[1]
    existing_norm = [ew.ravel() / (np.linalg.norm(ew.ravel()) + 1e-8) for ew in existing_w] if len(existing_w) else []
    cands = []
    for idx in hi_seq:
        a_i = attr[idx]
        scores = np.convolve(a_i, np.ones(width, dtype=np.float32), mode="valid")
        pos = int(np.argmax(scores))
        win = x_tr[idx, :, pos : pos + width]
        if C == 4:
            # Convert one-hot seqlet to sharp log-odds PWM
            w_mat = np.where(win > 0.5, 1.35, -0.45).astype(np.float32)
        else:
            w_mat = (win / (np.linalg.norm(win) + 1e-6) * 1.5).astype(np.float32)
        cf = w_mat.ravel() / (np.linalg.norm(w_mat.ravel()) + 1e-8)
        cf_rc = w_mat[::-1, ::-1].ravel() / (np.linalg.norm(w_mat.ravel()) + 1e-8) if (rc_equivariant and C == 4) else None
        dup = False
        for en in existing_norm:
            if abs(float(np.dot(cf, en))) > 0.65 or (cf_rc is not None and abs(float(np.dot(cf_rc, en))) > 0.65):
                dup = True
                break
        if not dup:
            cands.append(w_mat)
            existing_norm.append(cf)
        if len(cands) >= n_add:
            break
    # Supplement with direct data-residual enrichment if r_BB found fewer novel windows
    if len(cands) < n_add:
        extra = _extract_top_residual_windows(
            x_tr, resid, n_seeds=n_add - len(cands), width=width,
            rc_equivariant=rc_equivariant, existing_w=np.concatenate([existing_w, np.stack(cands)], axis=0) if cands and len(existing_w) else existing_w,
            seed=seed,
        )
        for e in extra:
            cands.append(e)
    return np.stack(cands[:n_add], axis=0).astype(np.float32)


def train_a4_mini_adversarial_loop(track: dict, seed: int = 0, device=None) -> dict:
    """Heavyweight multi-model adversarial self-abstractor baseline: K_loop=5, S_outer=3, N_aux=2."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tr_x, tr_y, _ = track["train"]
    va_x, va_y, _ = track["val"]
    rc = track["rc_equivariant"]
    C = track["in_channels"]

    # Aux 1: Reference black-box CNN (standard adversarial-self-abstractor audit ceiling)
    f_bb = E2ECNN(C, hidden=48, width=8, rc_equivariant=rc).to(dev)
    opt_bb = torch.optim.AdamW(f_bb.parameters(), lr=2e-3, weight_decay=1e-3)
    x_tr_t, y_tr_t = torch.from_numpy(tr_x).to(dev), torch.from_numpy(tr_y).to(dev)
    N = len(tr_x)
    for _ in range(20):
        f_bb.train()
        perm = torch.randperm(N, device=dev)
        for i in range(0, N, 256):
            idx = perm[i : i + 256]
            opt_bb.zero_grad()
            F.mse_loss(f_bb(x_tr_t[idx]), y_tr_t[idx]).backward()
            opt_bb.step()

    # Initialize white-box bank (from priors if supplied, else initial 10 top seeds)
    if track.get("priors") is not None:
        cur_filters = track["priors"].copy()
    else:
        cur_filters = _extract_top_residual_windows(tr_x, tr_y, n_seeds=10, width=8, rc_equivariant=rc, seed=seed)

    cur_model, cur_va = _fit_whitebox(cur_filters, tr_x, tr_y, va_x, va_y, rc, epochs=40, seed=seed, dev=dev)

    # 3 outer adversarial self-abstraction rounds (Aux 2: Residual Black-Box Hunter r_BB!)
    for rnd in range(1, 4):
        p_tr = _predict_torch(cur_model, tr_x, dev)
        resid_tr = tr_y - p_tr

        # Train fresh r_BB on residual y - f_white(x)
        r_bb = E2ECNN(C, hidden=48, width=8, rc_equivariant=rc).to(dev)
        opt_r = torch.optim.AdamW(r_bb.parameters(), lr=2e-3, weight_decay=1e-3)
        r_tr_t = torch.from_numpy(resid_tr).to(dev)
        for _ in range(18):
            r_bb.train()
            perm = torch.randperm(N, device=dev)
            for i in range(0, N, 256):
                idx = perm[i : i + 256]
                opt_r.zero_grad()
                F.mse_loss(r_bb(x_tr_t[idx]), r_tr_t[idx]).backward()
                opt_r.step()

        # Prune dead slots from current white-box before adding new r_BB-extracted slots
        w_cur = cur_model.filters.detach().cpu().numpy()
        keep = (cur_model.w_lin.detach().abs() > 0.04).cpu().numpy()
        if keep.sum() < 4:
            keep[:] = True
        kept_w = w_cur[keep]

        new_w = _extract_from_rbb_attributions(
            r_bb, tr_x, resid_tr, n_add=8, width=8, rc_equivariant=rc,
            existing_w=kept_w, dev=dev, seed=seed + rnd * 17,
        )
        trial_w = np.concatenate([kept_w, new_w], axis=0)
        trial_m, trial_va = _fit_whitebox(trial_w, tr_x, tr_y, va_x, va_y, rc, epochs=45, seed=seed + rnd, dev=dev)
        if trial_va < cur_va - 1e-4:
            cur_model, cur_va = trial_m, trial_va

    # Final downward prune count (apples-to-apples functional contribution across all slots!)
    cur_model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(va_x[:500]).to(dev)
        raw = _conv_scan(xb, cur_model.filters, rc)
        beta = F.softplus(cur_model.log_beta).clamp(0.4, 4.0)[None, :, None]
        exp_l = torch.exp((beta * (raw - cur_model.thr[None, :, None])).clamp(max=15.0))
        occ = (exp_l / (1.0 + exp_l.sum(dim=1, keepdim=True))).sum(dim=2).clamp(max=2.0)
        eff_k = (cur_model.w_lin.abs() + cur_model.U.norm(dim=1) * cur_model.V.norm(dim=1)) * occ.std(dim=0)
        eff_K = int((eff_k > 0.025).sum().item())
    per_slot = C * 8 + 2 + 1 + 2 * 4
    tot = sum(p.numel() for p in cur_model.parameters())
    return {
        "name": "A4_Mini_Adversarial_Loop",
        "predict": lambda x: _predict_torch(cur_model, x, dev),
        "model": cur_model,
        "model_stats": {"total_params": tot, "eff_params": eff_K * per_slot + 2, "eff_K": eff_K},
        "loop_stats": {"K_loop": 5, "S_outer": 3, "N_aux": 2, "wall_sec": time.perf_counter() - t0},
    }


# --------------------------------------------------------------------------- A5: Composed Minimal-Loop Unified Self-Abstracting Network

class UnifiedMinLoopSAN(nn.Module):
    """Meta-Round 2 Composed Minimal-Loop Self-Abstracting Network: L(loop) = (2, 1, 0).

    Compresses the heavyweight A4 adversarial loop (5 primitives, 3 outer passes, 2 aux CNNs)
    down to ONE network, ONE continuous training pass, ZERO auxiliary neural networks,
    combining ONLY the surviving orthogonal mechanisms from Meta-Round 1's failure audit:
      1. Local Lateral Boltzmann Competition (from A1): prevents filter superposition & flank clutter.
      2. Anchor + L2-penalized Local Delta Revision (from A3): minimal-damage prior injection +
         clean exception repair without destroying accurate priors.
      3. In-Pass Stop-Gradient Residual Peeling + Downward Cosine Merge (from A2/A3): peels
         dominant -> medium -> rare inside ONE continuous pass, replacing A4's r_BB CNNs.
      4. Prevalence-Normalized MDL Sparsity (new fix from Round 1 audit): penalizes
         |w_k| * rms(occ_k) so high-frequency null decoys & flank noise are killed while
         genuine low-prevalence rare motifs survive!
    """

    def __init__(
        self,
        in_channels: int,
        n_plastic: int = 32,
        width: int = 8,
        rc_equivariant: bool = True,
        priors: np.ndarray | None = None,
        rank: int = 4,
        use_competition: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.width = width
        self.rc_equivariant = rc_equivariant
        self.use_competition = use_competition
        self.n_priors = priors.shape[0] if priors is not None else 0
        self.K = self.n_priors + n_plastic

        # Base anchor buffer (non-zero for supplied priors, zero for de novo slots)
        base_buf = torch.zeros(self.K, in_channels, width)
        delta_init = torch.randn(self.K, in_channels, width) * 0.35
        thr_init = torch.full((self.K,), 5.5 if in_channels == 4 else 1.5)
        cryst_mask = torch.zeros(self.K, dtype=torch.bool)
        prior_mask = torch.zeros(self.K, dtype=torch.bool)
        if priors is not None:
            base_buf[: self.n_priors] = torch.from_numpy(priors)
            delta_init[: self.n_priors] = 0.0  # Starts at exact prior -> zero initial damage!
            thr_init[: self.n_priors] = 7.0 if in_channels == 4 else 1.5
            cryst_mask[: self.n_priors] = True
            prior_mask[: self.n_priors] = True

        self.register_buffer("base_filters", base_buf)
        self.register_buffer("cryst_mask", cryst_mask)
        self.register_buffer("prior_mask", prior_mask)
        self.register_buffer("alive_mask", torch.ones(self.K, dtype=torch.bool))

        self.delta_filters = nn.Parameter(delta_init)
        self.thr = nn.Parameter(thr_init)
        self.log_beta = nn.Parameter(torch.full((self.K,), 0.25))
        self.w_lin = nn.Parameter(torch.zeros(self.K))
        self.U = nn.Parameter(torch.randn(self.K, rank) * 0.03)
        self.V = nn.Parameter(torch.randn(self.K, rank) * 0.03)
        self.bias = nn.Parameter(torch.zeros(1))
        self.log_scale = nn.Parameter(torch.tensor(math.log(6.0)))

    def eff_filters(self) -> torch.Tensor:
        return self.base_filters + self.delta_filters

    def compute_occ(self, x: torch.Tensor) -> torch.Tensor:
        raw = _conv_scan(x, self.eff_filters(), self.rc_equivariant)  # (N, K, L_out)
        beta = F.softplus(self.log_beta).clamp(0.4, 4.0)[None, :, None]
        logits = beta * (raw - self.thr[None, :, None])
        alive = self.alive_mask.float()[None, :, None]
        if self.use_competition:
            exp_l = torch.exp(logits.clamp(max=15.0)) * alive
            site_occ = exp_l / (1.0 + exp_l.sum(dim=1, keepdim=True))
        else:
            site_occ = torch.sigmoid(logits) * alive
        return site_occ.sum(dim=2).clamp(max=2.0)

    def forward_split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        occ = self.compute_occ(x)
        cm = (self.cryst_mask & self.alive_mask).float()[None, :]
        pm = ((~self.cryst_mask) & self.alive_mask).float()[None, :]
        occ_c = occ * cm
        occ_p = occ * pm

        y_c_raw = occ_c @ self.w_lin + ((occ_c @ self.U) * (occ_c @ self.V)).sum(dim=1) + self.bias
        y_p_raw = occ_p @ self.w_lin + ((occ_p @ self.U) * (occ_p @ self.V)).sum(dim=1)
        # Cross-interactions between crystallized and plastic slots (stop-grad on cryst side!)
        y_cp_raw = ((occ_c.detach() @ self.U.detach()) * (occ_p @ self.V)).sum(dim=1)
        y_pc_raw = ((occ_p @ self.U) * (occ_c.detach() @ self.V.detach())).sum(dim=1)

        scale = torch.exp(self.log_scale).clamp(1.0, 25.0)
        y_c = scale * torch.tanh(y_c_raw / scale)
        y_peel = scale * torch.tanh((y_c_raw.detach() + y_p_raw + 0.5 * (y_cp_raw + y_pc_raw)) / scale)
        y_full = scale * torch.tanh((y_c_raw + y_p_raw + 0.5 * (y_cp_raw + y_pc_raw)) / scale)
        return y_full, y_c, y_peel, occ

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_full, _, _, _ = self.forward_split(x)
        return y_full

    def mdl_penalty(self, occ: torch.Tensor, use_prev_norm: bool = True) -> torch.Tensor:
        """Prevalence-normalized MDL sparsity: kills null decoys & flank noise, preserves rare spikes."""
        if use_prev_norm:
            # RMS occupancy scales as sqrt(prevalence): normalizing by rms^0.65 penalizes
            # abundant null/decoy noise hard while giving rare features fair survival!
            rms = torch.sqrt(occ.detach().pow(2).mean(dim=0) + 1e-4)
            w_pen = (self.w_lin.abs() * rms.pow(0.65)).sum() * 0.018
            uv_pen = ((self.U.pow(2).sum(dim=1) + self.V.pow(2).sum(dim=1)) * rms.pow(0.5)).sum() * 0.008
        else:
            w_pen = self.w_lin.abs().sum() * 0.012
            uv_pen = (self.U.pow(2).sum() + self.V.pow(2).sum()) * 0.004
        # Gentle L2 on prior deltas so accurate priors stay exact while corrupted exceptions can shift
        prior_pen = 0.0
        if self.prior_mask.any():
            prior_pen = 1.2e-3 * self.delta_filters[self.prior_mask].pow(2).sum()
        return w_pen + uv_pen + prior_pen

    @torch.no_grad()
    def peel_merge_and_reseed(
        self,
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        dev: torch.device,
        do_merge: bool = True,
        do_reseed: bool = True,
        seed: int = 0,
    ):
        """In-pass structural compression & residual birth (0 aux networks!)."""
        self.eval()
        n_sub = min(len(x_tr), 3500)
        xb = torch.from_numpy(x_tr[:n_sub]).to(dev)
        yb = torch.from_numpy(y_tr[:n_sub]).to(dev)
        _, y_c, _, occ = self.forward_split(xb)
        resid_c = (yb - y_c).cpu().numpy()
        occ_np = occ.cpu().numpy()
        w_np = self.w_lin.detach().cpu().numpy()
        uv_np = (self.U.detach().norm(dim=1) * self.V.detach().norm(dim=1)).cpu().numpy()

        # 1. Promote plastic slots with genuine prevalence-aware SNR on the residual!
        # Using t-stat = |corr| * sqrt(n_active) or strong conditional residual shift on active sequences
        for k in range(self.K):
            if self.cryst_mask[k] or not self.alive_mask[k]:
                continue
            ok = occ_np[:, k]
            active_m = ok > 0.25
            n_act = int(active_m.sum())
            if n_act < 10:
                continue
            # Conditional residual shift when this slot fires (detects RARE motifs even at 2% prevalence!)
            mean_act = float(np.mean(resid_c[active_m]))
            mean_inact = float(np.mean(resid_c[~active_m])) if (~active_m).any() else 0.0
            se = float(np.std(resid_c[active_m]) / math.sqrt(n_act) + 1e-4)
            z_cond = abs(mean_act - mean_inact) / se
            eff_w = abs(w_np[k]) + uv_np[k]
            if z_cond > 3.2 and eff_w > 0.12:
                self.cryst_mask[k] = True

        # 2. Downward compression: merge cosine-redundant crystallized slots (sim > 0.72)
        if do_merge:
            w_f = self.eff_filters().detach().cpu().numpy()
            c_idx = torch.nonzero(self.cryst_mask & self.alive_mask, as_tuple=False).squeeze(-1).tolist()
            for ii in range(len(c_idx)):
                i = c_idx[ii]
                if not self.cryst_mask[i]:
                    continue
                fi = w_f[i].ravel()
                ni = np.linalg.norm(fi) + 1e-8
                fi_rc = w_f[i, ::-1, ::-1].ravel() if (self.rc_equivariant and self.in_channels == 4) else None
                for jj in range(ii + 1, len(c_idx)):
                    j = c_idx[jj]
                    if not self.cryst_mask[j]:
                        continue
                    fj = w_f[j].ravel()
                    nj = np.linalg.norm(fj) + 1e-8
                    sim = abs(float(np.dot(fi, fj)) / (ni * nj))
                    if fi_rc is not None:
                        sim = max(sim, abs(float(np.dot(fi_rc, fj)) / (ni * nj)))
                    if sim > 0.72:
                        # Keep stronger slot (or prior slot), absorb linear weight, recycle weaker slot
                        if abs(w_np[j]) > abs(w_np[i]) and not self.prior_mask[i]:
                            i, j = j, i
                        self.w_lin[i] = self.w_lin[i] + self.w_lin[j]
                        self.w_lin[j] = 0.0
                        self.U[j].zero_()
                        self.V[j].zero_()
                        self.cryst_mask[j] = False
                        if self.prior_mask[j]:
                            self.alive_mask[j] = False  # Permanently prune redundant/null prior

        # 3. Prune dead/null crystallized slots (including null priors!)
        for k in range(self.K):
            if not self.cryst_mask[k]:
                continue
            ok_std = float(occ_np[:, k].std())
            eff_k = (abs(float(self.w_lin[k].item())) + float((self.U[k].norm() * self.V[k].norm()).item())) * ok_std
            if eff_k < 0.02:
                self.w_lin[k] = 0.0
                self.U[k].zero_()
                self.V[k].zero_()
                self.cryst_mask[k] = False
                if self.prior_mask[k]:
                    # Keep null prior muted (not recycled into a random motif slot unless needed)
                    self.alive_mask[k] = False

        # 4. Recompute residual from surviving crystallized slots and re-seed plastic pool directly!
        if do_reseed:
            _, y_c2, _, _ = self.forward_split(xb)
            resid_new = (yb - y_c2).cpu().numpy()
            plastic_idx = torch.nonzero((~self.cryst_mask) & (~self.prior_mask), as_tuple=False).squeeze(-1).tolist()
            if plastic_idx:
                exist_c = self.eff_filters()[self.cryst_mask & self.alive_mask].detach().cpu().numpy() if (self.cryst_mask & self.alive_mask).any() else None
                new_seeds = _extract_top_residual_windows(
                    x_tr[:n_sub], resid_new, n_seeds=len(plastic_idx), width=self.width,
                    rc_equivariant=self.rc_equivariant, existing_w=exist_c, seed=seed,
                )
                for s_i, k in enumerate(plastic_idx):
                    self.base_filters[k].zero_()
                    self.delta_filters[k].copy_(torch.from_numpy(new_seeds[s_i]).to(dev))
                    self.thr[k] = 5.5 if self.in_channels == 4 else 1.5
                    self.log_beta[k] = 0.25
                    self.w_lin[k] = 0.0
                    self.U[k].normal_(0.0, 0.025)
                    self.V[k].normal_(0.0, 0.025)
                    self.alive_mask[k] = True

    def active_stats(self, x_val: np.ndarray, dev: torch.device, thr_eff: float = 0.025) -> tuple[int, int, int]:
        self.eval()
        with torch.no_grad():
            occ = self.compute_occ(torch.from_numpy(x_val[:500]).to(dev))
            occ_std = occ.std(dim=0)
            eff_k = (self.w_lin.abs() + self.U.norm(dim=1) * self.V.norm(dim=1)) * occ_std * self.alive_mask.float()
            eff_K = int((eff_k > thr_eff).sum().item())
        per_slot = self.in_channels * self.width + 2 + 1 + 2 * self.U.shape[1]
        tot = sum(p.numel() for p in self.parameters())
        return tot, eff_K * per_slot + 2, eff_K


def train_a5_unified_minloop(
    track: dict,
    epochs: int = 66,
    lr: float = 9e-3,
    n_peels: int = 2,
    use_competition: bool = True,
    do_merge: bool = True,
    use_prev_norm: bool = True,
    name: str = "A5_Unified_MinLoop_SAN",
    seed: int = 0,
    device=None,
) -> dict:
    """Train A5_Unified_MinLoop_SAN (or an ablation variant for Loop-Compression study)."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tr_x, tr_y, _ = track["train"]
    va_x, va_y, _ = track["val"]
    supplied = track.get("priors")

    model = UnifiedMinLoopSAN(
        in_channels=track["in_channels"], n_plastic=32, width=8,
        rc_equivariant=track["rc_equivariant"], priors=supplied,
        use_competition=use_competition,
    ).to(dev)

    # Zero-overhead initial seed on plastic pool when zero-prior
    if supplied is None:
        init_w = _extract_top_residual_windows(
            tr_x[:3500], tr_y[:3500], n_seeds=20, width=8,
            rc_equivariant=track["rc_equivariant"], seed=seed,
        )
        with torch.no_grad():
            model.delta_filters[:20].copy_(torch.from_numpy(init_w).to(dev))
            model.thr[:20] = 5.5 if track["in_channels"] == 4 else 1.5

    # Determine peel epochs inside ONE continuous pass
    if n_peels == 0:
        peel_epochs = set()
    elif n_peels == 1:
        peel_epochs = {20}
    else:
        peel_epochs = {16, 36}

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    x_tr_t = torch.from_numpy(tr_x).to(dev)
    y_tr_t = torch.from_numpy(tr_y).to(dev)
    x_va_t = torch.from_numpy(va_x).to(dev)
    y_va_t = torch.from_numpy(va_y).to(dev)

    best_va, best_state = float("inf"), None
    bs = 256
    N = len(tr_x)
    first_peel_ep = min(peel_epochs) if peel_epochs else -1
    for ep in range(epochs):
        if ep in peel_epochs:
            model.peel_merge_and_reseed(
                tr_x, tr_y, dev, do_merge=do_merge, do_reseed=True, seed=seed + ep * 7,
            )
            opt = torch.optim.AdamW(model.parameters(), lr=lr * (0.75 if ep >= 30 else 0.9), weight_decay=1e-4)

        model.train()
        mdl_scale = min(1.0, (ep + 1) / 10.0)
        perm = torch.randperm(N, device=dev)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            y_full, y_c, y_peel, occ = model.forward_split(x_tr_t[idx])
            if supplied is not None and ep < first_peel_ep:
                # Phase 0 with priors: calibrate anchors & repair exceptions first before opening residual slots
                loss = F.mse_loss(y_c, y_tr_t[idx])
            elif model.cryst_mask.any():
                loss = 0.60 * F.mse_loss(y_peel, y_tr_t[idx]) + 0.40 * F.mse_loss(y_full, y_tr_t[idx])
            else:
                loss = F.mse_loss(y_full, y_tr_t[idx])
            loss = loss + mdl_scale * model.mdl_penalty(occ, use_prev_norm=use_prev_norm)
            loss.backward()
            # Two-timescale protection on crystallized slots
            if model.cryst_mask.any() and model.delta_filters.grad is not None:
                cm = model.cryst_mask
                model.delta_filters.grad[cm] *= 0.30
                if model.thr.grad is not None:
                    model.thr.grad[cm] *= 0.35
            opt.step()

        model.eval()
        with torch.no_grad():
            vm = float(F.mse_loss(model(x_va_t), y_va_t).item())
        if vm < best_va:
            best_va = vm
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    tot, eff, eff_K = model.active_stats(va_x, dev)
    k_loop = (1 if use_competition else 0) + (1 if n_peels > 0 else 0)
    return {
        "name": name,
        "predict": lambda x: _predict_torch(model, x, dev),
        "model": model,
        "model_stats": {"total_params": tot, "eff_params": eff, "eff_K": eff_K},
        "loop_stats": {"K_loop": max(k_loop, 1), "S_outer": 1, "N_aux": 0, "wall_sec": time.perf_counter() - t0},
    }


# --------------------------------------------------------------------------- A6: Append-Only Residual Birth + Minimal-Loop Hybrid (Meta-Round 3)

class AppendPeelSAN(nn.Module):
    """Meta-Round 3 Minimal-Loop Self-Abstracting Network: L(loop) = (2, 1, 0), N_aux = 0.

    Fixes ALL three failure modes exposed in Meta-Round 2 & M3:
      1. Append-Only / Dead-Slot-Only Residual Birth: NEVER wipes live converging plastic slots!
         Starts with a small active bank (priors or initial seeds), and at peel checkpoints opens
         NEW dormant slots seeded directly from unexplained residual windows while freezing/protecting
         already-converged slots (matching A4's multi-stage rare recovery in ONE pass, 0 aux CNNs).
      2. Local Lateral Boltzmann Competition (proved +0.15 R2 in Round 2 ablation) + downward
         cosine merge of duplicate filters (sim > 0.72) + mild uniform L1 (simpler & better than
         falsified prevalence-norm L1!).
      3. Optional MDL-Gated Smooth/Multi-Scale Residual Branch (use_e2e_residual=True):
         Tiny (~1.2k param) stop-gradient orthogonal residual CNN that stays near-zero when sharp
         motifs suffice (M1/M2) and captures broad poly-AT/GC/spacing effects on real DNA (M3).
    """

    def __init__(
        self,
        in_channels: int,
        max_slots: int = 44,
        width: int = 8,
        rc_equivariant: bool = True,
        priors: np.ndarray | None = None,
        rank: int = 4,
        use_e2e_residual: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.width = width
        self.rc_equivariant = rc_equivariant
        self.use_e2e_residual = use_e2e_residual
        self.n_priors = priors.shape[0] if priors is not None else 0
        self.K = max(max_slots, self.n_priors + 28)

        base_buf = torch.zeros(self.K, in_channels, width)
        delta_init = torch.randn(self.K, in_channels, width) * 0.3
        thr_init = torch.full((self.K,), 5.5 if in_channels == 4 else 1.2)
        alive_mask = torch.zeros(self.K, dtype=torch.bool)
        cryst_mask = torch.zeros(self.K, dtype=torch.bool)
        prior_mask = torch.zeros(self.K, dtype=torch.bool)

        if priors is not None:
            base_buf[: self.n_priors] = torch.from_numpy(priors)
            delta_init[: self.n_priors] = 0.0
            thr_init[: self.n_priors] = 7.0 if in_channels == 4 else 1.2
            alive_mask[: self.n_priors] = True
            cryst_mask[: self.n_priors] = True
            prior_mask[: self.n_priors] = True

        self.register_buffer("base_filters", base_buf)
        self.register_buffer("alive_mask", alive_mask)
        self.register_buffer("cryst_mask", cryst_mask)
        self.register_buffer("prior_mask", prior_mask)

        self.delta_filters = nn.Parameter(delta_init)
        self.thr = nn.Parameter(thr_init)
        self.log_beta = nn.Parameter(torch.full((self.K,), 0.25))
        self.w_lin = nn.Parameter(torch.zeros(self.K))
        self.U = nn.Parameter(torch.randn(self.K, rank) * 0.03)
        self.V = nn.Parameter(torch.randn(self.K, rank) * 0.03)
        self.bias = nn.Parameter(torch.zeros(1))
        self.log_scale = nn.Parameter(torch.tensor(math.log(6.0)))

        # Optional compact MDL-gated smooth/multi-scale E2E residual branch (~1.2k params)
        if use_e2e_residual:
            h_res = 16
            self.res_c1 = nn.Conv1d(in_channels, h_res, kernel_size=5, padding=2)
            self.res_c2 = nn.Conv1d(h_res, h_res, kernel_size=5, padding=4, dilation=2)
            self.res_head = nn.Linear(h_res * 2, 1)
            self.res_gate = nn.Parameter(torch.tensor(0.0))  # MDL-penalized gate; opens only if residual exists!

    def eff_filters(self) -> torch.Tensor:
        return self.base_filters + self.delta_filters

    def compute_occ(self, x: torch.Tensor) -> torch.Tensor:
        raw = _conv_scan(x, self.eff_filters(), self.rc_equivariant)
        beta = F.softplus(self.log_beta).clamp(0.4, 4.0)[None, :, None]
        logits = beta * (raw - self.thr[None, :, None])
        alive = self.alive_mask.float()[None, :, None]
        exp_l = torch.exp(logits.clamp(max=15.0)) * alive
        site_occ = exp_l / (1.0 + exp_l.sum(dim=1, keepdim=True))
        return site_occ.sum(dim=2).clamp(max=2.0)

    def _e2e_residual_branch(self, x: torch.Tensor) -> torch.Tensor:
        def _enc(z):
            h = F.gelu(self.res_c1(z))
            h = h + F.gelu(self.res_c2(h))
            return torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)

        f = _enc(x)
        if self.rc_equivariant and x.shape[1] == 4:
            f = 0.5 * (f + _enc(_rc_tensor(x)))
        return torch.tanh(self.res_gate) * self.res_head(f).squeeze(-1)

    def forward_split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        occ = self.compute_occ(x)
        am = self.alive_mask.float()[None, :]
        cm = (self.cryst_mask & self.alive_mask).float()[None, :]
        nm = ((~self.cryst_mask) & self.alive_mask).float()[None, :]

        occ_c = occ * cm
        occ_n = occ * nm
        occ_a = occ * am
        y_c_raw = occ_c @ self.w_lin + ((occ_c @ self.U) * (occ_c @ self.V)).sum(dim=1) + self.bias
        y_n_raw = occ_n @ self.w_lin + ((occ_n @ self.U) * (occ_n @ self.V)).sum(dim=1)
        y_cn_raw = ((occ_c.detach() @ self.U.detach()) * (occ_n @ self.V)).sum(dim=1)
        y_white_raw = occ_a @ self.w_lin + ((occ_a @ self.U) * (occ_a @ self.V)).sum(dim=1) + self.bias

        scale = torch.exp(self.log_scale).clamp(1.0, 25.0)
        y_white = scale * torch.tanh(y_white_raw / scale)
        y_peel = scale * torch.tanh((y_c_raw.detach() + y_n_raw + y_cn_raw) / scale)
        if self.use_e2e_residual:
            y_res = self._e2e_residual_branch(x)
            y_full = y_white + y_res
            y_orth = y_white.detach() + y_res
            return y_full, y_white, y_peel if nm.sum() > 0 else y_orth
        return y_white, y_white, y_peel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_full, _, _ = self.forward_split(x)
        return y_full

    @torch.no_grad()
    def append_residual_slots_and_merge(
        self,
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        n_add: int,
        dev: torch.device,
        seed: int = 0,
    ):
        """Append-only residual birth into dormant slots + downward cosine merge of duplicates.

        NEVER overwrites live converging slots!
        """
        self.eval()
        n_sub = min(len(x_tr), 3500)
        xb = torch.from_numpy(x_tr[:n_sub]).to(dev)
        yb = torch.from_numpy(y_tr[:n_sub]).to(dev)
        occ = self.compute_occ(xb)
        occ_std = occ.std(dim=0).cpu().numpy()
        w_np = self.w_lin.detach().cpu().numpy()
        uv_np = (self.U.detach().norm(dim=1) * self.V.detach().norm(dim=1)).cpu().numpy()

        # 1. Crystallize currently active slots (protecting them from being overwritten) & prune truly dead ones
        alive_idx = torch.nonzero(self.alive_mask, as_tuple=False).squeeze(-1).tolist()
        for k in alive_idx:
            eff_k = (abs(w_np[k]) + uv_np[k]) * float(occ_std[k])
            if eff_k < 0.012:
                # Truly dead slot (e.g. null prior or failed seed) -> deactivate cleanly!
                self.alive_mask[k] = False
                self.cryst_mask[k] = False
                self.w_lin[k] = 0.0
                self.U[k].zero_()
                self.V[k].zero_()
            else:
                self.cryst_mask[k] = True

        # 2. Downward compression: merge duplicate alive slots (cosine > 0.72)
        w_f = self.eff_filters().detach().cpu().numpy()
        alive_idx = torch.nonzero(self.alive_mask, as_tuple=False).squeeze(-1).tolist()
        for ii in range(len(alive_idx)):
            i = alive_idx[ii]
            if not self.alive_mask[i]:
                continue
            fi = w_f[i].ravel()
            ni = np.linalg.norm(fi) + 1e-8
            fi_rc = w_f[i, ::-1, ::-1].ravel() if (self.rc_equivariant and self.in_channels == 4) else None
            for jj in range(ii + 1, len(alive_idx)):
                j = alive_idx[jj]
                if not self.alive_mask[j]:
                    continue
                fj = w_f[j].ravel()
                nj = np.linalg.norm(fj) + 1e-8
                sim = abs(float(np.dot(fi, fj)) / (ni * nj))
                if fi_rc is not None:
                    sim = max(sim, abs(float(np.dot(fi_rc, fj)) / (ni * nj)))
                if sim > 0.72:
                    if abs(w_np[j]) > abs(w_np[i]) and not self.prior_mask[i]:
                        i, j = j, i
                    self.w_lin[i] = self.w_lin[i] + self.w_lin[j]
                    self.w_lin[j] = 0.0
                    self.U[j].zero_()
                    self.V[j].zero_()
                    self.alive_mask[j] = False
                    self.cryst_mask[j] = False

        # 3. Compute exact current residual from surviving white-box slots & birth into DORMANT slots!
        _, y_white, _ = self.forward_split(xb)
        resid = (yb - y_white).cpu().numpy()
        dormant = torch.nonzero((~self.alive_mask) & (~self.prior_mask), as_tuple=False).squeeze(-1).tolist()
        k_birth = min(n_add, len(dormant))
        if k_birth > 0:
            exist_w = self.eff_filters()[self.alive_mask].detach().cpu().numpy() if self.alive_mask.any() else None
            new_seeds = _extract_top_residual_windows(
                x_tr[:n_sub], resid, n_seeds=k_birth, width=self.width,
                rc_equivariant=self.rc_equivariant, existing_w=exist_w, seed=seed,
            )
            for s_i in range(k_birth):
                k = dormant[s_i]
                self.base_filters[k].zero_()
                self.delta_filters[k].copy_(torch.from_numpy(new_seeds[s_i]).to(dev))
                self.thr[k] = 5.5 if self.in_channels == 4 else 1.2
                self.log_beta[k] = 0.25
                self.w_lin[k] = 0.0
                self.U[k].normal_(0.0, 0.025)
                self.V[k].normal_(0.0, 0.025)
                self.alive_mask[k] = True
                self.cryst_mask[k] = False  # Plastic!

    def active_stats(self, x_val: np.ndarray, dev: torch.device, thr_eff: float = 0.025) -> tuple[int, int, int]:
        self.eval()
        with torch.no_grad():
            occ = self.compute_occ(torch.from_numpy(x_val[:500]).to(dev))
            occ_std = occ.std(dim=0)
            eff_k = (self.w_lin.abs() + self.U.norm(dim=1) * self.V.norm(dim=1)) * occ_std * self.alive_mask.float()
            eff_K = int((eff_k > thr_eff).sum().item())
            per_slot = self.in_channels * self.width + 2 + 1 + 2 * self.U.shape[1]
            eff_params = eff_K * per_slot + 2
            if self.use_e2e_residual and abs(float(torch.tanh(self.res_gate).item())) > 0.03:
                for p in list(self.res_c1.parameters()) + list(self.res_c2.parameters()) + list(self.res_head.parameters()):
                    eff_params += int((p.detach().abs() > 2e-2).sum().item())
            tot = sum(p.numel() for p in self.parameters())
        return tot, eff_params, eff_K


def train_a6_append_peel(
    track: dict,
    epochs: int = 72,
    lr: float = 9e-3,
    use_e2e_residual: bool = False,
    name: str = "A6_AppendPeel_WhiteBox",
    seed: int = 0,
    device=None,
) -> dict:
    """Train A6_AppendPeel_SAN: append-only residual birth + local Boltzmann competition in ONE pass."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tr_x, tr_y, _ = track["train"]
    va_x, va_y, _ = track["val"]
    supplied = track.get("priors")

    model = AppendPeelSAN(
        in_channels=track["in_channels"], max_slots=44, width=8,
        rc_equivariant=track["rc_equivariant"], priors=supplied,
        use_e2e_residual=use_e2e_residual,
    ).to(dev)

    # Zero-prior bootstrap: birth first 12 active slots directly from data at epoch 0
    if supplied is None:
        model.append_residual_slots_and_merge(tr_x, tr_y, n_add=12, dev=dev, seed=seed)

    # Append-only residual birth schedule inside ONE continuous training pass (0 aux CNNs!)
    birth_schedule = {18: 10, 38: 10} if supplied is None else {18: 12, 38: 8}

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    x_tr_t = torch.from_numpy(tr_x).to(dev)
    y_tr_t = torch.from_numpy(tr_y).to(dev)
    x_va_t = torch.from_numpy(va_x).to(dev)
    y_va_t = torch.from_numpy(va_y).to(dev)

    best_va, best_state = float("inf"), None
    bs = 256
    N = len(tr_x)
    for ep in range(epochs):
        if ep in birth_schedule:
            model.append_residual_slots_and_merge(tr_x, tr_y, n_add=birth_schedule[ep], dev=dev, seed=seed + ep * 11)
            opt = torch.optim.AdamW(model.parameters(), lr=lr * (0.75 if ep >= 35 else 0.9), weight_decay=1e-4)

        model.train()
        perm = torch.randperm(N, device=dev)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            y_full, y_white, y_peel = model.forward_split(x_tr_t[idx])
            if use_e2e_residual and ep < 42:
                # First exhaust sharp white-box motifs completely before opening smooth E2E residual!
                loss = 0.55 * F.mse_loss(y_peel, y_tr_t[idx]) + 0.45 * F.mse_loss(y_white, y_tr_t[idx])
            elif use_e2e_residual:
                # Joint white-box + stop-grad orthogonal smooth E2E residual
                loss = 0.50 * F.mse_loss(y_full, y_tr_t[idx]) + 0.35 * F.mse_loss(y_white, y_tr_t[idx]) + 0.15 * F.mse_loss(
                    y_white.detach() + model._e2e_residual_branch(x_tr_t[idx]), y_tr_t[idx]
                )
            elif model.cryst_mask.any() and ((~model.cryst_mask) & model.alive_mask).any():
                loss = 0.55 * F.mse_loss(y_peel, y_tr_t[idx]) + 0.45 * F.mse_loss(y_white, y_tr_t[idx])
            else:
                loss = F.mse_loss(y_white, y_tr_t[idx])

            # Mild uniform L1 + gentle prior delta anchor + MDL gate penalty on E2E residual
            loss = loss + 0.008 * model.w_lin.abs().sum() + 0.0025 * (model.U.pow(2).sum() + model.V.pow(2).sum())
            if model.prior_mask.any():
                loss = loss + 1.2e-3 * model.delta_filters[model.prior_mask].pow(2).sum()
            if use_e2e_residual:
                loss = loss + 0.03 * torch.tanh(model.res_gate).abs()
            loss.backward()

            # Protect crystallized slots with slower learning rate (two-timescale stability!)
            if model.cryst_mask.any() and model.delta_filters.grad is not None:
                cm = model.cryst_mask
                model.delta_filters.grad[cm] *= 0.35
                if model.thr.grad is not None:
                    model.thr.grad[cm] *= 0.40
            opt.step()

        model.eval()
        with torch.no_grad():
            vm = float(F.mse_loss(model(x_va_t), y_va_t).item())
        if vm < best_va:
            best_va = vm
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    tot, eff, eff_K = model.active_stats(va_x, dev)
    return {
        "name": name,
        "predict": lambda x: _predict_torch(model, x, dev),
        "model": model,
        "model_stats": {"total_params": tot, "eff_params": eff, "eff_K": eff_K},
        "loop_stats": {"K_loop": 2 if not use_e2e_residual else 3, "S_outer": 1, "N_aux": 0, "wall_sec": time.perf_counter() - t0},
    }
