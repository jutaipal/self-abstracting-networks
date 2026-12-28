"""MinLoopSAN Candidate Solver (`tier="minloop_san"`) for `adversarial_self_abstractor`.

Integrates the minimal-loop single-pass self-abstracting network (`A8_FQW_Routed_SAN`
from branch `meta-self-abstractor`) as a first-class candidate solver competing on
`proposer_router.py`'s shared reversible prequential MDL gate:
  1. Blind Cycle-0 geometry routing (reusing `profile_blackbox_geometry`, zero domain hints):
     decouples motif strand symmetry (`flip_inv >= 0.55`) from directional/aligned positional
     structure (`flip_inv < 0.88 and shift_equiv < 0.65`).
  2. Multi-scale local lateral Boltzmann competition (`W in {1, 3, 8}`), non-destructive
     balanced +/- 1-mismatch degenerate residual peeling (0 extra CNNs during training),
     hierarchical universal + low-rank positional field, optional local context-gated
     bilinear modulation, and optional FQW Hessian-localized sparse 2D pairwise couplings.
  3. **Built-in reversible MDL module gate (M6 fix):** optional higher-capacity modules
     (`ctx_bilinear`, `hessian_pairs`) are kept ONLY if they strictly improve held-out
     validation prequential MDL over the leaner base, preventing small-N cross-domain
     overfitting.

All components are established prior art (no novelty claims).
"""
from __future__ import annotations

import copy
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .abstraction_discovery import profile_blackbox_geometry


def _rc_filter(w: torch.Tensor) -> torch.Tensor:
    return torch.flip(w, dims=[1, 2])


def _conv_scan(x: torch.Tensor, weight: torch.Tensor, rc_equivariant: bool) -> torch.Tensor:
    fwd = F.conv1d(x, weight)
    if rc_equivariant and x.shape[1] == 4:
        rev = F.conv1d(x, _rc_filter(weight))
        return torch.maximum(fwd, rev)
    return fwd


def _extract_degenerate_residual_seeds(
    x_np: np.ndarray,
    resid: np.ndarray,
    n_seeds: int,
    width: int = 8,
    rc_equivariant: bool = True,
    existing_w: np.ndarray | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Balanced +/- 1-mismatch aligned degenerate residual seeder (0 auxiliary CNNs)."""
    rng = np.random.default_rng(seed)
    N, C, L = x_np.shape
    kw = min(width, L)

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
    if C == 4 and kw >= 4 and kw <= 8 and L >= kw:
        codes = x_np.argmax(axis=1)
        powers = 4 ** np.arange(kw - 1, -1, -1, dtype=np.int64)
        win_codes = np.lib.stride_tricks.sliding_window_view(codes, kw, axis=1)
        fwd_h = (win_codes * powers).sum(axis=-1)
        if rc_equivariant:
            rc_win = 3 - win_codes[:, :, ::-1]
            hashes = np.minimum(fwd_h, (rc_win * powers).sum(axis=-1))
        else:
            hashes = fwd_h

        n_bins = 4 ** kw
        flat_h = hashes.ravel()
        w_r = np.repeat(resid, hashes.shape[1])
        cnt = np.bincount(flat_h, minlength=n_bins).astype(np.float64)
        sum_r = np.bincount(flat_h, weights=w_r, minlength=n_bins).astype(np.float64)
        mean_r = sum_r / np.maximum(cnt, 1.0)
        signed_score = np.where(cnt >= 6, mean_r * (np.minimum(cnt, 400.0) ** 0.42), 0.0)

        top_pos = np.argsort(-signed_score)[: n_seeds * 10]
        top_neg = np.argsort(signed_score)[: n_seeds * 10]
        interleaved = []
        for a, b in zip(top_pos, top_neg):
            if signed_score[a] > 0:
                interleaved.append((int(a), +1.0))
            if signed_score[b] < 0:
                interleaved.append((int(b), -1.0))

        pos_seq_idx = np.flatnonzero(resid > np.quantile(resid, 0.55))
        neg_seq_idx = np.flatnonzero(resid < np.quantile(resid, 0.45))

        for h, sign_dir in interleaved:
            if len(seeds) >= n_seeds:
                break
            digs = []
            tmp = h
            for _ in range(kw):
                digs.append(tmp % 4)
                tmp //= 4
            digs = np.array(digs[::-1], dtype=np.int64)
            if len(set(digs.tolist())) <= 2:
                continue

            sub_idx = pos_seq_idx if sign_dir > 0 else neg_seq_idx
            if len(sub_idx) == 0:
                continue
            sub_w = win_codes[sub_idx]
            sub_r = np.abs(resid[sub_idx])
            mm_fwd = (sub_w != digs[None, None, :]).sum(axis=-1)
            hit_s, hit_p = np.where(mm_fwd <= 1)

            pwm_counts = np.full((4, kw), 0.5, dtype=np.float64)
            if len(hit_s) > 0:
                hw = sub_w[hit_s, hit_p]
                hw_wt = sub_r[hit_s]
                for j in range(kw):
                    pwm_counts[:, j] += np.bincount(hw[:, j], weights=hw_wt, minlength=4)
            if rc_equivariant:
                digs_rc = 3 - digs[::-1]
                mm_rc = (sub_w != digs_rc[None, None, :]).sum(axis=-1)
                hs2, hp2 = np.where(mm_rc <= 1)
                if len(hs2) > 0:
                    hw2 = 3 - sub_w[hs2, hp2][:, ::-1]
                    hw2_wt = sub_r[hs2]
                    for j in range(kw):
                        pwm_counts[:, j] += np.bincount(hw2[:, j], weights=hw2_wt, minlength=4)

            probs = pwm_counts / pwm_counts.sum(axis=0, keepdims=True)
            w_mat = np.clip(np.log2(np.maximum(probs, 0.02) / 0.25), -1.6, 1.9).astype(np.float32)
            if not _is_dup(w_mat, thr=0.65):
                seeds.append(w_mat)
                existing_norm.append(w_mat.ravel() / (np.linalg.norm(w_mat.ravel()) + 1e-8))
    elif L >= kw:
        r_c = resid - float(np.mean(resid))
        cov = np.tensordot(r_c, x_np, axes=([0], [0])) / max(N, 1)
        pos_e = np.sum(cov ** 2, axis=0)
        win_e = np.convolve(pos_e, np.ones(kw, dtype=np.float64), mode="valid")
        for pos in np.argsort(-win_e):
            if len(seeds) >= n_seeds:
                break
            w_mat = cov[:, pos : pos + kw].astype(np.float32)
            nrm = np.linalg.norm(w_mat)
            if nrm < 1e-6:
                continue
            w_mat = (w_mat / nrm * 1.6).astype(np.float32)
            if not _is_dup(w_mat, thr=0.72):
                seeds.append(w_mat)
                existing_norm.append(w_mat.ravel() / (np.linalg.norm(w_mat.ravel()) + 1e-8))

    while len(seeds) < n_seeds:
        seeds.append(rng.normal(0.0, 0.35, size=(C, kw)).astype(np.float32))
    return np.stack(seeds[:n_seeds], axis=0).astype(np.float32)


class MinLoopSANModule(nn.Module):
    """Single-pass multi-scale competitive Boltzmann self-abstracting network (`A8`)."""

    def __init__(
        self,
        in_channels: int,
        seq_len: int,
        local_w: int = 8,
        rc_equivariant: bool = True,
        use_pos: bool = False,
        use_ctx_bilinear: bool = False,
        hessian_pairs: list[tuple[int, int]] | None = None,
        n_w8: int = 28,
        n_w3: int = 6,
        n_w1: int = 4,
        rank: int = 4,
        pos_rank: int = 6,
        ctx_rank: int = 6,
        pair_rank: int = 3,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.seq_len = int(seq_len)
        self.kw = min(int(local_w), self.seq_len)
        self.rc_equivariant = bool(rc_equivariant)
        self.use_pos = bool(use_pos)
        self.use_ctx_bilinear = bool(use_ctx_bilinear)
        self.hessian_pairs = [(int(i), int(j)) for (i, j) in (hessian_pairs or []) if 0 <= i < self.seq_len and 0 <= j < self.seq_len]
        self.K8 = int(n_w8)
        self.K3 = int(n_w3) if self.seq_len >= 3 else 0
        self.K1 = int(n_w1)
        self.K_tot = self.K8 + self.K3 + self.K1

        self.register_buffer("cryst8", torch.zeros(self.K8, dtype=torch.bool))
        self.register_buffer("alive8", torch.ones(self.K8, dtype=torch.bool))
        self.w8 = nn.Parameter(torch.randn(self.K8, self.in_channels, self.kw) * 0.35)
        self.thr8 = nn.Parameter(torch.full((self.K8,), 5.2 if self.in_channels == 4 else 1.2))
        self.log_beta8 = nn.Parameter(torch.full((self.K8,), 0.25))

        if self.K3 > 0:
            self.w3 = nn.Parameter(torch.randn(self.K3, self.in_channels, 3) * 0.35)
            self.thr3 = nn.Parameter(torch.full((self.K3,), 1.5 if self.in_channels == 4 else 0.5))
        self.w1 = nn.Parameter(torch.randn(self.K1, self.in_channels, 1) * 0.35)
        self.b1 = nn.Parameter(torch.zeros(self.K1))

        if self.use_pos:
            self.w_univ = nn.Parameter(torch.zeros(self.in_channels))
            self.pos_A = nn.Parameter(torch.randn(self.in_channels, pos_rank) * 0.05)
            self.pos_B = nn.Parameter(torch.randn(pos_rank, self.seq_len) * 0.05)
            self.pos_delta = nn.Parameter(torch.zeros(self.in_channels, self.seq_len))

        if self.use_ctx_bilinear:
            k_ctx = min(5, self.seq_len if self.seq_len % 2 == 1 else max(1, self.seq_len - 1))
            self.ctx_site = nn.Conv1d(self.in_channels, ctx_rank, kernel_size=1)
            self.ctx_env = nn.Conv1d(self.in_channels, ctx_rank, kernel_size=k_ctx, padding=k_ctx // 2)
            self.ctx_pos_w = nn.Parameter(torch.ones(ctx_rank, self.seq_len) * (1.0 / math.sqrt(self.seq_len)))
            self.ctx_scale = nn.Parameter(torch.tensor(0.3))

        if self.hessian_pairs:
            P = len(self.hessian_pairs)
            self.pair_U = nn.Parameter(torch.randn(P, self.in_channels, pair_rank) * 0.04)
            self.pair_V = nn.Parameter(torch.randn(P, self.in_channels, pair_rank) * 0.04)
            self.pair_scale = nn.Parameter(torch.tensor(0.25))

        self.w_lin = nn.Parameter(torch.zeros(self.K_tot))
        self.U = nn.Parameter(torch.randn(self.K_tot, rank) * 0.03)
        self.V = nn.Parameter(torch.randn(self.K_tot, rank) * 0.03)
        self.bias = nn.Parameter(torch.zeros(1))
        self.log_scale = nn.Parameter(torch.tensor(math.log(6.0)))
        self.y_shift = nn.Parameter(torch.zeros(1))

    def compute_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw8 = _conv_scan(x, self.w8, self.rc_equivariant)
        beta8 = F.softplus(self.log_beta8).clamp(0.4, 4.0)[None, :, None]
        exp_l = torch.exp((beta8 * (raw8 - self.thr8[None, :, None])).clamp(max=15.0)) * self.alive8.float()[None, :, None]
        occ8 = (exp_l / (1.0 + exp_l.sum(dim=1, keepdim=True))).sum(dim=2).clamp(max=2.0)

        feats = [occ8]
        if self.K3 > 0:
            raw3 = _conv_scan(x, self.w3, self.rc_equivariant)
            exp3 = torch.exp((1.5 * (raw3 - self.thr3[None, :, None])).clamp(max=12.0))
            occ3 = (exp3 / (1.0 + exp3.sum(dim=1, keepdim=True))).mean(dim=2) * 4.0
            feats.append(occ3)

        raw1 = F.conv1d(x, self.w1, self.b1)
        occ1 = torch.tanh(raw1).mean(dim=2) * 2.0
        feats.append(occ1)
        occ_all = torch.cat(feats, dim=1)

        y_struct = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        if self.use_pos:
            w_eff_pos = self.w_univ[:, None] + (self.pos_A @ self.pos_B) + self.pos_delta
            y_struct = y_struct + (x * w_eff_pos[None, :, :]).sum(dim=(1, 2))
        if self.use_ctx_bilinear:
            s_feat = self.ctx_site(x)
            e_feat = torch.tanh(self.ctx_env(x))
            y_ctx = (s_feat * e_feat * self.ctx_pos_w[None, :, :]).sum(dim=(1, 2))
            y_struct = y_struct + self.ctx_scale * y_ctx
        if self.hessian_pairs:
            y_hp = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
            for p_idx, (i_p, j_p) in enumerate(self.hessian_pairs):
                ui = x[:, :, i_p] @ self.pair_U[p_idx]
                vj = x[:, :, j_p] @ self.pair_V[p_idx]
                y_hp = y_hp + (ui * vj).sum(dim=1)
            y_struct = y_struct + self.pair_scale * y_hp
        return occ_all, y_struct

    def forward_split(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        occ_all, y_struct = self.compute_features(x)
        cm_full = torch.ones(self.K_tot, device=x.device, dtype=torch.bool)
        cm_full[: self.K8] = self.cryst8 & self.alive8
        pm_full = torch.zeros(self.K_tot, device=x.device, dtype=torch.bool)
        pm_full[: self.K8] = (~self.cryst8) & self.alive8

        occ_c = occ_all * cm_full.float()[None, :]
        occ_p = occ_all * pm_full.float()[None, :]
        y_c_raw = occ_c @ self.w_lin + ((occ_c @ self.U) * (occ_c @ self.V)).sum(dim=1) + y_struct + self.bias
        y_p_raw = occ_p @ self.w_lin + ((occ_p @ self.U) * (occ_p @ self.V)).sum(dim=1)
        y_cp_raw = ((occ_c.detach() @ self.U.detach()) * (occ_p @ self.V)).sum(dim=1)

        scale = torch.exp(self.log_scale).clamp(1.0, 100.0)
        y_c = scale * torch.tanh((y_c_raw + self.y_shift) / scale) - self.y_shift * 0.5
        y_peel = scale * torch.tanh((y_c_raw.detach() + y_p_raw + y_cp_raw + self.y_shift) / scale) - self.y_shift * 0.5
        y_full = scale * torch.tanh((y_c_raw + y_p_raw + y_cp_raw + self.y_shift) / scale) - self.y_shift * 0.5
        return y_full, y_c, y_peel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_full, _, _ = self.forward_split(x)
        return y_full

    @torch.no_grad()
    def non_destructive_peel_and_merge(self, X_tr: torch.Tensor, y_tr: torch.Tensor, n_birth: int = 10, seed: int = 0):
        self.eval()
        dev = X_tr.device
        n_sub = min(X_tr.shape[0], 3500)
        xb = X_tr[:n_sub]
        yb = y_tr[:n_sub]
        occ_all, _ = self.compute_features(xb)
        occ8_std = occ_all[:, : self.K8].std(dim=0).cpu().numpy()
        w_np = self.w_lin[: self.K8].detach().cpu().numpy()
        uv_np = (self.U[: self.K8].detach().norm(dim=1) * self.V[: self.K8].detach().norm(dim=1)).cpu().numpy()

        dead_plastic = []
        for k in range(self.K8):
            eff_k = (abs(w_np[k]) + uv_np[k]) * float(occ8_std[k])
            if eff_k > 0.022:
                self.cryst8[k] = True
            elif not self.cryst8[k] and eff_k < 0.015:
                dead_plastic.append(k)

        w_f = self.w8.detach().cpu().numpy()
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
                    if abs(w_np[j]) > abs(w_np[i]):
                        i, j = j, i
                    self.w_lin[i] = self.w_lin[i] + self.w_lin[j]
                    self.w_lin[j] = 0.0
                    self.U[j].zero_()
                    self.V[j].zero_()
                    self.cryst8[j] = False
                    dead_plastic.append(j)

        dead_plastic = list(dict.fromkeys(dead_plastic))
        k_birth = min(n_birth, len(dead_plastic))
        if k_birth > 0:
            _, y_c, _ = self.forward_split(xb)
            resid = (yb - y_c).cpu().numpy()
            exist_w = self.w8[self.cryst8 & self.alive8].detach().cpu().numpy() if (self.cryst8 & self.alive8).any() else None
            new_seeds = _extract_degenerate_residual_seeds(
                xb.cpu().numpy(), resid, n_seeds=k_birth, width=self.kw,
                rc_equivariant=self.rc_equivariant, existing_w=exist_w, seed=seed,
            )
            for s_i in range(k_birth):
                k = dead_plastic[s_i]
                self.w8[k].copy_(torch.from_numpy(new_seeds[s_i]).to(dev))
                self.thr8[k] = 5.2 if self.in_channels == 4 else 1.2
                self.log_beta8[k] = 0.25
                self.w_lin[k] = 0.0
                self.U[k].normal_(0.0, 0.025)
                self.V[k].normal_(0.0, 0.025)
                self.alive8[k] = True
                self.cryst8[k] = False

    @torch.no_grad()
    def active_k_eff(self, X_va: torch.Tensor, thr_eff: float = 0.025) -> int:
        self.eval()
        occ_all, _ = self.compute_features(X_va[: min(X_va.shape[0], 500)])
        occ_std = occ_all.std(dim=0)
        eff_all = (self.w_lin.abs() + self.U.norm(dim=1) * self.V.norm(dim=1)) * occ_std
        k8 = int(((eff_all[: self.K8] * self.alive8.float()) > thr_eff).sum().item()) if self.K8 > 0 else 0
        k3 = int((eff_all[self.K8 : self.K8 + self.K3] > thr_eff).sum().item()) if self.K3 > 0 else 0
        k1 = int((eff_all[self.K8 + self.K3 :] > thr_eff).sum().item()) if self.K1 > 0 else 0
        r = self.U.shape[1]
        k_eff = (
            k8 * (self.in_channels * self.kw + 3 + 2 * r)
            + k3 * (self.in_channels * 3 + 2 + 2 * r)
            + k1 * (self.in_channels * 1 + 2 + 2 * r)
            + 3
        )
        if self.use_pos:
            k_eff += int((self.w_univ.detach().abs() > 2e-2).sum().item())
            k_eff += int((self.pos_A.detach().abs() > 2e-2).sum().item())
            k_eff += int((self.pos_B.detach().abs() > 2e-2).sum().item())
            k_eff += int((self.pos_delta.detach().abs() > 2e-2).sum().item())
        if self.use_ctx_bilinear and abs(float(self.ctx_scale.item())) > 2e-2:
            for p in list(self.ctx_site.parameters()) + list(self.ctx_env.parameters()) + [self.ctx_pos_w]:
                k_eff += int((p.detach().abs() > 2e-2).sum().item())
        if self.hessian_pairs and abs(float(self.pair_scale.item())) > 2e-2:
            k_eff += int((self.pair_U.detach().abs() > 2e-2).sum().item())
            k_eff += int((self.pair_V.detach().abs() > 2e-2).sum().item())
        return max(4, int(k_eff))


def _fit_single_minloop_config(
    X_tr: torch.Tensor,
    r_tr: torch.Tensor,
    X_va: torch.Tensor,
    r_va: torch.Tensor,
    w_t: torch.Tensor,
    local_w: int,
    rc_equivariant: bool,
    use_pos: bool,
    use_ctx_bilinear: bool,
    hessian_pairs: list[tuple[int, int]],
    n_peels: int,
    epochs: int = 48,
    lr: float = 9e-3,
    seed: int = 0,
) -> tuple[MinLoopSANModule, int, float]:
    torch.manual_seed(seed)
    dev = X_tr.device
    N_tr, C, L = X_tr.shape

    n_w8_use = 28 if (n_peels > 0 or rc_equivariant) else 4
    mod = MinLoopSANModule(
        in_channels=C,
        seq_len=L,
        local_w=local_w,
        rc_equivariant=rc_equivariant,
        use_pos=use_pos,
        use_ctx_bilinear=use_ctx_bilinear,
        hessian_pairs=hessian_pairs,
        n_w8=n_w8_use,
    ).to(dev)
    # Adapt soft-saturation scale cleanly: starts near 1.8*std so both saturated
    # Boltzmann/tanh targets AND linear targets converge rapidly without clipping
    r_std = float(r_tr.std().item())
    init_scale = max(2.2, 1.8 * r_std)
    with torch.no_grad():
        mod.log_scale.fill_(math.log(init_scale))

    if n_peels > 0 and L >= mod.kw:
        init_w = _extract_degenerate_residual_seeds(
            X_tr[: min(N_tr, 3500)].cpu().numpy(),
            r_tr[: min(N_tr, 3500)].cpu().numpy(),
            n_seeds=min(14, mod.K8),
            width=mod.kw,
            rc_equivariant=rc_equivariant,
            seed=seed,
        )
        with torch.no_grad():
            mod.w8[: len(init_w)].copy_(torch.from_numpy(init_w).to(dev))
            mod.thr8[: len(init_w)] = 5.2 if C == 4 else 1.2

    peel_epochs = set() if n_peels == 0 else ({epochs // 3} if n_peels == 1 else {epochs // 3, (2 * epochs) // 3})
    eff_lr = lr * (1.8 if N_tr < 1000 else 1.0)
    opt = torch.optim.AdamW(mod.parameters(), lr=eff_lr, weight_decay=1e-4)
    best_va_mse = float("inf")
    best_state = None
    # Guarantee >= 6 optimizer steps per epoch even on small-N datasets (avoids 1-step/epoch underfitting!)
    bs = min(256, max(32, N_tr // 6))

    for ep in range(epochs):
        if ep in peel_epochs:
            mod.non_destructive_peel_and_merge(X_tr, r_tr, n_birth=10, seed=seed + ep * 13)
            opt = torch.optim.AdamW(mod.parameters(), lr=eff_lr * 0.85, weight_decay=1e-4)

        mod.train()
        perm = torch.randperm(N_tr, device=dev)
        for i in range(0, N_tr, bs):
            idx = perm[i : i + bs]
            wb = w_t[idx]
            wb = wb / torch.clamp(wb.sum(), min=1e-9)
            opt.zero_grad(set_to_none=True)
            y_full, _, y_peel = mod.forward_split(X_tr[idx])
            if mod.cryst8.any() and ((~mod.cryst8) & mod.alive8).any():
                mse_w = 0.55 * (wb * ((y_peel - r_tr[idx]) ** 2)).sum() + 0.45 * (wb * ((y_full - r_tr[idx]) ** 2)).sum()
            else:
                mse_w = (wb * ((y_full - r_tr[idx]) ** 2)).sum()

            reg = 0.006 * mod.w_lin.abs().sum() + 0.0025 * (mod.U.pow(2).sum() + mod.V.pow(2).sum())
            if mod.use_pos:
                reg = reg + 3e-4 * (mod.w_univ.pow(2).sum() + mod.pos_A.pow(2).sum() + mod.pos_B.pow(2).sum())
                reg = reg + 8e-4 * mod.pos_delta.abs().sum()
            if mod.use_ctx_bilinear:
                reg = reg + 4e-4 * (
                    mod.ctx_site.weight.pow(2).sum() + mod.ctx_env.weight.pow(2).sum() + mod.ctx_pos_w.pow(2).sum()
                )
            if mod.hessian_pairs:
                reg = reg + 1e-3 * (mod.pair_U.pow(2).sum() + mod.pair_V.pow(2).sum())
            (mse_w + reg).backward()

            if mod.cryst8.any() and mod.w8.grad is not None:
                cm = mod.cryst8
                mod.w8.grad[cm] *= 0.35
                if mod.thr8.grad is not None:
                    mod.thr8.grad[cm] *= 0.40
            opt.step()

        mod.eval()
        with torch.no_grad():
            vm = float(torch.mean((mod(X_va) - r_va) ** 2).item())
        if vm < best_va_mse:
            best_va_mse = vm
            best_state = {k: v.detach().clone() for k, v in mod.state_dict().items()}

    mod.load_state_dict(best_state)
    mod.eval()
    k_eff = mod.active_k_eff(X_va)
    return mod, k_eff, best_va_mse


def run_minloop_san_round(
    composed: nn.Module,
    blackbox_fn,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    weights_tr: torch.Tensor | None = None,
    local_w: int = 8,
    epochs: int = 48,
    seed: int = 0,
) -> dict:
    """Candidate solver tier (`minloop_san`) for `proposer_router.run_mixed_self_abstraction`.

    1. Profiles `blackbox_fn` blindly via `profile_blackbox_geometry` (zero domain hints).
    2. Infers decoupled symmetry (`rc_equivariant`, `use_pos`), peel count, and optional
       `ctx_bilinear` + `hessian_pairs`.
    3. **Reversible MDL module gate (M6 safeguard):** if optional modules (`ctx_bilinear` /
       `hessian_pairs`) are proposed, compares the lean base against the full routed config
       on held-out prequential MDL and keeps optional modules ONLY when validation MDL drops!
    """
    t0 = time.perf_counter()
    dev = X_tr.device
    N_tr, C, L = X_tr.shape
    w_t = (
        torch.ones(N_tr, device=dev) / float(N_tr)
        if weights_tr is None
        else (weights_tr / torch.clamp(weights_tr.sum(), min=1e-9))
    )

    with torch.no_grad():
        r_tr = y_tr - composed(X_tr)
        r_va = y_va - composed(X_va)

    # 1. Blind geometry profiling on current black-box residual (zero domain hints!)
    w_np = None if weights_tr is None else weights_tr.detach().cpu().numpy()
    n_p = min(N_tr, 100)
    prof = profile_blackbox_geometry(
        lambda x: blackbox_fn(x) - composed(x).detach(),
        X_tr[:n_p],
        weights=None if w_np is None else w_np[:n_p],
        window_width=min(local_w, max(2, L // 2)),
        n_hess_samples=12,
        n_hess_pairs=min(10, L),
        seed=seed,
    )

    flip_inv = float(prof["flip_invariance_score"])
    shift_eq = float(prof["shift_equivariance_score"])
    loc = float(prof["locality_score"])
    inter_pk = float(prof.get("interaction_peak", prof["interaction_ratio"]))
    hess_pairs_raw = list(prof.get("top_hessian_pairs") or [])[:10]

    pos_var = np.var(X_tr[: min(N_tr, 512)].detach().cpu().numpy(), axis=0).sum(axis=0)
    bg_active_frac = float(np.mean(pos_var > 0.15))

    inferred_rc = bool(flip_inv >= 0.55 and C == 4)
    inferred_pos = bool((flip_inv < 0.88) and (shift_eq < 0.65))
    # Only propose 2nd-order nonlinear context/pairwise modules when Hessian actually detects interaction!
    inferred_ctx = bool((not inferred_rc) and inferred_pos and bg_active_frac > 0.50 and inter_pk > 0.08)
    inferred_pairs = hess_pairs_raw if ((not inferred_rc) and inferred_pos and inter_pk > 0.12) else []
    # Only spawn 28-slot shift-invariant motif peeling when shift equivariance or RC symmetry is present!
    inferred_peels = 2 if (inferred_rc or shift_eq >= 0.45) else (1 if shift_eq >= 0.35 else 0)

    def _preq_mdl(val_mse: float, k_eff: int) -> float:
        nll = 0.5 * math.log2(2.0 * math.pi * math.e * max(val_mse, 1e-6))
        return nll + (0.25 * int(k_eff)) / float(max(N_tr, 1))

    # 2. Fit lean base configuration first
    best_mod, best_k, best_mse = _fit_single_minloop_config(
        X_tr, r_tr, X_va, r_va, w_t,
        local_w=local_w, rc_equivariant=inferred_rc, use_pos=inferred_pos,
        use_ctx_bilinear=False, hessian_pairs=[], n_peels=inferred_peels,
        epochs=epochs, seed=seed,
    )
    best_mdl = _preq_mdl(best_mse, best_k)
    chosen_cfg = {
        "rc_equivariant": inferred_rc,
        "use_pos": inferred_pos,
        "use_ctx_bilinear": False,
        "n_hessian_pairs": 0,
        "n_peels": inferred_peels,
    }
    gated_optional_accepted = False

    # 3. Reversible validation MDL gate for optional higher-capacity modules (prevents M6 small-N overfitting!)
    # Tests `+hessian_pairs` alone first (lean sparse 2D contacts), then `+ctx_bilinear+pairs`,
    # keeping each upgrade ONLY if held-out prequential MDL strictly improves!
    optional_trials = []
    if inferred_pairs:
        optional_trials.append((False, inferred_pairs, 7))
    if inferred_ctx:
        optional_trials.append((True, inferred_pairs, 19))

    for use_c, use_p, s_off in optional_trials:
        cand_mod, cand_k, cand_mse = _fit_single_minloop_config(
            X_tr, r_tr, X_va, r_va, w_t,
            local_w=local_w, rc_equivariant=inferred_rc, use_pos=inferred_pos,
            use_ctx_bilinear=use_c, hessian_pairs=use_p, n_peels=inferred_peels,
            epochs=epochs, seed=seed + s_off,
        )
        cand_mdl = _preq_mdl(cand_mse, cand_k)
        if cand_mdl < best_mdl - 0.005:
            best_mod, best_k, best_mse, best_mdl = cand_mod, cand_k, cand_mse, cand_mdl
            chosen_cfg["use_ctx_bilinear"] = use_c
            chosen_cfg["n_hessian_pairs"] = len(use_p)
            gated_optional_accepted = True

    tag_parts = [
        "rc" if chosen_cfg["rc_equivariant"] else "dir",
        "pos" if chosen_cfg["use_pos"] else "shift",
    ]
    if chosen_cfg["use_ctx_bilinear"]:
        tag_parts.append("ctx")
    if chosen_cfg["n_hessian_pairs"] > 0:
        tag_parts.append(f"hp{chosen_cfg['n_hessian_pairs']}")
    tag_parts.append(f"p{chosen_cfg['n_peels']}")

    return {
        "name": f"MinLoopSAN:{'|'.join(tag_parts)}",
        "source": "MinLoopSAN:fqw_routed",
        "model": best_mod,
        "k_eff": int(best_k),
        "citation": "Multi-scale Boltzmann competition + non-destructive degenerate peeling + FQW routing (meta-self-abstractor; no novelty claims)",
        "fqw_meta": {
            "route": chosen_cfg,
            "gated_optional_accepted": gated_optional_accepted,
            "profile": {k: prof[k] for k in ("locality_score", "shift_equivariance_score", "flip_invariance_score", "interaction_peak", "hessian_sparsity")},
            "elapsed_s": round(time.perf_counter() - t0, 3),
        },
    }
