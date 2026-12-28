"""A8_FQW_Routed_SAN: Blind Cycle-0 FQW Geometry Router + Minimal-Loop Multi-Scale SAN + Context-Bilinear & Hessian Pairwise Unlock.

Zero domain hints passed to the model! Cycle-0 FQW profiles a fast smooth scout CNN to
blindly infer symmetry, positional structure, changing-background context conditioning,
peel count, and sparse 2D Hessian pairs, then runs ONE continuous pass of the configured
compressed self-abstracting network.
"""
from __future__ import annotations

import copy
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .fqw_router import blind_fqw_route
from .models import _conv_scan, _predict_torch
from .models_a7 import extract_degenerate_residual_seeds


class FQWRoutedSAN(nn.Module):
    """Unified FQW-routed minimal-loop self-abstracting network.

    Extends A7's multi-scale Boltzmann competitive bank (`W in {1, 3, 8}` + non-destructive
    degenerate residual birth) with three FQW-routed structural operators:
      1. Hierarchical Universal + Low-Rank Positional Field (when `use_pos=True`):
         W_eff[c, l] = w_univ[c] + (A_ch @ B_pos)[c, l] + sparse_delta[c, l]
         Avoids over-shrinking dense universal effects while compressing (C x L) cleanly!
      2. Local Context-Gated Bilinear Modulation (when `use_ctx_bilinear=True`, Wall 3 unlock!):
         y_ctx = sum_l <Proj_site(x_{:, l}), tanh(Conv1d_w5(x)_{:, l})>
         Captures multiplicative background-conditioned effects (e.g., mutation delta x local
         WT homolog neighborhood on M5 Domainome, or motif x local GC/AT context on M3 yeast)
         in ~1k parameters!
      3. FQW Hessian-Localized Sparse 2D Pairwise Couplings (when `hessian_pairs` non-empty):
         Low-rank bilinear interaction J_p = U_p V_p^T instantiated ONLY on the sparse
         cross-position pairs (i_p, j_p) surfaced by Cycle-0 FQW's Hessian profiler!
    """

    def __init__(
        self,
        in_channels: int,
        seq_len: int,
        rc_equivariant: bool = True,
        use_pos: bool = False,
        use_ctx_bilinear: bool = False,
        hessian_pairs: list[tuple[int, int]] | None = None,
        n_w8: int = 36,
        n_w3: int = 8,
        n_w1: int = 6,
        priors: np.ndarray | None = None,
        rank: int = 4,
        pos_rank: int = 6,
        ctx_rank: int = 6,
        pair_rank: int = 3,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.rc_equivariant = rc_equivariant
        self.use_pos = use_pos
        self.use_ctx_bilinear = use_ctx_bilinear
        self.hessian_pairs = list(hessian_pairs) if hessian_pairs else []
        self.n_priors = priors.shape[0] if priors is not None else 0
        self.K8 = max(n_w8, self.n_priors + 24)
        self.K3 = n_w3
        self.K1 = n_w1
        self.K_tot = self.K8 + self.K3 + self.K1

        # 1. W=8 competitive Boltzmann bank (+ optional prior delta anchor)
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

        # 2. W=3 and W=1 multi-scale parallel banks
        self.w3 = nn.Parameter(torch.randn(self.K3, in_channels, 3) * 0.35)
        self.thr3 = nn.Parameter(torch.full((self.K3,), 1.5 if in_channels == 4 else 0.5))
        self.w1 = nn.Parameter(torch.randn(self.K1, in_channels, 1) * 0.35)
        self.b1 = nn.Parameter(torch.zeros(self.K1))

        # 3. Hierarchical Universal + Low-Rank Positional Field (when FQW detects non-shift positional!)
        if self.use_pos:
            self.w_univ = nn.Parameter(torch.zeros(in_channels))
            self.pos_A = nn.Parameter(torch.randn(in_channels, pos_rank) * 0.05)
            self.pos_B = nn.Parameter(torch.randn(pos_rank, seq_len) * 0.05)
            self.pos_delta = nn.Parameter(torch.zeros(in_channels, seq_len))

        # 4. Local Context-Gated Bilinear Modulation (Wall 3 unlock for changing-background homologs/promoters!)
        if self.use_ctx_bilinear:
            self.ctx_site = nn.Conv1d(in_channels, ctx_rank, kernel_size=1)
            self.ctx_env = nn.Conv1d(in_channels, ctx_rank, kernel_size=5, padding=2)
            # Zero-center self-position weight inside env kernel optional; learned cleanly via Conv1d
            self.ctx_pos_w = nn.Parameter(torch.ones(ctx_rank, seq_len) * (1.0 / math.sqrt(seq_len)))
            self.ctx_scale = nn.Parameter(torch.tensor(0.3))

        # 5. FQW Hessian-Localized Sparse 2D Pairwise Couplings (only on top Hessian pairs!)
        if self.hessian_pairs:
            P = len(self.hessian_pairs)
            self.pair_U = nn.Parameter(torch.randn(P, in_channels, pair_rank) * 0.04)
            self.pair_V = nn.Parameter(torch.randn(P, in_channels, pair_rank) * 0.04)
            self.pair_scale = nn.Parameter(torch.tensor(0.25))

        # 6. Sparse linear + low-rank bilinear readout across multi-scale slots
        self.w_lin = nn.Parameter(torch.zeros(self.K_tot))
        self.U = nn.Parameter(torch.randn(self.K_tot, rank) * 0.03)
        self.V = nn.Parameter(torch.randn(self.K_tot, rank) * 0.03)
        self.bias = nn.Parameter(torch.zeros(1))
        self.log_scale = nn.Parameter(torch.tensor(math.log(6.0)))
        self.y_shift = nn.Parameter(torch.zeros(1))

    def eff_w8(self) -> torch.Tensor:
        return self.base_w8 + self.delta_w8

    def compute_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw8 = _conv_scan(x, self.eff_w8(), self.rc_equivariant)
        beta8 = F.softplus(self.log_beta8).clamp(0.4, 4.0)[None, :, None]
        exp_l = torch.exp((beta8 * (raw8 - self.thr8[None, :, None])).clamp(max=15.0)) * self.alive8.float()[None, :, None]
        occ8 = (exp_l / (1.0 + exp_l.sum(dim=1, keepdim=True))).sum(dim=2).clamp(max=2.0)

        raw3 = _conv_scan(x, self.w3, self.rc_equivariant)
        exp3 = torch.exp((1.5 * (raw3 - self.thr3[None, :, None])).clamp(max=12.0))
        occ3 = (exp3 / (1.0 + exp3.sum(dim=1, keepdim=True))).mean(dim=2) * 4.0

        raw1 = F.conv1d(x, self.w1, self.b1)
        occ1 = torch.tanh(raw1).mean(dim=2) * 2.0

        occ_all = torch.cat([occ8, occ3, occ1], dim=1)

        y_struct = torch.zeros(x.shape[0], device=x.device)
        if self.use_pos:
            w_eff_pos = self.w_univ[:, None] + (self.pos_A @ self.pos_B) + self.pos_delta
            y_struct = y_struct + (x * w_eff_pos[None, :, :]).sum(dim=(1, 2))
        if self.use_ctx_bilinear:
            s_feat = self.ctx_site(x)                 # (B, R, L)
            e_feat = torch.tanh(self.ctx_env(x))      # (B, R, L)
            y_ctx = (s_feat * e_feat * self.ctx_pos_w[None, :, :]).sum(dim=(1, 2))
            y_struct = y_struct + self.ctx_scale * y_ctx
        if self.hessian_pairs:
            y_hp = torch.zeros(x.shape[0], device=x.device)
            for p_idx, (i_p, j_p) in enumerate(self.hessian_pairs):
                ui = x[:, :, i_p] @ self.pair_U[p_idx]   # (B, r)
                vj = x[:, :, j_p] @ self.pair_V[p_idx]   # (B, r)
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

        scale = torch.exp(self.log_scale).clamp(1.0, 25.0)
        y_c = scale * torch.tanh((y_c_raw + self.y_shift) / scale) - self.y_shift * 0.5
        y_peel = scale * torch.tanh((y_c_raw.detach() + y_p_raw + y_cp_raw + self.y_shift) / scale) - self.y_shift * 0.5
        y_full = scale * torch.tanh((y_c_raw + y_p_raw + y_cp_raw + self.y_shift) / scale) - self.y_shift * 0.5
        return y_full, y_c, y_peel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_full, _, _ = self.forward_split(x)
        return y_full

    @torch.no_grad()
    def non_destructive_peel_and_merge(self, x_tr: np.ndarray, y_tr: np.ndarray, dev: torch.device, n_birth: int = 14, seed: int = 0):
        self.eval()
        n_sub = min(len(x_tr), 3800)
        xb = torch.from_numpy(x_tr[:n_sub]).to(dev)
        yb = torch.from_numpy(y_tr[:n_sub]).to(dev)
        occ_all, _ = self.compute_features(xb)
        occ8_std = occ_all[:, : self.K8].std(dim=0).cpu().numpy()
        w_np = self.w_lin[: self.K8].detach().cpu().numpy()
        uv_np = (self.U[: self.K8].detach().norm(dim=1) * self.V[: self.K8].detach().norm(dim=1)).cpu().numpy()

        dead_plastic = []
        for k in range(self.K8):
            eff_k = (abs(w_np[k]) + uv_np[k]) * float(occ8_std[k])
            if self.prior8[k]:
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

        # Downward cosine merge of duplicate crystallized W=8 slots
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

        dead_plastic = list(dict.fromkeys(dead_plastic))
        k_birth = min(n_birth, len(dead_plastic))
        if k_birth > 0:
            _, y_c, _ = self.forward_split(xb)
            resid = (yb - y_c).cpu().numpy()
            exist_w = self.eff_w8()[self.cryst8 & self.alive8].detach().cpu().numpy() if (self.cryst8 & self.alive8).any() else None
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
            k8 = int(((eff_all[: self.K8] * self.alive8.float()) > thr_eff).sum().item())
            k3 = int((eff_all[self.K8 : self.K8 + self.K3] > thr_eff).sum().item())
            k1 = int((eff_all[self.K8 + self.K3 :] > thr_eff).sum().item())
            eff_K = k8 + k3 + k1
            r = self.U.shape[1]
            eff_params = (
                k8 * (self.in_channels * 8 + 3 + 2 * r)
                + k3 * (self.in_channels * 3 + 2 + 2 * r)
                + k1 * (self.in_channels * 1 + 2 + 2 * r)
                + 3
            )
            if self.use_pos:
                eff_params += int((self.w_univ.detach().abs() > 2e-2).sum().item())
                eff_params += int((self.pos_A.detach().abs() > 2e-2).sum().item())
                eff_params += int((self.pos_B.detach().abs() > 2e-2).sum().item())
                eff_params += int((self.pos_delta.detach().abs() > 2e-2).sum().item())
            if self.use_ctx_bilinear and abs(float(self.ctx_scale.item())) > 2e-2:
                for p in list(self.ctx_site.parameters()) + list(self.ctx_env.parameters()) + [self.ctx_pos_w]:
                    eff_params += int((p.detach().abs() > 2e-2).sum().item())
            if self.hessian_pairs and abs(float(self.pair_scale.item())) > 2e-2:
                eff_params += int((self.pair_U.detach().abs() > 2e-2).sum().item())
                eff_params += int((self.pair_V.detach().abs() > 2e-2).sum().item())
            tot = sum(p.numel() for p in self.parameters())
        return tot, eff_params, eff_K


def train_a8_fqw_routed(
    track: dict,
    epochs: int = 66,
    lr: float = 9e-3,
    route_info: dict | None = None,
    route_override: dict | None = None,
    name: str = "A8_FQW_Routed_SAN",
    seed: int = 0,
    device=None,
) -> dict:
    """Train A8_FQW_Routed_SAN: blind Cycle-0 FQW routing + single-pass minimal-loop training."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tr_x, tr_y, _ = track["train"]
    va_x, va_y, _ = track["val"]
    supplied = track.get("priors")

    # Cycle 0: Blind FQW geometry router (zero domain labels!)
    if route_info is None:
        route_info = blind_fqw_route(tr_x, tr_y, window_width=8, n_hess_samples=16, n_hess_pairs=10, seed=seed, dev=dev)
    route = dict(route_info["route"])
    if supplied is not None:
        # With supplied priors, always allow 1 residual peel to catch unmodeled hidden motifs
        route["n_peels"] = max(1, min(route["n_peels"], 2))
    if route_override:
        route.update(route_override)

    model = FQWRoutedSAN(
        in_channels=track["in_channels"],
        seq_len=track["seq_len"],
        rc_equivariant=bool(route["rc_equivariant"]),
        use_pos=bool(route["use_pos"]),
        use_ctx_bilinear=bool(route["use_ctx_bilinear"]),
        hessian_pairs=route.get("hessian_pairs") or [],
        priors=supplied,
    ).to(dev)

    # Zero-prior initial degenerate bootstrap into W=8 bank if local motifs expected
    if supplied is None and route["n_peels"] > 0:
        init_w = extract_degenerate_residual_seeds(
            tr_x[:3800], tr_y[:3800], n_seeds=18, width=8,
            rc_equivariant=bool(route["rc_equivariant"]), seed=seed,
        )
        with torch.no_grad():
            model.delta_w8[:18].copy_(torch.from_numpy(init_w).to(dev))
            model.thr8[:18] = 5.2 if track["in_channels"] == 4 else 1.2

    n_peels = int(route["n_peels"])
    peel_epochs = set() if n_peels == 0 else ({18} if n_peels == 1 else {18, 38})
    first_peel = min(peel_epochs) if peel_epochs else -1

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    x_tr_t = torch.from_numpy(tr_x).to(dev)
    y_tr_t = torch.from_numpy(tr_y).to(dev)
    x_va_t = torch.from_numpy(va_x).to(dev)
    y_va_t = torch.from_numpy(va_y).to(dev)

    best_va, best_state = float("inf"), None
    bs = 256
    N = len(tr_x)

    for ep in range(epochs):
        if ep in peel_epochs:
            model.non_destructive_peel_and_merge(tr_x, tr_y, dev, n_birth=14, seed=seed + ep * 13)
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

            # Clean uniform L1 on motif readout + hierarchical light regularization on pos/ctx/pairs
            loss = loss + 0.006 * model.w_lin.abs().sum() + 0.0025 * (model.U.pow(2).sum() + model.V.pow(2).sum())
            if model.prior8.any():
                loss = loss + 1.2e-3 * model.delta_w8[model.prior8].pow(2).sum()
            if model.use_pos:
                # Light L2 on universal & low-rank factors, L1 on sparse pos_delta exceptions!
                loss = loss + 3e-4 * (model.w_univ.pow(2).sum() + model.pos_A.pow(2).sum() + model.pos_B.pow(2).sum())
                loss = loss + 8e-4 * model.pos_delta.abs().sum()
            if model.use_ctx_bilinear:
                loss = loss + 4e-4 * (
                    model.ctx_site.weight.pow(2).sum() + model.ctx_env.weight.pow(2).sum() + model.ctx_pos_w.pow(2).sum()
                )
            if model.hessian_pairs:
                loss = loss + 1e-3 * (model.pair_U.pow(2).sum() + model.pair_V.pow(2).sum())
            loss.backward()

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
    # Loop complexity: 1-shot Cycle-0 scout (N_aux=1 lightweight scout, S_outer=1 single main pass)
    k_loop = 2 + (1 if n_peels > 0 else 0)
    return {
        "name": name,
        "predict": lambda x: _predict_torch(model, x, dev),
        "model": model,
        "fqw_route": route,
        "fqw_profile": route_info["profile"],
        "model_stats": {"total_params": tot, "eff_params": eff, "eff_K": eff_K},
        "loop_stats": {"K_loop": k_loop, "S_outer": 1, "N_aux": 1, "wall_sec": time.perf_counter() - t0},
    }
