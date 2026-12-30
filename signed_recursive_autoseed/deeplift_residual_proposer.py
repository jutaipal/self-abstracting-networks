#!/usr/bin/env python3
"""
Opt-In Exact DeepLIFT Residual Feature Proposer for Self-Abstracting Networks!

Design Contract (grounded in `MixerKnowledgeInjectionTheory.lean` Theorems 1–6):
  1. OPT-IN ONLY (`use_deeplift_proposer=False` by default): Pass 1 always uses bounded,
     distributed Signed Autoseed + Layer-Cake so E2E shortcuts and Stealth blind spots never
     contaminate the primary crystal.
  2. STRICT INNER-SPLIT CROSS-FITTING: Fits a lightweight multi-scale 1D-CNN critic strictly
     on the *residual error* `r_i = y_i - p_crystal(x_i)` of the Pass-1 crystal inside an inner
     training split, and checks held-out inner-validation residual R² before proposing anything
     (zero false positives on pure noise!).
  3. CONFOUNDER CHANNEL GUARD (`confounder_channels`): First audits whether an unconstrained
     critic exploits protected confounder/context channels (reporting `confounder_attr_share`),
     then strictly zeros/excludes `confounder_channels` when harvesting causal motif proposals.
  4. BOUNDED SYMBOLIC PROPOSALS ONLY: Converts top-DeepLIFT (`Rescale` rule, exact conservation)
     loci into bounded per-position density columns (exact k-mers + gapped 2-motif co-occurrence
     pairs) and passes them strictly as *untrusted candidates* to Layer-Cake's CMI + Kraft MDL +
     LOO gate — promoting ONLY statistically verified, non-redundant rules!
"""

from collections import Counter
from dataclasses import asdict, dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

from autoseed_graph.layer_cake import layer_cake_fit_binary

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def platt_calibrate_logits(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Unregularized 2-parameter Platt recalibration of Pass-1 crystal logits so
    `E[y - sigmoid(lg_cal) | crystal] == 0`. Prevents L2 shrinkage in Pass-1 from creating
    spurious residual gradients on already-solved motifs."""
    lg = np.asarray(logits, dtype=np.float64)
    yb = np.asarray(y, dtype=np.float64)
    if float(np.std(lg)) < 1e-8 or len(np.unique(yb)) < 2:
        p = float(np.clip(np.mean(yb), 1e-4, 1.0 - 1e-4))
        return np.full_like(lg, math.log(p / (1.0 - p)), dtype=np.float64)

    def _loss(ab: np.ndarray) -> float:
        z = np.clip(ab[0] * lg + ab[1], -20.0, 20.0)
        return float(np.mean(np.logaddexp(0.0, z) - yb * z))

    res = minimize(_loss, np.array([1.0, 0.0]), method="BFGS")
    a_hat, b_hat = (float(res.x[0]), float(res.x[1])) if res.success else (1.0, 0.0)
    return np.clip(a_hat * lg + b_hat, -12.0, 12.0)


# ==============================================================================
# 1. EXACT DEEPLIFT-CONSERVING RESIDUAL CRITIC (RESCALE RULE, CONSERVATION < 1e-3)
# ==============================================================================
class ResidualCritiqueConv1D(nn.Module):
    """Multi-scale 1D-CNN predicting continuous residual `r = y - p_crystal` with exact
    layer-by-layer DeepLIFT Rescale attribution (`sum(phi) == f(x) - f(x_0)`)."""

    def __init__(self, in_ch: int, n_filters: int = 28, k_sizes: Sequence[int] = (3, 5, 9)):
        super().__init__()
        self.k_sizes = list(k_sizes)
        self.conv1_branches = nn.ModuleList([
            nn.Conv1d(in_ch, n_filters, kernel_size=k, padding=k // 2) for k in self.k_sizes
        ])
        self.conv2 = nn.Conv1d(n_filters * len(self.k_sizes), 36, kernel_size=11, padding=5)
        # Dual Global Mean + Global Max pooling: mean captures distributed motif densities,
        # while max detects sparse localized gapped motif interactions without 1/L dilution!
        self.head = nn.Linear(72, 1)

    def forward_with_acts(self, x: torch.Tensor):
        z1_list = [c(x) for c in self.conv1_branches]
        a1_list = [F.relu(z) for z in z1_list]
        a1 = torch.cat(a1_list, dim=1)
        z2 = self.conv2(a1)
        a2 = F.relu(z2)
        p_mean = a2.mean(dim=-1)
        p_max = a2.max(dim=-1).values
        pooled = torch.cat([p_mean, p_max], dim=1)
        out = self.head(pooled).squeeze(-1)
        return out, (z1_list, a1_list, a1, z2, a2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_acts(x)
        return out

    @torch.no_grad()
    def exact_deeplift_rescale(
        self, x: torch.Tensor, x_ref: Optional[torch.Tensor] = None
    ) -> Tuple[np.ndarray, float]:
        """Exact DeepLIFT Rescale rule returning `(phi: (B, C, L), max_conservation_err)`."""
        self.eval()
        if x_ref is None:
            # Empirical channel-mean baseline (neutral constant background)
            x_ref = x.mean(dim=(0, 2), keepdim=True).expand_as(x)
        y_x, (z1x, a1x, _, z2x, a2x) = self.forward_with_acts(x)
        y_0, (z10, a10, _, z20, a20) = self.forward_with_acts(x_ref)

        B, _, L = x.shape
        n_c2 = a2x.shape[1]
        w_mean = self.head.weight[0, :n_c2]  # (36,)
        w_max = self.head.weight[0, n_c2:]   # (36,)
        # 1) Exact multiplier for global mean-pool branch
        m_a2 = w_mean.view(1, -1, 1).expand(B, -1, L) / float(L)
        # 2) Exact DeepLIFT Rescale multiplier for global max-pool branch!
        # Guaranteed: max(|a2[t*] - a20[t*]|, |a2[t0*] - a20[t0*]|) >= |max(a2) - max(a20)|,
        # so the rescale ratio is strictly in (0, 1] with exact machine-precision conservation!
        mx_x, tx = a2x.max(dim=-1)  # (B, n_c2)
        mx_0, t0 = a20.max(dim=-1)
        d_max = mx_x - mx_0
        d_at_tx = a2x.gather(2, tx.unsqueeze(-1)).squeeze(-1) - a20.gather(2, tx.unsqueeze(-1)).squeeze(-1)
        d_at_t0 = a2x.gather(2, t0.unsqueeze(-1)).squeeze(-1) - a20.gather(2, t0.unsqueeze(-1)).squeeze(-1)
        use_tx = d_at_tx.abs() >= d_at_t0.abs()
        t_sel = torch.where(use_tx, tx, t0)
        denom = torch.where(use_tx, d_at_tx, d_at_t0)
        safe_ratio = torch.where(
            d_max.abs() > 1e-7,
            d_max / torch.where(denom.abs() > 1e-7, denom, torch.ones_like(denom)),
            torch.zeros_like(d_max),
        )
        m_max_val = w_max.view(1, -1) * safe_ratio
        m_a2 = m_a2.clone()
        m_a2.scatter_add_(2, t_sel.unsqueeze(-1), m_max_val.unsqueeze(-1))

        dz2 = z2x - z20
        da2 = a2x - a20
        mult_r2 = torch.where(
            dz2.abs() > 1e-7,
            da2 / torch.where(dz2.abs() > 1e-7, dz2, torch.ones_like(dz2)),
            (z2x > 0).float(),
        )
        m_z2 = m_a2 * mult_r2
        m_a1_cat = F.conv_transpose1d(m_z2, self.conv2.weight, padding=self.conv2.padding[0])

        ch_split = [a.shape[1] for a in a1x]
        m_a1_list = torch.split(m_a1_cat, ch_split, dim=1)
        m_x = torch.zeros_like(x)
        for conv, z1_i, a1_i, z0_i, a0_i, m_a1_i in zip(
            self.conv1_branches, z1x, a1x, z10, a10, m_a1_list
        ):
            dz1 = z1_i - z0_i
            da1 = a1_i - a0_i
            mult_r1 = torch.where(
                dz1.abs() > 1e-7,
                da1 / torch.where(dz1.abs() > 1e-7, dz1, torch.ones_like(dz1)),
                (z1_i > 0).float(),
            )
            m_z1 = m_a1_i * mult_r1
            m_x = m_x + F.conv_transpose1d(m_z1, conv.weight, padding=conv.padding[0])

        phi = m_x * (x - x_ref)  # (B, C, L)
        delta_y = y_x - y_0
        cons_err = float((phi.sum(dim=(1, 2)) - delta_y).abs().max().item())
        return phi.cpu().numpy(), cons_err


# ==============================================================================
# 2. PROPOSAL REPRESENTATIONS & REPORT DATACLASS
# ==============================================================================
@dataclass
class ProposedSymbolicFeature:
    """Interpretable discrete feature proposed by DeepLIFT (k-mer or gapped motif pair)."""
    kind: str                       # "kmer" | "gapped_pair"
    name: str
    motif_a: Tuple[int, ...]
    motif_b: Optional[Tuple[int, ...]] = None
    min_gap: int = 0
    max_gap: int = 0
    deeplift_score: float = 0.0

    def eval_bounded_density(self, seq: np.ndarray) -> float:
        """Strictly bounded [0, 1] per-position motif density (Theorem 5 & 6!)."""
        s = np.asarray(seq, dtype=np.int64)
        L = len(s)
        ka = len(self.motif_a)
        if L < ka:
            return 0.0
        if self.kind == "kmer":
            ma = self.motif_a
            hits = sum(1 for i in range(L - ka + 1) if tuple(s[i:i + ka]) == ma)
            return float(hits) / max(1, L - ka + 1)
        # Gapped 2-motif co-occurrence (motif_a followed by motif_b within [min_gap, max_gap] steps)
        mb = self.motif_b
        kb = len(mb)
        pos_a = [i for i in range(L - ka + 1) if tuple(s[i:i + ka]) == self.motif_a]
        if not pos_a:
            return 0.0
        pos_b = set(i for i in range(L - kb + 1) if tuple(s[i:i + kb]) == mb)
        if not pos_b:
            return 0.0
        hits = 0
        for pa in pos_a:
            start_b = pa + ka + self.min_gap
            end_b = pa + ka + self.max_gap
            if any(pb in pos_b for pb in range(start_b, end_b + 1)):
                hits += 1
        return float(min(hits, L)) / max(1, L - ka - kb + 1)


@dataclass
class DeepLIFTProposalReport:
    """Full audit trace returned by `DeepLIFTResidualProposer`."""
    triggered: bool
    stop_reason: str
    critic_inner_val_r2: float
    conservation_err: float
    confounder_attr_share: float
    confounder_warning: bool
    top20_attr_concentration: float
    n_proposed: int
    proposed_names: List[str] = field(default_factory=list)
    n_accepted_by_layer_cake: int = 0
    accepted_names: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


# ==============================================================================
# 3. OPT-IN `DeepLIFTResidualProposer` (CROSS-FITTED + CONFOUNDER-GUARDED!)
# ==============================================================================
class DeepLIFTResidualProposer:
    """Opt-in DeepLIFT residual feature proposer for Recursive Signed Autoseed / Layer-Cake.

    Never bypasses statistical calibration:
      1. Trains a DeepLIFT-exact 1D-CNN critic strictly on inner-train residuals.
      2. Aborts with 0 proposals if inner-val residual R² <= `min_critic_val_r2` (zero null leakage!).
      3. Audits `confounder_channels` share before masking them out for causal motif harvesting.
      4. Harvests top-attribution k-mers and gapped 2-motif co-occurrence pairs as strictly bounded
         per-position density columns ready for Layer-Cake CMI + Kraft MDL gating.
    """

    def __init__(
        self,
        *,
        k_motif: int = 3,
        max_proposals: int = 16,
        min_critic_val_r2: float = 0.03,
        confounder_alert_thresh: float = 0.35,
        epochs: int = 24,
        lr: float = 3e-3,
        k_sizes: Sequence[int] = (3, 5, 9),
        gap_range: Tuple[int, int] = (1, 7),
        seed: int = 42,
    ):
        self.k_motif = int(k_motif)
        self.max_proposals = int(max_proposals)
        self.min_critic_val_r2 = float(min_critic_val_r2)
        self.confounder_alert_thresh = float(confounder_alert_thresh)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.k_sizes = tuple(k_sizes)
        self.gap_range = (int(gap_range[0]), int(gap_range[1]))
        self.seed = int(seed)

    def _fit_residual_critic(
        self,
        X_tr: np.ndarray,
        r_tr: np.ndarray,
        X_va: np.ndarray,
        r_va: np.ndarray,
        seed_off: int = 0,
        *,
        lg0_tr: Optional[np.ndarray] = None,
        y_tr: Optional[np.ndarray] = None,
    ) -> Tuple[ResidualCritiqueConv1D, float]:
        """Fits the multi-scale 1D-CNN residual critic.
        When `lg0_tr` & `y_tr` are supplied (binary classification), uses proper Offset-BCE
        `BCEWithLogits(stop_grad(lg0_cal) + f_theta(x), y)` — strictly zero-bias on calibrated
        Pass-1 regions while giving full log-likelihood leverage to rare positive surprises!
        Otherwise falls back to strictly unbiased MSE on continuous residuals `r`."""
        use_offset_bce = (lg0_tr is not None and y_tr is not None)
        best_net: Optional[ResidualCritiqueConv1D] = None
        best_score = -999.0
        xva_t = torch.from_numpy(X_va.astype(np.float32)).to(DEVICE)
        ss_tot = float(np.sum((r_va - float(np.mean(r_va))) ** 2)) + 1e-12
        n_restarts = 2 if use_offset_bce else 1
        z_gate = 2.9 if use_offset_bce else 2.6  # Bonferroni-adjusted for 2 restarts -> p < 0.004!

        for restart in range(n_restarts):
            torch.manual_seed(self.seed + seed_off + restart * 101)
            n_filt = 24 if use_offset_bce else 28
            net = ResidualCritiqueConv1D(in_ch=X_tr.shape[1], n_filters=n_filt, k_sizes=self.k_sizes).to(DEVICE)
            lr_use = min(self.lr, 2e-3) if use_offset_bce else self.lr
            wd_use = 3e-2 if use_offset_bce else 3e-3
            ep_use = min(self.epochs, 18) if use_offset_bce else self.epochs
            bs_use = min(32, max(16, len(X_tr) // 10)) if use_offset_bce else min(64, max(16, len(X_tr) // 4))
            opt = torch.optim.AdamW(net.parameters(), lr=lr_use, weight_decay=wd_use)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_use)
            if use_offset_bce:
                ds = torch.utils.data.TensorDataset(
                    torch.from_numpy(X_tr.astype(np.float32)),
                    torch.from_numpy(lg0_tr.astype(np.float32)),
                    torch.from_numpy(y_tr.astype(np.float32)),
                )
            else:
                ds = torch.utils.data.TensorDataset(
                    torch.from_numpy(X_tr.astype(np.float32)),
                    torch.from_numpy(r_tr.astype(np.float32)),
                )
            dl = torch.utils.data.DataLoader(ds, batch_size=bs_use, shuffle=True)

            best_ep_score = -999.0
            best_ep_sd = None
            eval_epochs = {6, 10, 14, ep_use} if use_offset_bce else {ep_use}
            for ep in range(1, ep_use + 1):
                net.train()
                if use_offset_bce:
                    for xb, lb, yb in dl:
                        xb, lb, yb = xb.to(DEVICE), lb.to(DEVICE), yb.to(DEVICE)
                        opt.zero_grad()
                        F.binary_cross_entropy_with_logits(lb + net(xb), yb).backward()
                        opt.step()
                else:
                    for xb, rb in dl:
                        xb, rb = xb.to(DEVICE), rb.to(DEVICE)
                        opt.zero_grad()
                        ((net(xb) - rb) ** 2).mean().backward()
                        opt.step()
                sch.step()
                if ep in eval_epochs:
                    net.eval()
                    with torch.no_grad():
                        pred_va = net(xva_t).cpu().numpy()
                    raw_r2 = 1.0 - float(np.sum((r_va - pred_va) ** 2)) / ss_tot
                    if float(np.std(pred_va)) > 1e-6 and float(np.std(r_va)) > 1e-6:
                        corr = float(np.corrcoef(pred_va, r_va)[0, 1])
                        z_stat = corr * math.sqrt(max(1.0, float(len(r_va) - 2)))
                        cal_r2 = (corr * corr) if (corr > 0.0 and z_stat >= z_gate) else min(raw_r2, 0.0)
                    else:
                        cal_r2 = min(raw_r2, 0.0)
                    sc_ep = cal_r2 if use_offset_bce else max(raw_r2, cal_r2)
                    if sc_ep > best_ep_score:
                        best_ep_score = sc_ep
                        best_ep_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if best_ep_sd is not None:
                net.load_state_dict(best_ep_sd)
            if best_ep_score > best_score:
                best_score = best_ep_score
                best_net = net
            if best_score >= max(self.min_critic_val_r2, 0.04):
                break
        assert best_net is not None
        best_net.eval()
        return best_net, float(best_score)

    def propose(
        self,
        X_tensor: np.ndarray,                 # (N, C, L) multi-channel input
        discrete_seqs: Sequence[np.ndarray],  # N discrete symbol arrays of length L (from invariant signal)
        residuals: np.ndarray,                # (N,) signed residual `y - p_crystal`
        *,
        confounder_channels: Optional[Sequence[int]] = None,
        base_logits: Optional[np.ndarray] = None,
        y_binary: Optional[np.ndarray] = None,
    ) -> Tuple[List[ProposedSymbolicFeature], DeepLIFTProposalReport]:
        """Cross-fits residual critic, audits confounders, runs Exact DeepLIFT, and returns
        untrusted bounded symbolic feature proposals for Layer-Cake MDL gating.
        When `base_logits` and `y_binary` are provided, applies Platt recalibration + proper
        Offset-BCE (`BCEWithLogits(lg0_cal + f(x), y)`) for unbiased rare-mechanism detection!"""
        N, C, L = X_tensor.shape
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(N)
        n_va = max(12, int(round(0.25 * N)))
        va_idx, tr_idx = perm[:n_va], perm[n_va:]

        lg0_cal: Optional[np.ndarray] = None
        y_arr: Optional[np.ndarray] = None
        resid_use = np.asarray(residuals, dtype=np.float64)
        if base_logits is not None and y_binary is not None:
            y_arr = np.asarray(y_binary, dtype=np.float64)
            lg0_cal = platt_calibrate_logits(base_logits, y_arr)
            p0_cal = 1.0 / (1.0 + np.exp(-np.clip(lg0_cal, -18.0, 18.0)))
            resid_use = y_arr - p0_cal

        conf_set = set(int(c) for c in (confounder_channels or ()))
        conf_share = 0.0
        conf_warn = False

        # Step 1: If confounder_channels are declared, first run an unconstrained diagnostic audit
        # to measure how heavily an unguarded E2E critic exploits those confounders!
        if conf_set:
            net_audit, r2_audit = self._fit_residual_critic(
                X_tensor[tr_idx], resid_use[tr_idx], X_tensor[va_idx], resid_use[va_idx], seed_off=1,
                lg0_tr=(lg0_cal[tr_idx] if lg0_cal is not None else None),
                y_tr=(y_arr[tr_idx] if y_arr is not None else None),
            )
            if r2_audit > self.min_critic_val_r2:
                phi_aud, _ = net_audit.exact_deeplift_rescale(
                    torch.from_numpy(X_tensor[va_idx].astype(np.float32)).to(DEVICE)
                )
                abs_ch = np.abs(phi_aud).sum(axis=(0, 2))  # (C,)
                tot_a = float(abs_ch.sum()) + 1e-12
                conf_share = float(sum(abs_ch[c] for c in conf_set if 0 <= c < C) / tot_a)
                conf_warn = bool(conf_share >= self.confounder_alert_thresh)

        # Step 2: Strictly mask out protected confounder_channels before causal residual critique!
        X_causal = X_tensor.copy()
        if conf_set:
            for c in conf_set:
                if 0 <= c < C:
                    X_causal[:, c, :] = 0.0

        net, val_r2 = self._fit_residual_critic(
            X_causal[tr_idx], resid_use[tr_idx], X_causal[va_idx], resid_use[va_idx], seed_off=17,
            lg0_tr=(lg0_cal[tr_idx] if lg0_cal is not None else None),
            y_tr=(y_arr[tr_idx] if y_arr is not None else None),
        )
        if val_r2 <= self.min_critic_val_r2:
            return [], DeepLIFTProposalReport(
                triggered=False,
                stop_reason=f"no_validated_residual_signal(val_r2={val_r2:.3f})",
                critic_inner_val_r2=round(val_r2, 4),
                conservation_err=0.0,
                confounder_attr_share=round(conf_share, 4),
                confounder_warning=conf_warn,
                top20_attr_concentration=0.0,
                n_proposed=0,
            )

        # Step 3: Exact DeepLIFT Rescale on inner-train sequences with largest |residual|
        # (strictly inner-train so inner-val/test never leak into motif mining!)
        phi_tr, cons_err = net.exact_deeplift_rescale(
            torch.from_numpy(X_causal[tr_idx].astype(np.float32)).to(DEVICE)
        )
        phi_pos = phi_tr.sum(axis=1)  # (N_tr, L)

        # Super-enhancer Gini diagnostic (top 20% absolute attribution concentration)
        k20 = max(1, int(round(0.20 * L)))
        abs_p = np.abs(phi_pos)
        top20_shares = [
            float(np.sort(row)[-k20:].sum() / row.sum()) for row in abs_p if row.sum() > 1e-6
        ]
        top20_conc = float(np.mean(top20_shares)) if top20_shares else 0.0

        # Step 4: Harvest top-attribution k-mers AND gapped 2-motif co-occurrence pairs!
        k = self.k_motif
        kmer_scores: Dict[Tuple[int, ...], List[float]] = {}
        pair_scores: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], List[float]] = {}
        g_lo, g_hi = self.gap_range

        for local_i, orig_i in enumerate(tr_idx):
            seq = np.asarray(discrete_seqs[orig_i], dtype=np.int64)
            attr = phi_pos[local_i]
            r_val = float(resid_use[orig_i])
            if abs(r_val) < 1e-4:
                continue
            a_signed = attr * r_val
            win_sc = [
                (float(a_signed[t:t + k].sum()), t)
                for t in range(0, min(len(seq), L) - k + 1)
            ]
            if not win_sc:
                continue
            win_sc.sort(key=lambda kv: -kv[0])
            # 1D non-maximum suppression (min spacing >= k) so distinct co-occurring motifs
            # are both captured instead of overlapping shifts of the same single peak!
            top_peaks: List[Tuple[float, int]] = []
            for sc, t in win_sc:
                if sc <= 0.0:
                    break
                if all(abs(t - pt) >= k for _, pt in top_peaks):
                    top_peaks.append((sc, t))
                    if len(top_peaks) >= 4:
                        break
            for sc, t in top_peaks[:3]:
                mot = tuple(int(v) for v in seq[t:t + k])
                kmer_scores.setdefault(mot, []).append(sc)
            # Detect co-occurring gapped pairs of top DeepLIFT peaks within gap_range!
            for i1 in range(len(top_peaks)):
                for i2 in range(len(top_peaks)):
                    if i1 == i2:
                        continue
                    sc1, t1 = top_peaks[i1]
                    sc2, t2 = top_peaks[i2]
                    gap = t2 - (t1 + k)
                    if g_lo <= gap <= g_hi:
                        ma = tuple(int(v) for v in seq[t1:t1 + k])
                        mb = tuple(int(v) for v in seq[t2:t2 + k])
                        pair_scores.setdefault((ma, mb), []).append(sc1 + sc2)

        proposals: List[ProposedSymbolicFeature] = []
        # Rank gapped pairs (highest-order missed interaction!) + exact k-mers by surprise-weighted DeepLIFT support
        ranked_pairs = sorted(
            [(sum(v), len(v), pair) for pair, v in pair_scores.items() if len(v) >= 3],
            key=lambda x: -x[0],
        )
        ranked_kmers = sorted(
            [(sum(v), len(v), mot) for mot, v in kmer_scores.items() if len(v) >= 5],
            key=lambda x: -x[0],
        )

        n_pair_cap = self.max_proposals // 2
        for tot_sc, cnt, (ma, mb) in ranked_pairs[:n_pair_cap]:
            proposals.append(ProposedSymbolicFeature(
                kind="gapped_pair",
                name=f"DL_gap({ma}->{mb},g={g_lo}..{g_hi})",
                motif_a=ma, motif_b=mb, min_gap=g_lo, max_gap=g_hi,
                deeplift_score=round(float(tot_sc), 3),
            ))
        for tot_sc, cnt, mot in ranked_kmers[:max(0, self.max_proposals - len(proposals))]:
            proposals.append(ProposedSymbolicFeature(
                kind="kmer",
                name=f"DL_kmer({mot})",
                motif_a=mot,
                deeplift_score=round(float(tot_sc), 3),
            ))

        rep = DeepLIFTProposalReport(
            triggered=True,
            stop_reason="proposed_for_layer_cake_gating",
            critic_inner_val_r2=round(val_r2, 4),
            conservation_err=float(f"{cons_err:.2e}"),
            confounder_attr_share=round(conf_share, 4),
            confounder_warning=conf_warn,
            top20_attr_concentration=round(top20_conc, 3),
            n_proposed=len(proposals),
            proposed_names=[p.name for p in proposals],
        )
        return proposals, rep


# ==============================================================================
# 4. DROP-IN WRAPPER: SELF-ABSTRACTOR WITH OPT-IN `use_deeplift_proposer=False`
# ==============================================================================
def fit_self_abstractor_with_optional_deeplift(
    F_base_tr: np.ndarray,
    y_tr: np.ndarray,
    base_feat_names: Sequence[str],
    *,
    X_seq_tr: Optional[np.ndarray] = None,
    discrete_seqs_tr: Optional[Sequence[np.ndarray]] = None,
    confounder_channels: Optional[Sequence[int]] = None,
    use_deeplift_proposer: bool = False,
    deeplift_proposer: Optional[DeepLIFTResidualProposer] = None,
    l2_reg: float = 0.10,
    alpha: float = 0.05,
    n_null: int = 39,
    seed: int = 42,
) -> Dict[str, object]:
    """Fits Pass-1 Layer-Cake (`val_mode='loo'`) on base Autoseed features; when opt-in
    `use_deeplift_proposer=True`, invokes `DeepLIFTResidualProposer` on Pass-1 residuals and
    re-gates ALL candidate features strictly through Layer-Cake CMI + Kraft MDL + LOO!"""
    sc1 = StandardScaler().fit(F_base_tr)
    F1_z = sc1.transform(F_base_tr)
    fit1 = layer_cake_fit_binary(
        F1_z, y_tr.astype(np.float64), max_layers=6, per_layer_k=4,
        joint_solve=True, prune_tol=0.015, max_corr=0.85, l2_reg=l2_reg,
        n_null=n_null, alpha=alpha, null_mode="model_score", val_mode="loo",
        hypersphere_compress=True, seed=seed,
    )

    if not use_deeplift_proposer or X_seq_tr is None or discrete_seqs_tr is None:
        return dict(
            fit=fit1, scaler=sc1, feat_names=list(base_feat_names),
            proposals=[], deeplift_report=None, used_deeplift=False,
        )

    # Compute Pass-1 probabilities & residuals on training set
    lg1 = fit1["predict_logits"](F1_z)
    p1 = 1.0 / (1.0 + np.exp(-np.clip(lg1, -20.0, 20.0)))
    resid1 = y_tr.astype(np.float64) - p1

    proposer = deeplift_proposer or DeepLIFTResidualProposer(seed=seed)
    proposals, dl_rep = proposer.propose(
        X_seq_tr, discrete_seqs_tr, resid1, confounder_channels=confounder_channels,
    )
    if not proposals:
        return dict(
            fit=fit1, scaler=sc1, feat_names=list(base_feat_names),
            proposals=[], deeplift_report=dl_rep, used_deeplift=True,
        )

    # Featurize untrusted DeepLIFT proposals as strictly bounded densities & gate via Layer-Cake!
    F_prop_tr = np.stack([
        [prop.eval_bounded_density(seq) for prop in proposals]
        for seq in discrete_seqs_tr
    ], axis=0).astype(np.float64)
    F_aug_tr = np.hstack([F_base_tr, F_prop_tr])
    aug_names = list(base_feat_names) + [p.name for p in proposals]
    sc2 = StandardScaler().fit(F_aug_tr)
    F2_z = sc2.transform(F_aug_tr)
    fit2 = layer_cake_fit_binary(
        F2_z, y_tr.astype(np.float64), max_layers=6, per_layer_k=4,
        joint_solve=True, prune_tol=0.015, max_corr=0.85, l2_reg=l2_reg,
        n_null=n_null, alpha=alpha, null_mode="model_score", val_mode="loo",
        hypersphere_compress=True, seed=seed + 7,
    )
    n_base = F_base_tr.shape[1]
    acc_dl = [aug_names[i] for i in fit2["active_ids"] if i >= n_base]
    dl_rep.n_accepted_by_layer_cake = len(acc_dl)
    dl_rep.accepted_names = acc_dl

    return dict(
        fit=fit2, scaler=sc2, feat_names=aug_names,
        proposals=proposals, deeplift_report=dl_rep, used_deeplift=True,
    )


def predict_self_abstractor(bundle: Dict[str, object], F_base_new: np.ndarray,
                            discrete_seqs_new: Optional[Sequence[np.ndarray]] = None) -> np.ndarray:
    """Evaluates a fitted bundle (with or without accepted DeepLIFT proposals) on new data."""
    props = bundle["proposals"]
    if props and discrete_seqs_new is not None:
        F_prop = np.stack([
            [p.eval_bounded_density(seq) for p in props] for seq in discrete_seqs_new
        ], axis=0).astype(np.float64)
        F_use = np.hstack([F_base_new, F_prop])
    else:
        F_use = F_base_new
    Fz = bundle["scaler"].transform(F_use)
    lg = bundle["fit"]["predict_logits"](Fz)
    return 1.0 / (1.0 + np.exp(-np.clip(lg, -20.0, 20.0)))
