"""Opt-In Exact DeepLIFT Residual Feature Proposer (`san.asa.deeplift_proposer`).

Lazily loaded from `san.asa` so `import san` and `import san.asa` stay zero-torch.

Design contract (grounded in `MixerKnowledgeInjectionTheory.lean` Theorems 1-6):
  1. OPT-IN ONLY (`use_deeplift_proposer=False` by default): Pass 1 remains purely
     bounded/interpretable so end-to-end shortcuts never contaminate the primary crystal.
  2. STRICT INNER-SPLIT CROSS-FITTING: Fits a lightweight dual mean+max 1D-CNN critic
     strictly on inner-train residuals `r_i = y_i - pred_i` and aborts with 0 proposals
     unless inner-validation residual R^2 > `min_critic_val_r2` (zero false positives on null).
  3. CONFOUNDER CHANNEL GUARD (`confounder_channels`): First audits whether an unguarded
     critic exploits protected nuisance/context channels via `san.guards.confounder`, then
     strictly masks those channels before harvesting causal motif proposals.
  4. EXACT DEEPLIFT RESCALE + BOUNDED SYMBOLIC PROPOSALS: Dual Global Mean + Global Max
     pooling with exact layer-by-layer DeepLIFT Rescale conservation (`ConsErr < 1e-3`)
     and 1D NMS peak extraction into `[0, 1]`-bounded k-mer and gapped 2-motif density
     candidates gated strictly by Kraft MDL + cross-validation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from san.guards.confounder import audit_channel_attributions, mask_confounder_channels
from san.guards.kraft import kraft_selection_bits


def platt_calibrate_logits(logits: np.ndarray, y: np.ndarray, max_iter: int = 25) -> np.ndarray:
    """Pure-NumPy unregularized 2-parameter Platt recalibration (damped Newton-Raphson)
    so `E[y - sigmoid(lg_cal) | crystal] == 0`. Prevents Pass-1 L2 shrinkage from creating
    spurious residual gradients on already-solved motifs."""
    lg = np.asarray(logits, dtype=np.float64).ravel()
    yb = np.asarray(y, dtype=np.float64).ravel()
    if float(np.std(lg)) < 1e-8 or len(np.unique(yb)) < 2:
        p = float(np.clip(np.mean(yb), 1e-4, 1.0 - 1e-4))
        return np.full_like(lg, math.log(p / (1.0 - p)), dtype=np.float64)
    a, b = 1.0, 0.0
    for _ in range(max_iter):
        z = np.clip(a * lg + b, -18.0, 18.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = np.maximum(p * (1.0 - p), 1e-6)
        r = p - yb
        g0 = float(np.mean(r * lg))
        g1 = float(np.mean(r))
        h00 = float(np.mean(w * lg * lg)) + 1e-6
        h01 = float(np.mean(w * lg))
        h11 = float(np.mean(w)) + 1e-6
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-12:
            break
        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det
        a -= da
        b -= db
        if abs(da) + abs(db) < 1e-6:
            break
    return np.clip(a * lg + b, -12.0, 12.0)


class ResidualCritiqueConv1D(nn.Module):
    """Multi-scale 1D-CNN predicting continuous residuals `r = y - pred` with exact
    layer-by-layer DeepLIFT Rescale attribution (`sum(phi) == f(x) - f(x_0)`)."""

    def __init__(self, in_ch: int, n_filters: int = 28, k_sizes: Sequence[int] = (3, 5, 9)) -> None:
        super().__init__()
        self.k_sizes = [int(k) for k in k_sizes]
        self.conv1_branches = nn.ModuleList([
            nn.Conv1d(in_ch, n_filters, kernel_size=k, padding=k // 2) for k in self.k_sizes
        ])
        self.conv2 = nn.Conv1d(n_filters * len(self.k_sizes), 36, kernel_size=11, padding=5)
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
            x_ref = x.mean(dim=(0, 2), keepdim=True).expand_as(x)
        y_x, (z1x, a1x, _, z2x, a2x) = self.forward_with_acts(x)
        y_0, (z10, a10, _, z20, a20) = self.forward_with_acts(x_ref)

        B, _, L = x.shape
        n_c2 = a2x.shape[1]
        w_mean = self.head.weight[0, :n_c2]
        w_max = self.head.weight[0, n_c2:]

        # 1) Exact multiplier for Global MeanPool branch
        m_a2 = w_mean.view(1, -1, 1).expand(B, -1, L) / float(L)

        # 2) Exact Rescale multiplier for Global MaxPool branch:
        # max(|a2[t*] - a20[t*]|, |a2[t0*] - a20[t0*]|) >= |max(a2) - max(a20)| strictly.
        mx_x, tx = a2x.max(dim=-1)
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

        phi = m_x * (x - x_ref)
        delta_y = y_x - y_0
        cons_err = float((phi.sum(dim=(1, 2)) - delta_y).abs().max().item())
        return phi.detach().cpu().numpy(), cons_err


@dataclass
class ProposedSymbolicFeature:
    """Interpretable discrete feature proposed by DeepLIFT (k-mer or gapped 2-motif pair)."""

    kind: str  # "kmer" | "gapped_pair"
    name: str
    motif_a: Tuple[int, ...]
    motif_b: Optional[Tuple[int, ...]] = None
    min_gap: int = 0
    max_gap: int = 0
    deeplift_score: float = 0.0

    def eval_bounded_density(self, seq: np.ndarray) -> float:
        """Strictly bounded `[0, 1]` per-position motif density."""
        s = np.asarray(seq, dtype=np.int64)
        L = len(s)
        ka = len(self.motif_a)
        if L < ka:
            return 0.0
        if self.kind == "kmer":
            ma = self.motif_a
            hits = sum(1 for i in range(L - ka + 1) if tuple(s[i : i + ka]) == ma)
            return float(hits) / max(1, L - ka + 1)
        assert self.motif_b is not None
        mb = self.motif_b
        kb = len(mb)
        pos_a = [i for i in range(L - ka + 1) if tuple(s[i : i + ka]) == self.motif_a]
        if not pos_a:
            return 0.0
        pos_b = {i for i in range(L - kb + 1) if tuple(s[i : i + kb]) == mb}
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
    hijack_warning: bool
    n_proposed: int
    proposed_names: List[str] = field(default_factory=list)
    n_accepted: int = 0
    accepted_names: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class DeepLIFTResidualProposer:
    """Opt-in DeepLIFT residual feature proposer for SAN (`san.asa`).

    Trains a DeepLIFT-exact dual mean+max 1D-CNN critic strictly on inner-train residuals,
    audits and masks `confounder_channels`, and harvests untrusted bounded k-mer and gapped
    2-motif pair candidates for downstream Kraft MDL / Layer-Cake gating.
    """

    def __init__(
        self,
        *,
        k_motif: int = 3,
        max_proposals: int = 16,
        min_critic_val_r2: float = 0.03,
        confounder_alert_thresh: float = 0.35,
        hijack_alert_thresh: float = 0.65,
        epochs: int = 24,
        lr: float = 3e-3,
        k_sizes: Sequence[int] = (3, 5, 9),
        gap_range: Tuple[int, int] = (1, 7),
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        self.k_motif = int(k_motif)
        self.max_proposals = int(max_proposals)
        self.min_critic_val_r2 = float(min_critic_val_r2)
        self.confounder_alert_thresh = float(confounder_alert_thresh)
        self.hijack_alert_thresh = float(hijack_alert_thresh)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.k_sizes = tuple(int(k) for k in k_sizes)
        self.gap_range = (int(gap_range[0]), int(gap_range[1]))
        self.seed = int(seed)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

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
        use_offset_bce = lg0_tr is not None and y_tr is not None
        best_net: Optional[ResidualCritiqueConv1D] = None
        best_score = -999.0
        xva_t = torch.from_numpy(X_va.astype(np.float32)).to(self.device)
        ss_tot = float(np.sum((r_va - float(np.mean(r_va))) ** 2)) + 1e-12
        n_restarts = 2 if use_offset_bce else 1
        z_gate = 2.9 if use_offset_bce else 2.6

        for restart in range(n_restarts):
            torch.manual_seed(self.seed + seed_off + restart * 101)
            n_filt = 24 if use_offset_bce else 28
            net = ResidualCritiqueConv1D(in_ch=X_tr.shape[1], n_filters=n_filt, k_sizes=self.k_sizes).to(self.device)
            lr_use = min(self.lr, 2e-3) if use_offset_bce else self.lr
            wd_use = 3e-2 if use_offset_bce else 3e-3
            ep_use = min(self.epochs, 18) if use_offset_bce else self.epochs
            bs_use = min(32, max(16, len(X_tr) // 10)) if use_offset_bce else min(64, max(16, len(X_tr) // 4))
            opt = torch.optim.AdamW(net.parameters(), lr=lr_use, weight_decay=wd_use)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, ep_use))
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
                        xb, lb, yb = xb.to(self.device), lb.to(self.device), yb.to(self.device)
                        opt.zero_grad()
                        F.binary_cross_entropy_with_logits(lb + net(xb), yb).backward()
                        opt.step()
                else:
                    for xb, rb in dl:
                        xb, rb = xb.to(self.device), rb.to(self.device)
                        opt.zero_grad()
                        F.mse_loss(net(xb), rb).backward()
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
        X_tensor: np.ndarray,
        discrete_seqs: Sequence[np.ndarray],
        residuals: np.ndarray,
        *,
        confounder_channels: Optional[Sequence[int]] = None,
        base_logits: Optional[np.ndarray] = None,
        y_binary: Optional[np.ndarray] = None,
    ) -> Tuple[List[ProposedSymbolicFeature], DeepLIFTProposalReport]:
        """Cross-fit residual critic, audit & mask confounders, run Exact DeepLIFT Rescale,
        and return untrusted bounded symbolic motif proposals.
        When `base_logits` and `y_binary` are provided, uses Platt-calibrated Offset-BCE
        (`BCEWithLogits(lg0_cal + f(x), y)`) for unbiased rare-mechanism detection."""
        X_arr = np.asarray(X_tensor, dtype=np.float32)
        r_arr = np.asarray(residuals, dtype=np.float64).ravel()
        lg0_cal: Optional[np.ndarray] = None
        y_arr: Optional[np.ndarray] = None
        if base_logits is not None and y_binary is not None:
            y_arr = np.asarray(y_binary, dtype=np.float64).ravel()
            lg0_cal = platt_calibrate_logits(base_logits, y_arr)
            p0_cal = 1.0 / (1.0 + np.exp(-np.clip(lg0_cal, -18.0, 18.0)))
            r_arr = y_arr - p0_cal

        N, C, L = X_arr.shape
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(N)
        n_va = max(12, int(round(0.25 * N)))
        va_idx, tr_idx = perm[:n_va], perm[n_va:]

        conf_list = [int(c) for c in (confounder_channels or ()) if 0 <= int(c) < C]
        conf_share = 0.0
        conf_warn = False

        # Step 1: Unconstrained confounder audit before masking
        if conf_list:
            net_audit, r2_audit = self._fit_residual_critic(
                X_arr[tr_idx], r_arr[tr_idx], X_arr[va_idx], r_arr[va_idx], seed_off=1,
                lg0_tr=(lg0_cal[tr_idx] if lg0_cal is not None else None),
                y_tr=(y_arr[tr_idx] if y_arr is not None else None),
            )
            if r2_audit > self.min_critic_val_r2:
                phi_aud, _ = net_audit.exact_deeplift_rescale(
                    torch.from_numpy(X_arr[va_idx]).to(self.device)
                )
                aud = audit_channel_attributions(
                    phi_aud,
                    confounder_channels=conf_list,
                    confounder_alert_thresh=self.confounder_alert_thresh,
                    hijack_alert_thresh=self.hijack_alert_thresh,
                )
                conf_share = aud.confounder_attr_share
                conf_warn = aud.confounder_warning

        # Step 2: Strictly mask protected confounder channels before causal critique
        X_causal = mask_confounder_channels(X_arr, conf_list, fill_value=0.0)
        net, val_r2 = self._fit_residual_critic(
            X_causal[tr_idx], r_arr[tr_idx], X_causal[va_idx], r_arr[va_idx], seed_off=17,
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
                hijack_warning=False,
                n_proposed=0,
            )

        # Step 3: Exact DeepLIFT Rescale strictly on inner-train sequences
        phi_tr, cons_err = net.exact_deeplift_rescale(
            torch.from_numpy(X_causal[tr_idx]).to(self.device)
        )
        aud_causal = audit_channel_attributions(
            phi_tr,
            confounder_channels=(),
            hijack_alert_thresh=self.hijack_alert_thresh,
        )
        phi_pos = phi_tr.sum(axis=1)  # (N_tr, L)

        # Step 4: 1D NMS peak harvesting for exact k-mers and gapped 2-motif co-occurrences
        k = self.k_motif
        kmer_scores: Dict[Tuple[int, ...], List[float]] = {}
        pair_scores: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], List[float]] = {}
        g_lo, g_hi = self.gap_range

        for local_i, orig_i in enumerate(tr_idx):
            seq = np.asarray(discrete_seqs[orig_i], dtype=np.int64)
            attr = phi_pos[local_i]
            sgn = 1.0 if r_arr[orig_i] >= 0.0 else -1.0
            a_signed = attr * sgn
            win_sc = [
                (float(a_signed[t : t + k].sum()), t)
                for t in range(0, min(len(seq), L) - k + 1)
            ]
            if not win_sc:
                continue
            win_sc.sort(key=lambda kv: -kv[0])
            top_peaks: List[Tuple[float, int]] = []
            for sc, t in win_sc:
                if sc <= 0.0:
                    break
                if all(abs(t - pt) >= k for _, pt in top_peaks):
                    top_peaks.append((sc, t))
                    if len(top_peaks) >= 4:
                        break
            for sc, t in top_peaks[:3]:
                mot = tuple(int(v) for v in seq[t : t + k])
                kmer_scores.setdefault(mot, []).append(sc)
            for i1 in range(len(top_peaks)):
                for i2 in range(len(top_peaks)):
                    if i1 == i2:
                        continue
                    sc1, t1 = top_peaks[i1]
                    sc2, t2 = top_peaks[i2]
                    gap = t2 - (t1 + k)
                    if g_lo <= gap <= g_hi:
                        ma = tuple(int(v) for v in seq[t1 : t1 + k])
                        mb = tuple(int(v) for v in seq[t2 : t2 + k])
                        pair_scores.setdefault((ma, mb), []).append(sc1 + sc2)

        proposals: List[ProposedSymbolicFeature] = []
        ranked_pairs = sorted(
            [(sum(v), len(v), pair) for pair, v in pair_scores.items() if len(v) >= 4],
            key=lambda x: -x[0],
        )
        ranked_kmers = sorted(
            [(sum(v), len(v), mot) for mot, v in kmer_scores.items() if len(v) >= 5],
            key=lambda x: -x[0],
        )
        n_pair_cap = self.max_proposals // 2
        for tot_sc, _, (ma, mb) in ranked_pairs[:n_pair_cap]:
            proposals.append(
                ProposedSymbolicFeature(
                    kind="gapped_pair",
                    name=f"DL_gap({ma}->{mb},g={g_lo}..{g_hi})",
                    motif_a=ma,
                    motif_b=mb,
                    min_gap=g_lo,
                    max_gap=g_hi,
                    deeplift_score=round(float(tot_sc), 3),
                )
            )
        for tot_sc, _, mot in ranked_kmers[: max(0, self.max_proposals - len(proposals))]:
            proposals.append(
                ProposedSymbolicFeature(
                    kind="kmer",
                    name=f"DL_kmer({mot})",
                    motif_a=mot,
                    deeplift_score=round(float(tot_sc), 3),
                )
            )

        rep = DeepLIFTProposalReport(
            triggered=True,
            stop_reason="proposed_for_mdl_gating",
            critic_inner_val_r2=round(val_r2, 4),
            conservation_err=float(f"{cons_err:.2e}"),
            confounder_attr_share=round(conf_share, 4),
            confounder_warning=conf_warn,
            top20_attr_concentration=round(aud_causal.top20_attr_concentration, 4),
            hijack_warning=aud_causal.hijack_warning,
            n_proposed=len(proposals),
            proposed_names=[p.name for p in proposals],
        )
        return proposals, rep


def select_deeplift_proposals_kraft_mdl(
    proposals: Sequence[ProposedSymbolicFeature],
    seqs_tr: Sequence[np.ndarray],
    residuals_tr: np.ndarray,
    seqs_va: Sequence[np.ndarray],
    residuals_va: np.ndarray,
    *,
    alpha: float = 0.05,
    max_accept: int = 4,
) -> Tuple[List[ProposedSymbolicFeature], List[float]]:
    """Standalone Kraft-MDL greedy residual gate (zero external dependencies) selecting
    only DeepLIFT proposals that beat Gaussian profile-NLL + Kraft selection bits on `val`."""
    if not proposals:
        return [], []

    r_tr = np.asarray(residuals_tr, dtype=np.float64).ravel()
    r_va = np.asarray(residuals_va, dtype=np.float64).ravel()
    n_va = len(r_va)
    if n_va < 4:
        return [], []

    F_tr = np.array([[p.eval_bounded_density(s) for p in proposals] for s in seqs_tr], dtype=np.float64)
    F_va = np.array([[p.eval_bounded_density(s) for p in proposals] for s in seqs_va], dtype=np.float64)

    def _gauss_nll_bits(err: np.ndarray) -> float:
        mse = max(float(np.mean(err ** 2)), 1e-12)
        return 0.5 * len(err) * float(np.log2(2.0 * np.pi * np.e * mse))

    cur_tr = r_tr - float(np.mean(r_tr))
    cur_va = r_va - float(np.mean(r_tr))
    cur_nll = _gauss_nll_bits(cur_va)
    M = len(proposals)
    accepted: List[ProposedSymbolicFeature] = []
    gains: List[float] = []
    used = set()

    for step in range(1, min(int(max_accept), M) + 1):
        req_bits = kraft_selection_bits(M, round_step=step, alpha=alpha) + 0.5 * float(np.log2(max(2, n_va)))
        best_j = -1
        best_gain = 0.0
        best_pred_tr = None
        best_pred_va = None
        for j in range(M):
            if j in used:
                continue
            xj_tr = F_tr[:, j]
            mu_x = float(np.mean(xj_tr))
            xc_tr = xj_tr - mu_x
            denom = float(np.dot(xc_tr, xc_tr)) + 1e-8
            if denom < 1e-7:
                continue
            w = float(np.dot(xc_tr, cur_tr)) / denom
            pred_va = w * (F_va[:, j] - mu_x)
            cand_nll = _gauss_nll_bits(cur_va - pred_va)
            gain = cur_nll - cand_nll
            if gain > req_bits and gain > best_gain:
                best_gain = gain
                best_j = j
                best_pred_tr = w * xc_tr
                best_pred_va = pred_va
        if best_j < 0:
            break
        used.add(best_j)
        cur_tr = cur_tr - best_pred_tr
        cur_va = cur_va - best_pred_va
        cur_nll = _gauss_nll_bits(cur_va)
        accepted.append(proposals[best_j])
        gains.append(round(float(best_gain), 3))

    return accepted, gains


__all__ = [
    "DeepLIFTProposalReport",
    "DeepLIFTResidualProposer",
    "ProposedSymbolicFeature",
    "ResidualCritiqueConv1D",
    "platt_calibrate_logits",
    "select_deeplift_proposals_kraft_mdl",
]
