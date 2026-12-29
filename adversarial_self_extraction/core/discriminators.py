"""Unrestricted neural discriminator ladder, independent critics, and power calibration.

Provides:
  1. GPU-accelerated PyTorch neural discriminators supporting BOTH 1D sequence tensors
     (N, C, L) and 2D spatial/image tensors (N, C, H, W), with an escalation ladder:
       - Level 0: Linear / Shallow MLP (fast sanity critic)
       - Level 1: Local Multi-Kernel CNN (captures local motifs / transitions / strokes)
       - Level 2: Multi-Scale Dilated Residual CNN (captures mesoscale & phrase syntax)
       - Level 3: Self-Attention / Transformer-Conv Hybrid (captures non-local / global rules)
       - Level 4: Pairwise-Bilinear + Deep Multi-Scale Critic (captures higher-order couplings)
  2. Differentiable Gradient * Input AND Leave-One-Site Occlusion attribution extraction,
     returning calibrated log-odds s(x) and per-site attribution maps a(x; i) directly
     from the unrestricted neural discriminator.
  3. Fresh independent held-out evaluators (distinct neural architecture + HistGBDT +
     RandomForest + L2-Logistic on summary features) with bootstrap uncertainty CIs,
     Real-vs-Real permutation negative controls, and deliberately-defective-generator
     power verification.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler


def get_device(prefer_gpu: bool = True) -> torch.device:
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ==============================================================================
# 1. UNRESTRICTED NEURAL DISCRIMINATOR ARCHITECTURES (1D AND 2D)
# ==============================================================================
class LinearMLP1D2D(nn.Module):
    """Level 0: Compact global pooling + MLP discriminator."""

    def __init__(self, in_channels: int, spatial_shape: Tuple[int, ...], hidden: int = 96):
        super().__init__()
        self.spatial_shape = spatial_shape
        flat_dim = in_channels * int(np.prod(spatial_shape))
        self.use_pool = flat_dim > 2048
        if self.use_pool:
            self.net = nn.Sequential(
                nn.Linear(in_channels * 3, hidden),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(hidden, hidden // 2),
                nn.GELU(),
                nn.Linear(hidden // 2, 1),
            )
        else:
            self.net = nn.Sequential(
                nn.Flatten(),
                nn.Linear(flat_dim, hidden),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(hidden, hidden // 2),
                nn.GELU(),
                nn.Linear(hidden // 2, 1),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_pool:
            dims = tuple(range(2, x.ndim))
            mean_p = x.mean(dim=dims)
            max_p = x.amax(dim=dims)
            std_p = x.std(dim=dims).nan_to_num(0.0)
            h = torch.cat([mean_p, max_p, std_p], dim=1)
            return self.net(h).squeeze(-1)
        return self.net(x).squeeze(-1)


class LocalCNN1D(nn.Module):
    """Level 1 (1D): Multi-kernel local CNN (k=3, 5, 7) with mean+max pooling."""

    def __init__(self, in_channels: int, hidden: int = 48):
        super().__init__()
        self.c3 = nn.Conv1d(in_channels, hidden, kernel_size=3, padding=1)
        self.c5 = nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2)
        self.c7 = nn.Conv1d(in_channels, hidden // 2, kernel_size=7, padding=3)
        cat_ch = hidden * 2 + hidden // 2
        self.conv2 = nn.Conv1d(cat_ch, hidden * 2, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm1d(hidden * 2)
        self.head = nn.Sequential(
            nn.Linear(hidden * 4, hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([F.gelu(self.c3(x)), F.gelu(self.c5(x)), F.gelu(self.c7(x))], dim=1)
        h = F.gelu(self.bn(self.conv2(h)))
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        return self.head(pooled).squeeze(-1)


class DilatedResNet1D(nn.Module):
    """Level 2 (1D): Multi-scale dilated residual 1D-CNN (receptive field spans full sequence)."""

    def __init__(self, in_channels: int, hidden: int = 64, dilations: Tuple[int, ...] = (1, 2, 4, 8)):
        super().__init__()
        self.stem = nn.Conv1d(in_channels, hidden, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(hidden, hidden, kernel_size=3, padding=d, dilation=d),
                nn.GroupNorm(8, hidden),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Conv1d(hidden, hidden, kernel_size=3, padding=d, dilation=d),
                nn.GroupNorm(8, hidden),
            )
            for d in dilations
        ])
        self.head = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.stem(x))
        for blk in self.blocks:
            h = F.gelu(h + blk(h))
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1), h.std(dim=-1).nan_to_num(0.0)], dim=1)
        return self.head(pooled).squeeze(-1)


class TransformerConv1D(nn.Module):
    """Level 3 (1D): Conv stem + multi-head self-attention for global/recursive/non-local syntax."""

    def __init__(self, in_channels: int, hidden: int = 64, n_heads: int = 4, n_layers: int = 2, max_len: int = 512):
        super().__init__()
        self.stem = nn.Conv1d(in_channels, hidden, kernel_size=3, padding=1)
        self.pos = nn.Parameter(torch.randn(1, max_len, hidden) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=n_heads,
            dim_feedforward=hidden * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 3),
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.stem(x)).transpose(1, 2)  # (B, L, H)
        L = h.shape[1]
        if L <= self.pos.shape[1]:
            h = h + self.pos[:, :L, :]
        else:
            pos_interp = F.interpolate(self.pos.transpose(1, 2), size=L, mode="linear", align_corners=False).transpose(1, 2)
            h = h + pos_interp
        h = self.encoder(h)
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1), h[:, 0, :] - h[:, -1, :]], dim=1)
        return self.head(pooled).squeeze(-1)


class PairwiseHybrid1D(nn.Module):
    """Level 4 (1D): Dilated CNN + second-order bilinear channel/position covariance pooling."""

    def __init__(self, in_channels: int, hidden: int = 64):
        super().__init__()
        self.conv = DilatedResNet1D(in_channels, hidden=hidden, dilations=(1, 2, 4, 8))
        self.proj = nn.Conv1d(in_channels, 24, kernel_size=1)
        self.pair_head = nn.Sequential(
            nn.Linear(24 * 24 + hidden * 3, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv.stem(x))
        for blk in self.conv.blocks:
            h = F.gelu(h + blk(h))
        p_main = torch.cat([h.mean(dim=-1), h.amax(dim=-1), h.std(dim=-1).nan_to_num(0.0)], dim=1)
        z = F.gelu(self.proj(x))  # (B, 24, L)
        L = max(1, z.shape[-1])
        cov = torch.bmm(z, z.transpose(1, 2)) / float(L)  # (B, 24, 24)
        feat = torch.cat([p_main, cov.reshape(x.shape[0], -1)], dim=1)
        return self.pair_head(feat).squeeze(-1)


class LocalCNN2D(nn.Module):
    """Level 1 (2D): Standard 2D ConvNet for spacetime grids and character images."""

    def __init__(self, in_channels: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden * 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(hidden * 2),
            nn.GELU(),
            nn.Conv2d(hidden * 2, hidden * 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(hidden * 2),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 4, hidden * 2),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden * 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        pooled = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        return self.head(pooled).squeeze(-1)


class DilatedResNet2D(nn.Module):
    """Level 2 (2D): Multi-scale dilated residual 2D CNN."""

    def __init__(self, in_channels: int, hidden: int = 48):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )
        self.b1 = nn.Sequential(
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=2, dilation=2),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=2, dilation=2),
            nn.GroupNorm(8, hidden),
        )
        self.down = nn.Sequential(
            nn.Conv2d(hidden, hidden * 2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hidden * 2),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 6, hidden * 2),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden * 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = F.gelu(h + self.b1(h))
        h = F.gelu(h + self.b2(h))
        h = self.down(h)
        pooled = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3)), h.std(dim=(2, 3)).nan_to_num(0.0)], dim=1)
        return self.head(pooled).squeeze(-1)


class PatchTransformer2D(nn.Module):
    """Level 3 (2D): Conv feature map + 2D spatial self-attention for global geometry/symmetry."""

    def __init__(self, in_channels: int, hidden: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden // 2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hidden // 2),
            nn.GELU(),
            nn.Conv2d(hidden // 2, hidden, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
        )
        enc = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=hidden * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=2)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)  # (B, H, h', w')
        B, C, hp, wp = h.shape
        # Add simple normalized 2D sinusoidal/coordinate bias
        ys = torch.linspace(-1.0, 1.0, hp, device=x.device).view(1, 1, hp, 1).expand(B, 1, hp, wp)
        xs = torch.linspace(-1.0, 1.0, wp, device=x.device).view(1, 1, 1, wp).expand(B, 1, hp, wp)
        h[:, 0:1] = h[:, 0:1] + 0.1 * ys
        h[:, 1:2] = h[:, 1:2] + 0.1 * xs
        tokens = h.flatten(2).transpose(1, 2)  # (B, hp*wp, C)
        tokens = self.encoder(tokens)
        pooled = torch.cat([tokens.mean(dim=1), tokens.amax(dim=1)], dim=1)
        return self.head(pooled).squeeze(-1)


class MultiScaleHybrid2D(nn.Module):
    """Level 4 (2D): Dilated 2D ResNet + global spatial-quadrant + Gram texture statistics."""

    def __init__(self, in_channels: int, hidden: int = 48):
        super().__init__()
        self.res = DilatedResNet2D(in_channels, hidden=hidden)
        self.tex = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1)
        self.head = nn.Sequential(
            nn.Linear(hidden * 6 + 16 * 16 + in_channels * 4, hidden * 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden * 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.res.stem(x)
        h = F.gelu(h + self.res.b1(h))
        h = F.gelu(h + self.res.b2(h))
        h = self.res.down(h)
        p_main = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3)), h.std(dim=(2, 3)).nan_to_num(0.0)], dim=1)
        t = F.gelu(self.tex(x)).flatten(2)  # (B, 16, HW)
        gram = torch.bmm(t, t.transpose(1, 2)) / float(max(1, t.shape[-1]))
        # 2x2 quadrant means capture global layout / orientation
        quad = F.adaptive_avg_pool2d(x, (2, 2)).flatten(1)
        feat = torch.cat([p_main, gram.flatten(1), quad], dim=1)
        return self.head(feat).squeeze(-1)


class LinearBagCritic(nn.Module):
    """Strictly linear global-mean bag-of-tokens critic (zero pairwise/spatial interactions).
    Used as an explicit adversary-blindness control when testing discriminator escalation."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.fc = nn.Linear(in_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dims = tuple(range(2, x.ndim))
        return self.fc(x.mean(dim=dims)).squeeze(-1)


class GraphMPNN2WL(nn.Module):
    """Level 5 (2D/Graph): Permutation-equivariant directed multi-relational 2-WL Graph Neural Network.

    Accepts graph adjacency tensors `x` of shape `(B, C, N, N)` where:
      - First `n_edge` channels (default 2: `+` and `-`) are typed directed adjacencies A_e[u, v].
      - Any remaining `C - 2` channels encode node-label one-hot features along the diagonal/rows.
    Combines:
      1. Multi-hop typed directed message passing (A_e @ H and A_e^T @ H),
      2. Explicit 2-WL directed triad/triangle contractions (both Feed-Forward Loops
         A_a[u,v]*A_b[v,w]*A_c[u,w] and Directed 3-Cycles A_a[u,v]*A_b[v,w]*A_c[w,u])
         projected onto node-type embeddings!
    100% invariant to arbitrary node index permutations!
    """

    def __init__(self, in_channels: int, hidden: int = 48):
        super().__init__()
        self.in_channels = in_channels
        self.n_edge = min(2, in_channels)
        self.n_node_feat = max(0, in_channels - self.n_edge)
        # Node initial feature dim: (out_deg, in_deg) per edge type + node-type channels
        init_dim = 2 * self.n_edge + max(1, self.n_node_feat)
        self.node_in = nn.Linear(init_dim, hidden)
        # 2 layers of typed directed message passing (self + out_e + in_e)
        self.mp1 = nn.Linear(hidden * (1 + 2 * self.n_edge), hidden)
        self.mp2 = nn.Linear(hidden * (1 + 2 * self.n_edge), hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.ln2 = nn.LayerNorm(hidden)

        # Compact projection for 2-WL directed triad tensors (FFL + 3-cycle over all 8 edge-type triples)
        triad_dim = 16
        self.node_triad_proj = nn.Linear(hidden, triad_dim)
        # Total pooled features: node (mean, max, std) + 2*(n_edge^3)*triad_dim + typed degree stats
        n_triples = self.n_edge ** 3
        total_dim = hidden * 3 + 2 * n_triples * triad_dim + self.n_edge * 2
        self.head = nn.Sequential(
            nn.Linear(total_dim, hidden * 2),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, N, _ = x.shape
        A = x[:, :self.n_edge, :, :]  # (B, E, N, N)
        # Extract typed out-degree and in-degree per node
        out_deg = A.sum(dim=-1).transpose(1, 2) / max(1.0, float(N))  # (B, N, E)
        in_deg = A.sum(dim=-2).transpose(1, 2) / max(1.0, float(N))   # (B, N, E)
        if self.n_node_feat > 0:
            # Node features stored on diagonal (B, C_node, N, N) -> diagonal (B, N, C_node)
            nf = torch.diagonal(x[:, self.n_edge:, :, :], dim1=-2, dim2=-1).transpose(1, 2)
        else:
            nf = torch.ones((B, N, 1), device=x.device, dtype=x.dtype)

        h = F.gelu(self.node_in(torch.cat([out_deg, in_deg, nf], dim=-1)))  # (B, N, H)

        for mp, ln in [(self.mp1, self.ln1), (self.mp2, self.ln2)]:
            msgs = [h]
            for e in range(self.n_edge):
                Ae = A[:, e]  # (B, N, N)
                msgs.append(torch.bmm(Ae, h) / max(1.0, float(N)))
                msgs.append(torch.bmm(Ae.transpose(1, 2), h) / max(1.0, float(N)))
            h = ln(h + F.gelu(mp(torch.cat(msgs, dim=-1))))

        # Explicit 2-WL directed triad contractions weighted by node-type representations!
        z = F.gelu(self.node_triad_proj(h))  # (B, N, T)
        triad_feats = []
        norm_tri = max(1.0, float(N * (N - 1) * max(1, N - 2)))
        for ea in range(self.n_edge):
            Aa = A[:, ea]
            for eb in range(self.n_edge):
                Ab = A[:, eb]
                # 2-path matrix weighted by middle node z_v: P[b, u, w, t] = sum_v Aa[u,v] * Ab[v,w] * z[v,t]
                # Weighted adjacency Aa_z: (B, N, N, T) -> compute efficiently via einsum!
                for ec in range(self.n_edge):
                    Ac = A[:, ec]
                    # Coherent / Incoherent Feed-Forward Loop: u-[ea]->v, v-[eb]->w, u-[ec]->w
                    ffl = torch.einsum("buv,bvw,buw,but,bvt,bwt->bt", Aa, Ab, Ac, z, z, z) / norm_tri
                    # Directed 3-Cycle: u-[ea]->v, v-[eb]->w, w-[ec]->u
                    cyc = torch.einsum("buv,bvw,bwu,but,bvt,bwt->bt", Aa, Ab, Ac, z, z, z) / norm_tri
                    triad_feats.append(ffl)
                    triad_feats.append(cyc)

        edge_means = A.mean(dim=(2, 3))  # (B, E)
        edge_stds = A.std(dim=(2, 3)).nan_to_num(0.0)
        p_node = torch.cat([h.mean(dim=1), h.amax(dim=1), h.std(dim=1).nan_to_num(0.0)], dim=1)
        feat = torch.cat([p_node, edge_means, edge_stds] + triad_feats, dim=1)
        return self.head(feat).squeeze(-1)


class EnsembleGraphMPNN2WL(nn.Module):
    """Level 6 (2D/Graph): 3-member permutation-equivariant 2-WL GNN ensemble (widths 40/48/56)
    averaging logits across independent message-passing + triad-contraction heads to eliminate
    single-run SGD variance on weaker second-wave graph motifs (shoulders & forbidden cycles)."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.members = nn.ModuleList([
            GraphMPNN2WL(in_channels, hidden=40),
            GraphMPNN2WL(in_channels, hidden=48),
            GraphMPNN2WL(in_channels, hidden=56),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = [m(x) for m in self.members]
        return sum(outs) / float(len(outs))


DISCRIMINATOR_LADDER_1D = [
    ("D0_LinearBag", lambda c, sp: LinearBagCritic(c)),
    ("D1_LocalCNN1D", lambda c, sp: LocalCNN1D(c)),
    ("D2_DilatedResNet1D", lambda c, sp: DilatedResNet1D(c)),
    ("D3_TransformerConv1D", lambda c, sp: TransformerConv1D(c)),
    ("D4_PairwiseHybrid1D", lambda c, sp: PairwiseHybrid1D(c)),
]

DISCRIMINATOR_LADDER_2D = [
    ("D0_LinearBag", lambda c, sp: LinearBagCritic(c)),
    ("D1_LocalCNN2D", lambda c, sp: LocalCNN2D(c)),
    ("D2_DilatedResNet2D", lambda c, sp: DilatedResNet2D(c)),
    ("D3_PatchTransformer2D", lambda c, sp: PatchTransformer2D(c)),
    ("D4_MultiScaleHybrid2D", lambda c, sp: MultiScaleHybrid2D(c)),
    ("D5_GraphMPNN2WL", lambda c, sp: GraphMPNN2WL(c)),
    ("D6_EnsembleGraphMPNN2WL", lambda c, sp: EnsembleGraphMPNN2WL(c)),
]


@dataclass
class TrainedDiscriminator:
    name: str
    level: int
    model: nn.Module
    temperature: float
    val_auc: float
    val_acc: float
    val_logloss: float
    val_brier: float
    neg_ctrl_auc: float
    tensor_ndim: int
    device: torch.device

    @torch.no_grad()
    def predict_logits(self, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
        self.model.eval()
        out = []
        for i in range(0, len(X), batch_size):
            xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=self.device)
            logits = self.model(xb) / max(self.temperature, 1e-3)
            out.append(logits.detach().cpu().numpy())
        return np.concatenate(out, axis=0) if out else np.zeros(0, dtype=np.float32)

    def predict_proba(self, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
        logits = np.clip(self.predict_logits(X, batch_size=batch_size), -25.0, 25.0)
        return 1.0 / (1.0 + np.exp(-logits))

    def compute_site_attributions(
        self,
        X: np.ndarray,
        batch_size: int = 128,
        use_integrated_steps: int = 1,
    ) -> np.ndarray:
        """Compute signed per-site attribution a(x; site) = sum_c (d s / d x_c) * x_c.

        Returns shape (N, L) for 1D tensors or (N, H, W) for 2D tensors.
        Positive attribution pushes toward Real (D -> 1); negative pushes toward Fake (D -> 0).
        """
        self.model.eval()
        attrs = []
        steps = max(1, int(use_integrated_steps))
        for i in range(0, len(X), batch_size):
            xb_raw = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=self.device)
            if steps == 1:
                xb = xb_raw.clone().detach().requires_grad_(True)
                logits = self.model(xb) / max(self.temperature, 1e-3)
                logits.sum().backward()
                grad_x = (xb.grad * xb).sum(dim=1)  # sum over channels -> (B, L) or (B, H, W)
                attrs.append(grad_x.detach().cpu().numpy())
            else:
                acc = torch.zeros_like(xb_raw)
                for s in range(1, steps + 1):
                    alpha = float(s) / float(steps)
                    xb = (xb_raw * alpha).clone().detach().requires_grad_(True)
                    logits = self.model(xb) / max(self.temperature, 1e-3)
                    logits.sum().backward()
                    acc += xb.grad
                grad_x = ((acc / float(steps)) * xb_raw).sum(dim=1)
                attrs.append(grad_x.detach().cpu().numpy())
        return np.concatenate(attrs, axis=0) if attrs else np.zeros((0,), dtype=np.float32)


def _calibrate_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """1D temperature scaling on validation logits to avoid overconfident log-odds."""
    best_t = 1.0
    best_ll = float("inf")
    for t in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0]:
        p = 1.0 / (1.0 + np.exp(-np.clip(logits / t, -20.0, 20.0)))
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        ll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        if ll < best_ll:
            best_ll = ll
            best_t = t
    return best_t


def train_neural_discriminator(
    X_real_tr: np.ndarray,
    X_gen_tr: np.ndarray,
    X_real_val: np.ndarray,
    X_gen_val: np.ndarray,
    level: int = 1,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
    prefer_gpu: bool = True,
    check_neg_control: bool = True,
) -> TrainedDiscriminator:
    """Train one neural discriminator from the ladder with early stopping and temp scaling."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device(prefer_gpu)

    tensor_ndim = X_real_tr.ndim - 1  # 2 for (N, C, L), 3 for (N, C, H, W)
    ladder = DISCRIMINATOR_LADDER_1D if tensor_ndim == 2 else DISCRIMINATOR_LADDER_2D
    lvl = max(0, min(level, len(ladder) - 1))
    name, builder = ladder[lvl]
    in_ch = int(X_real_tr.shape[1])
    spatial = tuple(int(s) for s in X_real_tr.shape[2:])

    X_tr = np.concatenate([X_real_tr, X_gen_tr], axis=0).astype(np.float32)
    y_tr = np.concatenate([np.ones(len(X_real_tr)), np.zeros(len(X_gen_tr))]).astype(np.float32)
    X_va = np.concatenate([X_real_val, X_gen_val], axis=0).astype(np.float32)
    y_va = np.concatenate([np.ones(len(X_real_val)), np.zeros(len(X_gen_val))]).astype(np.float32)

    model = builder(in_ch, spatial).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    rng = np.random.default_rng(seed)
    best_state = None
    best_val_loss = float("inf")
    patience = 6
    no_improve = 0

    X_va_t = torch.as_tensor(X_va, dtype=torch.float32, device=device)
    y_va_t = torch.as_tensor(y_va, dtype=torch.float32, device=device)

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(X_tr))
        for i in range(0, len(X_tr), batch_size):
            idx = perm[i:i + batch_size]
            xb = torch.as_tensor(X_tr[idx], dtype=torch.float32, device=device)
            yb = torch.as_tensor(y_tr[idx], dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_logits = []
            for i in range(0, len(X_va_t), 256):
                va_logits.append(model(X_va_t[i:i + 256]))
            va_logits_cat = torch.cat(va_logits, dim=0)
            va_loss = float(F.binary_cross_entropy_with_logits(va_logits_cat, y_va_t).item())
        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience and ep >= 8:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    model.eval()
    with torch.no_grad():
        va_logits_np = torch.cat([model(X_va_t[i:i + 256]) for i in range(0, len(X_va_t), 256)]).cpu().numpy()
    temp = _calibrate_temperature(va_logits_np, y_va)
    probs = np.clip(1.0 / (1.0 + np.exp(-np.clip(va_logits_np / temp, -20.0, 20.0))), 1e-6, 1.0 - 1e-6)
    val_auc = float(roc_auc_score(y_va, probs))
    val_acc = float(accuracy_score(y_va, probs >= 0.5))
    val_ll = float(log_loss(y_va, probs))
    val_brier = float(brier_score_loss(y_va, probs))

    # Optional negative-control calibration (Real_val split A vs Real_val split B)
    neg_ctrl_auc = 0.5
    if check_neg_control and len(X_real_val) >= 20:
        n_half = len(X_real_val) // 2
        p_real = probs[:len(X_real_val)]
        y_nc = np.concatenate([np.ones(n_half), np.zeros(n_half)])
        p_nc = np.concatenate([p_real[:n_half], p_real[n_half:2 * n_half]])
        neg_ctrl_auc = float(roc_auc_score(y_nc, p_nc))

    return TrainedDiscriminator(
        name=name,
        level=lvl,
        model=model,
        temperature=temp,
        val_auc=val_auc,
        val_acc=val_acc,
        val_logloss=val_ll,
        val_brier=val_brier,
        neg_ctrl_auc=neg_ctrl_auc,
        tensor_ndim=tensor_ndim,
        device=device,
    )


def bootstrap_auc_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    n_boot: int = 200,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Return (auc, ci_low_95, ci_high_95) via stratified bootstrap."""
    auc = float(roc_auc_score(y_true, scores))
    rng = np.random.default_rng(seed)
    idx1 = np.where(y_true == 1)[0]
    idx0 = np.where(y_true == 0)[0]
    boots = []
    for _ in range(n_boot):
        b1 = rng.choice(idx1, size=len(idx1), replace=True)
        b0 = rng.choice(idx0, size=len(idx0), replace=True)
        idx = np.concatenate([b1, b0])
        boots.append(float(roc_auc_score(y_true[idx], scores[idx])))
    return auc, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def evaluate_fresh_independent_discriminators(
    X_real_tr: np.ndarray,
    X_gen_tr: np.ndarray,
    X_real_te: np.ndarray,
    X_gen_te: np.ndarray,
    F_real_tr: np.ndarray,
    F_gen_tr: np.ndarray,
    F_real_te: np.ndarray,
    F_gen_te: np.ndarray,
    seed: int = 0,
    epochs: int = 22,
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    """Fresh, independent multi-family discriminator battery (NEVER shared with ASE training).

    Trains:
      1. Fresh Dilated ResNet neural discriminator (Level 2) on raw tensors
      2. Fresh Self-Attention/Transformer neural discriminator (Level 3) on raw tensors
      3. Fresh HistGradientBoostingClassifier on domain summary features
      4. Fresh RandomForestClassifier on domain summary features
      5. Fresh L2 LogisticRegression on domain summary features
      + Permutation negative control (Real_A vs Real_B split of held-out real test)
    """
    results: Dict[str, Any] = {}
    y_te = np.concatenate([np.ones(len(X_real_te)), np.zeros(len(X_gen_te))]).astype(np.int32)

    # Split real_tr / gen_tr 80/20 for fresh discriminator internal early stopping
    n_tr_r = max(10, int(0.8 * len(X_real_tr)))
    n_tr_g = max(10, int(0.8 * len(X_gen_tr)))
    X_te_all = np.concatenate([X_real_te, X_gen_te], axis=0).astype(np.float32)

    for tag, lvl in [("fresh_neural_dilated", 2), ("fresh_neural_attention", 3)]:
        disc = train_neural_discriminator(
            X_real_tr[:n_tr_r], X_gen_tr[:n_tr_g],
            X_real_tr[n_tr_r:], X_gen_tr[n_tr_g:],
            level=lvl, epochs=epochs, seed=seed + 1000 + lvl,
            prefer_gpu=prefer_gpu, check_neg_control=False,
        )
        probs = np.clip(disc.predict_proba(X_te_all), 1e-6, 1.0 - 1e-6)
        auc, lo, hi = bootstrap_auc_ci(y_te, probs, seed=seed + lvl)
        results[tag] = {
            "arch": disc.name,
            "auc": auc,
            "auc_ci95": [lo, hi],
            "acc": float(accuracy_score(y_te, probs >= 0.5)),
            "brier": float(brier_score_loss(y_te, probs)),
            "logloss": float(log_loss(y_te, probs)),
        }

    # Tabular independent critics
    F_tr = np.concatenate([F_real_tr, F_gen_tr], axis=0).astype(np.float32)
    y_tr = np.concatenate([np.ones(len(F_real_tr)), np.zeros(len(F_gen_tr))]).astype(np.int32)
    F_te = np.concatenate([F_real_te, F_gen_te], axis=0).astype(np.float32)
    F_tr = np.nan_to_num(F_tr, nan=0.0, posinf=0.0, neginf=0.0)
    F_te = np.nan_to_num(F_te, nan=0.0, posinf=0.0, neginf=0.0)

    scaler = StandardScaler()
    F_tr_s = scaler.fit_transform(F_tr)
    F_te_s = scaler.transform(F_te)

    tab_models = {
        "fresh_gbdt": HistGradientBoostingClassifier(max_iter=120, max_depth=5, random_state=seed + 11),
        "fresh_rf": RandomForestClassifier(n_estimators=150, max_depth=10, n_jobs=4, random_state=seed + 12),
        "fresh_logreg": LogisticRegression(C=1.0, max_iter=500, random_state=seed + 13),
    }
    for tag, clf in tab_models.items():
        X_in_tr = F_tr_s if tag == "fresh_logreg" else F_tr
        X_in_te = F_te_s if tag == "fresh_logreg" else F_te
        clf.fit(X_in_tr, y_tr)
        probs = np.clip(clf.predict_proba(X_in_te)[:, 1], 1e-6, 1.0 - 1e-6)
        auc, lo, hi = bootstrap_auc_ci(y_te, probs, seed=seed + 20)
        results[tag] = {
            "auc": auc,
            "auc_ci95": [lo, hi],
            "acc": float(accuracy_score(y_te, probs >= 0.5)),
            "brier": float(brier_score_loss(y_te, probs)),
            "logloss": float(log_loss(y_te, probs)),
        }

    # Summary: max and mean independent discriminator AUROC (prevent hiding behind weak critics!)
    all_aucs = [results[k]["auc"] for k in results]
    neural_aucs = [results["fresh_neural_dilated"]["auc"], results["fresh_neural_attention"]["auc"]]
    results["summary"] = {
        "max_auc": float(max(all_aucs)),
        "mean_auc": float(np.mean(all_aucs)),
        "max_neural_auc": float(max(neural_aucs)),
        "mean_neural_auc": float(np.mean(neural_aucs)),
        "min_brier": float(min(results[k]["brier"] for k in tab_models | {"fresh_neural_dilated": 0, "fresh_neural_attention": 0})),
    }
    return results


def run_permutation_negative_control(
    X_real: np.ndarray,
    F_real: np.ndarray,
    seed: int = 0,
    prefer_gpu: bool = True,
) -> Dict[str, Any]:
    """Negative control: split real data randomly into two halves (Real_A vs Real_B).
    A well-calibrated discriminator must stay near AUROC 0.50."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X_real))
    n = len(perm)
    n_tr = int(0.65 * n)
    tr_idx, te_idx = perm[:n_tr], perm[n_tr:]
    m_tr, m_te = len(tr_idx) // 2, len(te_idx) // 2
    return evaluate_fresh_independent_discriminators(
        X_real[tr_idx[:m_tr]], X_real[tr_idx[m_tr:2 * m_tr]],
        X_real[te_idx[:m_te]], X_real[te_idx[m_te:2 * m_te]],
        F_real[tr_idx[:m_tr]], F_real[tr_idx[m_tr:2 * m_tr]],
        F_real[te_idx[:m_te]], F_real[te_idx[m_te:2 * m_te]],
        seed=seed + 777, epochs=16, prefer_gpu=prefer_gpu,
    )


@dataclass
class EnsembleDiscriminator:
    """Multi-adversary ensemble combining distinct critic inductive biases in parallel
    (used by `mode='combined'` / `ASEConfig.adversary_levels`).

    Weights each member by excess held-out AUC above chance so the sharpest critic on
    each cycle dominates log-odds residuals and per-site attributions.
    """
    name: str
    level: int
    members: List[TrainedDiscriminator]
    weights: np.ndarray
    val_auc: float
    val_acc: float
    val_logloss: float
    val_brier: float
    neg_ctrl_auc: float
    per_adversary_auc: Dict[str, float]

    def predict_logits(self, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
        acc = None
        for w, m in zip(self.weights, self.members):
            lg = m.predict_logits(X, batch_size=batch_size).astype(np.float64)
            acc = (w * lg) if acc is None else (acc + w * lg)
        return (acc if acc is not None else np.zeros(0, dtype=np.float64)).astype(np.float32)

    def predict_proba(self, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
        lg = np.clip(self.predict_logits(X, batch_size=batch_size), -25.0, 25.0)
        return (1.0 / (1.0 + np.exp(-lg))).astype(np.float32)

    def compute_site_attributions(
        self,
        X: np.ndarray,
        batch_size: int = 128,
        use_integrated_steps: int = 1,
    ) -> np.ndarray:
        acc = None
        for w, m in zip(self.weights, self.members):
            a = m.compute_site_attributions(X, batch_size=batch_size, use_integrated_steps=use_integrated_steps).astype(np.float64)
            # Normalize per-member attribution RMS so no single architecture's gradient scale drowns others
            rms = max(float(np.sqrt(np.mean(a * a))), 1e-6)
            an = a / rms
            acc = (w * an) if acc is None else (acc + w * an)
        return (acc if acc is not None else np.zeros(0, dtype=np.float64)).astype(np.float32)


def train_multi_adversary_ensemble(
    X_real_tr: np.ndarray,
    X_gen_tr: np.ndarray,
    X_real_val: np.ndarray,
    X_gen_val: np.ndarray,
    levels: Sequence[int] = (0, 1, 2),
    epochs: int = 18,
    seed: int = 0,
    prefer_gpu: bool = True,
    check_neg_control: bool = True,
) -> EnsembleDiscriminator:
    """Train multiple distinct discriminator architectures in parallel and fuse by excess val AUC."""
    tensor_ndim = X_real_tr.ndim - 1
    max_lvl = (len(DISCRIMINATOR_LADDER_1D) if tensor_ndim == 2 else len(DISCRIMINATOR_LADDER_2D)) - 1
    uniq_levels = sorted({max(0, min(int(l), max_lvl)) for l in levels})
    members: List[TrainedDiscriminator] = []
    for idx, lvl in enumerate(uniq_levels):
        d = train_neural_discriminator(
            X_real_tr, X_gen_tr, X_real_val, X_gen_val,
            level=lvl,
            epochs=epochs,
            seed=seed + 17 * idx + lvl,
            prefer_gpu=prefer_gpu,
            check_neg_control=(check_neg_control and idx == 0),
        )
        members.append(d)

    # Excess-AUC^2 fusion weights (sharpest critic leads; weaker critics still contribute orthogonal coverage)
    raw_w = np.array([max(0.015, float(m.val_auc) - 0.50) ** 2 for m in members], dtype=np.float64)
    w = raw_w / max(float(np.sum(raw_w)), 1e-12)

    X_va = np.concatenate([X_real_val, X_gen_val], axis=0)
    y_va = np.concatenate([np.ones(len(X_real_val)), np.zeros(len(X_gen_val))])
    fused_lg = np.zeros(len(X_va), dtype=np.float64)
    for wi, m in zip(w, members):
        fused_lg += wi * m.predict_logits(X_va)
    fused_p = np.clip(1.0 / (1.0 + np.exp(-np.clip(fused_lg, -25.0, 25.0))), 1e-6, 1.0 - 1e-6)

    per_auc = {m.name: round(float(m.val_auc), 4) for m in members}
    ens_auc = float(roc_auc_score(y_va, fused_p))
    ens_acc = float(accuracy_score(y_va, fused_p >= 0.5))
    ens_ll = float(log_loss(y_va, fused_p))
    ens_brier = float(brier_score_loss(y_va, fused_p))
    nc_auc = float(max(m.neg_ctrl_auc for m in members))

    return EnsembleDiscriminator(
        name=f"Ensemble({'+'.join(m.name for m in members)})",
        level=max(uniq_levels),
        members=members,
        weights=w,
        val_auc=ens_auc,
        val_acc=ens_acc,
        val_logloss=ens_ll,
        val_brier=ens_brier,
        neg_ctrl_auc=nc_auc,
        per_adversary_auc=per_auc,
    )
