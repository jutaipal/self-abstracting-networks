#!/usr/bin/env python3
"""
Practice #4 — Multi-Cell-Line Human lentiMPRA (K562 + HepG2 -> Few-Shot Unseen WTC11 iPSC)
with Cell-State Chemical Potentials `mu_m(c)` (`ConditionalThermodynamicStericLayer`)
and 64-TF Human `TFin3D` `PFMC2` v0.3 3D Steric Tracks (GAME-Compatible, Native == HTTP).

Directly validates Modality #3 (sc-Multiome combinatorial TF overexpression) + Modality #1 (STARR-seq):
  Part A (Joint K562 + HepG2, official chromosome-clean folds 1-8 / 9 / 10, zero canonical overlap):
    1. `multitask_legnet_pure`       — Shared MPRA-LegNet trunk + cell-type linear heads
    2. `conditional_mu_statmech`     — Shared DNA motif scanner + `ConditionalThermodynamicStericLayer`
                                       with explicit cell-state chemical potentials `mu_m(c)`
    3. `conditional_mu_pfmc2_64tf`   — + Real 64-TF human `TFin3D` `PFMC2` v0.3 3D steric tracks
    Evaluates: K562 R2, HepG2 R2, AND differential cell-type activity `Delta_y = y_K562 - y_HepG2`
    on shared fold-10 enhancers (where regional GC shortcuts cancel out!).

  Part B (Few-Shot Transfer to Unseen Cell Type WTC11 iPSC at N = 100 and N = 250):
    Freezes the DNA physics learned ONLY on K562 + HepG2 (zero WTC11 sequences seen!) and adapts:
      - `multitask_legnet_pure`: new linear head on frozen trunk
      - `conditional_mu_statmech` / `conditional_mu_pfmc2_64tf`: ONLY cell-state chemical potentials
        `mu_m(WTC11)` (16 scalars) + linear readout!
      - `wtc11_from_scratch`: Pure LegNet trained from scratch on the same N = 100 / 250 WTC11 sequences.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
DREAM_DIR = THIS_DIR.parent / "dream_prixfixe_biophys"
ALGO_DIR = THIS_DIR.parent / "algo_eval_ic50"
for p in (THIS_DIR, DREAM_DIR, ALGO_DIR):
    sys.path.insert(0, str(p))

from eval_ic50 import set_seed  # noqa: E402
from models import LegNetBlock, encode_dna_and_pos_channels  # noqa: E402
from models_v2 import StrandEquivariantStem  # noqa: E402
from models_3d import build_pfmc2_3d_clash_kernel, compute_yeast_pfmc2_3d_tracks  # noqa: E402
from practice1_real_yeast_game import RealYeastGameEvaluator  # noqa: E402
from practice1_speculative_yeast import poly_at_and_dinuc_features  # noqa: E402
from rung3_3d_steric_game import make_http_game_client, start_local_game_server  # noqa: E402
from biophys_adapter import ConditionalThermodynamicStericLayer  # noqa: E402
from human_lentimpra_bolton_game import load_human_pfmc2_entries, rc_seq_tensor  # noqa: E402

DATA_DIR = Path("/tmp/human_mpra_data")
ACGT_SET = set("ACGT")
RC_TABLE = str.maketrans("ACGT", "TGCA")


def canon_seq(s: str) -> str:
    r = s.translate(RC_TABLE)[::-1]
    return s if s <= r else r


def load_cell_line(name: str) -> Dict[str, Tuple[str, float, int]]:
    """Return dict: canonical_200bp -> (core_200bp, mean_value, fold)."""
    path = DATA_DIR / f"{name}_averaged.tsv"
    assert path.exists(), f"Missing {path}"
    out: Dict[str, Tuple[str, float, int]] = {}
    with path.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            sid = row["seq_id"]
            if sid.endswith("_Reversed:") or sid.endswith("_R"):
                continue
            seq = row["seq"].upper()
            if len(seq) != 230:
                continue
            core = seq[15:215]
            if len(core) != 200 or not set(core).issubset(ACGT_SET):
                continue
            c = canon_seq(core)
            if c not in out:
                out[c] = (core, float(row["mean_value"]), int(row["fold"]))
    return out


def build_multicell_splits(seed: int = 42):
    """
    Build strictly zero-canonical-overlap splits across K562, HepG2, and WTC11:
      - Fold 10 = test, Fold 9 = val, Folds 1..8 = train (official chromosome-clean folds).
      - Also collects paired fold-10 sequences present in BOTH K562 and HepG2 for differential Delta_y!
    """
    k_all = load_cell_line("K562")
    h_all = load_cell_line("HepG2")
    w_all = load_cell_line("WTC11")

    rng = np.random.default_rng(seed)

    def _split_dict(d, n_tr, n_va, n_te, forbid_canon=set()):
        tr = [v for c, v in d.items() if v[2] <= 8 and c not in forbid_canon]
        va = [v for c, v in d.items() if v[2] == 9 and c not in forbid_canon]
        te = [v for c, v in d.items() if v[2] == 10 and c not in forbid_canon]
        def _sub(arr, n):
            idx = rng.choice(len(arr), size=min(n, len(arr)), replace=False)
            return [arr[i][0] for i in idx], np.array([arr[i][1] for i in idx], dtype=np.float32)
        return _sub(tr, n_tr), _sub(va, n_va), _sub(te, n_te)

    # Collect ALL shared (K562, HepG2) fold-10 sequences for exact differential evaluation
    shared_kh_f10 = [
        (k_all[c][0], k_all[c][1], h_all[c][1])
        for c in sorted(set(k_all) & set(h_all))
        if k_all[c][2] == 10 and h_all[c][2] == 10
    ]
    shared_canon = {canon_seq(x[0]) for x in shared_kh_f10}

    # Build test sets first, then strictly forbid ALL test canonicals from ANY train/val split across all 3 cell lines!
    _, _, k_te = _split_dict(k_all, 0, 0, 800)
    _, _, h_te = _split_dict(h_all, 0, 0, 800)
    _, _, w_te = _split_dict(w_all, 0, 0, 1000)
    te_canons = set(map(canon_seq, k_te[0] + h_te[0] + w_te[0])) | shared_canon

    k_tr, k_va, _ = _split_dict(k_all, 3000, 800, 0, forbid_canon=te_canons)
    h_tr, h_va, _ = _split_dict(h_all, 3000, 800, 0, forbid_canon=te_canons)
    w_tr_pool, w_va, _ = _split_dict(w_all, 1000, 500, 0, forbid_canon=te_canons)

    # Verify strict zero canonical leakage across all 3 cell lines
    tr_canons = set(map(canon_seq, k_tr[0] + h_tr[0] + w_tr_pool[0]))
    assert tr_canons.isdisjoint(te_canons), "Canonical leakage between train and test!"

    diff_dna = [x[0] for x in shared_kh_f10]
    diff_yk = np.array([x[1] for x in shared_kh_f10], dtype=np.float32)
    diff_yh = np.array([x[2] for x in shared_kh_f10], dtype=np.float32)

    return {
        "K562": (k_tr, k_va, k_te),
        "HepG2": (h_tr, h_va, h_te),
        "WTC11": (w_tr_pool, w_va, w_te),
        "diff_KH_f10": (diff_dna, diff_yk, diff_yh),
    }


class MultiCellLegNetPure(nn.Module):
    """Multi-task MPRA-LegNet baseline: shared 5-ch trunk + per-cell-type linear heads."""

    def __init__(self, n_cells: int = 2, channels: int = 32, n_blocks: int = 2, n_bins: int = 4):
        super().__init__()
        self.n_bins = n_bins
        self.stem = nn.Sequential(
            nn.Conv1d(5, channels, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=7) for _ in range(n_blocks)])
        self.feat_dim = channels * (n_bins + 1)
        self.proj = nn.Sequential(
            nn.Linear(self.feat_dim, channels),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.cell_heads = nn.ModuleList([nn.Linear(channels, 1) for _ in range(n_cells)])

    def encode_features(self, x5: torch.Tensor) -> torch.Tensor:
        def _enc(xi):
            h = self.stem(xi)
            for blk in self.blocks:
                h = blk(h)
            return torch.cat([F.adaptive_avg_pool1d(h, self.n_bins).flatten(1), h.max(dim=2).values], dim=1)

        if self.training:
            flip = torch.rand(x5.shape[0], device=x5.device) < 0.5
            x_in = torch.where(flip[:, None, None], rc_seq_tensor(x5), x5)
            return self.proj(_enc(x_in))
        return self.proj(0.5 * (_enc(x5) + _enc(rc_seq_tensor(x5))))

    def forward(self, x5: torch.Tensor, cell_id: int) -> torch.Tensor:
        z = self.encode_features(x5)
        return self.cell_heads[cell_id](z).squeeze(-1)


class ConditionalMuStatMechNet(nn.Module):
    """
    Shared DNA physics + Cell-State Chemical Potentials `mu_m(c)`:
      - Shared `StrandEquivariantStem` (double-stranded motif affinities)
      - Shared `ConditionalThermodynamicStericLayer` conditioned on cell-type chemical
        potential vector `cell_mu[cell_id]` (16 scalars per cell type!)
      - Shared `LegNetBlock` trunk + cell-type linear readout (only `channels + 1` params/cell!)
      - Optional 4-channel real human 64-TF `TFin3D` `PFMC2` v0.3 3D steric tracks.
    """

    def __init__(
        self,
        n_cells: int = 2,
        n_species: int = 16,
        channels: int = 32,
        n_blocks: int = 2,
        n_bins: int = 4,
        bio_dim: int = 20,
        pfmc2_ch: int = 0,
    ):
        super().__init__()
        self.n_bins = n_bins
        self.n_species = n_species
        self.pfmc2_ch = pfmc2_ch
        self.stem = StrandEquivariantStem(
            n_motifs=n_species, aux_channels=3 + pfmc2_ch, out_channels=channels, kernel_size=9
        )
        self.statmech = ConditionalThermodynamicStericLayer(n_species=n_species, footprint=8)
        # Explicit learnable chemical potential shift per cell type: [n_cells, n_species]
        self.cell_mu = nn.Parameter(torch.zeros(n_cells, n_species))
        self.occ_proj = nn.Sequential(
            nn.Conv1d(n_species + 1, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=7) for _ in range(n_blocks)])
        head_in = channels * (n_bins + 1) + n_species + 2 + bio_dim
        self.head_norm = nn.LayerNorm(head_in)
        self.shared_mlp = nn.Sequential(
            nn.Linear(head_in, channels),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.cell_heads = nn.ModuleList([nn.Linear(channels, 1) for _ in range(n_cells)])

    def _encode_one(
        self,
        x7: torch.Tensor,
        x_bio: torch.Tensor,
        mu_vec: torch.Tensor,
        pf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_in = torch.cat([x7, pf], dim=1) if (self.pfmc2_ch > 0 and pf is not None) else x7
        h, s_inv = self.stem(x_in)
        tf_expr = mu_vec.unsqueeze(0).expand(x7.shape[0], -1)  # [N, M]
        occ, p_free, log_z = self.statmech(s_inv, tf_expr=tf_expr)
        h = h + self.occ_proj(torch.cat([occ, p_free], dim=1))
        for blk in self.blocks:
            h = blk(h)
        binned = F.adaptive_avg_pool1d(h, self.n_bins).flatten(1)
        gmax = h.max(dim=2).values
        feats = torch.cat([binned, gmax, occ.sum(dim=2), p_free.mean(dim=2), log_z, x_bio], dim=1)
        return self.shared_mlp(self.head_norm(feats))

    def forward_with_mu(
        self,
        x7: torch.Tensor,
        x_bio: torch.Tensor,
        mu_vec: torch.Tensor,
        head: nn.Linear,
        pf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.training:
            flip = torch.rand(x7.shape[0], device=x7.device) < 0.5
            x_in = torch.where(flip[:, None, None], rc_seq_tensor(x7), x7)
            pf_in = torch.where(flip[:, None, None], torch.flip(pf, dims=[2]), pf) if pf is not None else None
            return head(self._encode_one(x_in, x_bio, mu_vec, pf_in)).squeeze(-1)
        z_f = self._encode_one(x7, x_bio, mu_vec, pf)
        pf_r = torch.flip(pf, dims=[2]) if pf is not None else None
        z_r = self._encode_one(rc_seq_tensor(x7), x_bio, mu_vec, pf_r)
        return head(0.5 * (z_f + z_r)).squeeze(-1)

    def forward(self, x7: torch.Tensor, x_bio: torch.Tensor, cell_id: int, pf: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_with_mu(x7, x_bio, self.cell_mu[cell_id], self.cell_heads[cell_id], pf)


def eval_r2_r(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mse = float(np.mean((y_true - y_pred) ** 2))
    var = float(np.var(y_true)) + 1e-12
    r2 = 1.0 - mse / var
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-12 else 0.0
    return {"r2": round(r2, 4), "r": round(r, 4), "mse": round(mse, 4)}


def main() -> None:
    set_seed(42)
    splits = build_multicell_splits(seed=42)
    (k_tr_dna, k_tr_y), (k_va_dna, k_va_y), (k_te_dna, k_te_y) = splits["K562"]
    (h_tr_dna, h_tr_y), (h_va_dna, h_va_y), (h_te_dna, h_te_y) = splits["HepG2"]
    (w_tr_dna, w_tr_y), (w_va_dna, w_va_y), (w_te_dna, w_te_y) = splits["WTC11"]
    diff_dna, diff_yk, diff_yh = splits["diff_KH_f10"]
    diff_y_true = diff_yk - diff_yh

    print("=" * 106, flush=True)
    print(f"Practice #4: Multi-Cell Human lentiMPRA (K562 + HepG2 -> Few-Shot Unseen WTC11 iPSC)", flush=True)
    print(f"K562={len(k_tr_dna)}/{len(k_va_dna)}/{len(k_te_dna)} | HepG2={len(h_tr_dna)}/{len(h_va_dna)}/{len(h_te_dna)} | Shared fold-10 Diff={len(diff_dna)} | WTC11 test={len(w_te_dna)}", flush=True)
    print("=" * 106, flush=True)

    # Standardize targets per cell line using train-only stats
    stats = {
        0: (float(k_tr_y.mean()), float(k_tr_y.std()) + 1e-8),
        1: (float(h_tr_y.mean()), float(h_tr_y.std()) + 1e-8),
    }
    def norm_y(y, cid): return torch.from_numpy(((y - stats[cid][0]) / stats[cid][1]).astype(np.float32))
    def unnorm_y(p, cid): return p * stats[cid][1] + stats[cid][0]

    # Encode sequences
    k5_tr, k5_va, k5_te = (encode_dna_and_pos_channels(d, False) for d in (k_tr_dna, k_va_dna, k_te_dna))
    h5_tr, h5_va, h5_te = (encode_dna_and_pos_channels(d, False) for d in (h_tr_dna, h_va_dna, h_te_dna))
    d5_te = encode_dna_and_pos_channels(diff_dna, False)

    k7_tr, k7_va, k7_te = (encode_dna_and_pos_channels(d, True) for d in (k_tr_dna, k_va_dna, k_te_dna))
    h7_tr, h7_va, h7_te = (encode_dna_and_pos_channels(d, True) for d in (h_tr_dna, h_va_dna, h_te_dna))
    d7_te = encode_dna_and_pos_channels(diff_dna, True)

    kb_tr, kb_va, kb_te = (torch.from_numpy(poly_at_and_dinuc_features(d)) for d in (k_tr_dna, k_va_dna, k_te_dna))
    hb_tr, hb_va, hb_te = (torch.from_numpy(poly_at_and_dinuc_features(d)) for d in (h_tr_dna, h_va_dna, h_te_dna))
    db_te = torch.from_numpy(poly_at_and_dinuc_features(diff_dna))

    # Precompute 64-TF human TFin3D PFMC2 v0.3 tracks
    t_pf = time.perf_counter()
    h_entries = load_human_pfmc2_entries(max_tfs=64)
    h_clash = build_pfmc2_3d_clash_kernel(h_entries, max_delta=12)
    def get_pf(dna_list):
        outs = []
        for s in range(0, len(dna_list), 512):
            tr, _ = compute_yeast_pfmc2_3d_tracks(dna_list[s : s + 512], h_entries, h_clash)
            outs.append(tr)
        return torch.cat(outs, dim=0)
    kpf_tr, kpf_va, kpf_te = get_pf(k_tr_dna), get_pf(k_va_dna), get_pf(k_te_dna)
    hpf_tr, hpf_va, hpf_te = get_pf(h_tr_dna), get_pf(h_va_dna), get_pf(h_te_dna)
    dpf_te = get_pf(diff_dna)
    print(f"  [precomputed 64-TF human TFin3D PFMC2 v0.3 tracks in {time.perf_counter()-t_pf:.1f}s]", flush=True)

    ky_tr_t, ky_va_t = norm_y(k_tr_y, 0), norm_y(k_va_y, 0)
    hy_tr_t, hy_va_t = norm_y(h_tr_y, 1), norm_y(h_va_y, 1)
    epochs, bs = 18, 256

    # --- 1. Multi-task Pure LegNet (K562 + HepG2) ---
    t0 = time.perf_counter()
    set_seed(42)
    m_pure = MultiCellLegNetPure(n_cells=2, channels=32, n_blocks=2)
    opt = torch.optim.AdamW(m_pure.parameters(), lr=3e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_va, best_st = 1e18, None
    for _ in range(epochs):
        m_pure.train()
        pk, ph = torch.randperm(len(k_tr_y)), torch.randperm(len(h_tr_y))
        for st in range(0, len(k_tr_y), bs):
            ik, ih = pk[st : st + bs], ph[st : st + bs]
            opt.zero_grad()
            loss = 0.5 * (F.mse_loss(m_pure(k5_tr[ik], 0), ky_tr_t[ik]) + F.mse_loss(m_pure(h5_tr[ih], 1), hy_tr_t[ih]))
            loss.backward()
            opt.step()
        sched.step()
        m_pure.eval()
        with torch.no_grad():
            va = 0.5 * (float(F.mse_loss(m_pure(k5_va, 0), ky_va_t)) + float(F.mse_loss(m_pure(h5_va, 1), hy_va_t)))
        if va < best_va:
            best_va, best_st = va, {k: v.detach().clone() for k, v in m_pure.state_dict().items()}
    m_pure.load_state_dict(best_st); m_pure.eval()
    dt1 = time.perf_counter() - t0
    with torch.no_grad():
        rk1 = eval_r2_r(k_te_y, unnorm_y(m_pure(k5_te, 0).numpy(), 0))
        rh1 = eval_r2_r(h_te_y, unnorm_y(m_pure(h5_te, 1).numpy(), 1))
        dp1 = unnorm_y(m_pure(d5_te, 0).numpy(), 0) - unnorm_y(m_pure(d5_te, 1).numpy(), 1)
        rd1 = eval_r2_r(diff_y_true, dp1)
    print(f"1. multitask_legnet_pure       | K562 R2={rk1['r2']:+.4f} | HepG2 R2={rh1['r2']:+.4f} | Diff(K-H) R2={rd1['r2']:+.4f} (r={rd1['r']:+.4f}) | {dt1:.1f}s", flush=True)

    # --- 2 & 3. Conditional-mu StatMech (with and without 64-TF human PFMC2) ---
    def train_cond_mu(use_pfmc2: bool):
        t_s = time.perf_counter()
        set_seed(42)
        m = ConditionalMuStatMechNet(n_cells=2, n_species=16, channels=32, n_blocks=2, bio_dim=20, pfmc2_ch=4 if use_pfmc2 else 0)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_v, best_s = 1e18, None
        for _ in range(epochs):
            m.train()
            pk, ph = torch.randperm(len(k_tr_y)), torch.randperm(len(h_tr_y))
            for st in range(0, len(k_tr_y), bs):
                ik, ih = pk[st : st + bs], ph[st : st + bs]
                opt.zero_grad()
                lk = F.mse_loss(m(k7_tr[ik], kb_tr[ik], 0, kpf_tr[ik] if use_pfmc2 else None), ky_tr_t[ik])
                lh = F.mse_loss(m(h7_tr[ih], hb_tr[ih], 1, hpf_tr[ih] if use_pfmc2 else None), hy_tr_t[ih])
                (0.5 * (lk + lh)).backward()
                opt.step()
            sched.step()
            m.eval()
            with torch.no_grad():
                vk = float(F.mse_loss(m(k7_va, kb_va, 0, kpf_va if use_pfmc2 else None), ky_va_t))
                vh = float(F.mse_loss(m(h7_va, hb_va, 1, hpf_va if use_pfmc2 else None), hy_va_t))
                va = 0.5 * (vk + vh)
            if va < best_v:
                best_v, best_s = va, {k: v.detach().clone() for k, v in m.state_dict().items()}
        m.load_state_dict(best_s); m.eval()
        dt = time.perf_counter() - t_s
        with torch.no_grad():
            rk = eval_r2_r(k_te_y, unnorm_y(m(k7_te, kb_te, 0, kpf_te if use_pfmc2 else None).numpy(), 0))
            rh = eval_r2_r(h_te_y, unnorm_y(m(h7_te, hb_te, 1, hpf_te if use_pfmc2 else None).numpy(), 1))
            dp = unnorm_y(m(d7_te, db_te, 0, dpf_te if use_pfmc2 else None).numpy(), 0) - unnorm_y(m(d7_te, db_te, 1, dpf_te if use_pfmc2 else None).numpy(), 1)
            rd = eval_r2_r(diff_y_true, dp)
        return m, rk, rh, rd, dt

    m_sm, rk2, rh2, rd2, dt2 = train_cond_mu(use_pfmc2=False)
    print(f"2. conditional_mu_statmech     | K562 R2={rk2['r2']:+.4f} | HepG2 R2={rh2['r2']:+.4f} | Diff(K-H) R2={rd2['r2']:+.4f} (r={rd2['r']:+.4f}) | {dt2:.1f}s", flush=True)

    m_pf, rk3, rh3, rd3, dt3 = train_cond_mu(use_pfmc2=True)
    print(f"3. conditional_mu_pfmc2_64tf   | K562 R2={rk3['r2']:+.4f} | HepG2 R2={rh3['r2']:+.4f} | Diff(K-H) R2={rd3['r2']:+.4f} (r={rd3['r']:+.4f}) | {dt3:.1f}s", flush=True)

    # --- Part B: Few-Shot Unseen Cell-Type Transfer to WTC11 iPSC (N = 100 and N = 250) ---
    print("-" * 106, flush=True)
    print("Part B: Few-Shot Transfer to Unseen Cell Type WTC11 iPSC (Frozen K562+HepG2 DNA Physics)", flush=True)
    print("-" * 106, flush=True)
    w5_va, w5_te = encode_dna_and_pos_channels(w_va_dna, False), encode_dna_and_pos_channels(w_te_dna, False)
    w7_va, w7_te = encode_dna_and_pos_channels(w_va_dna, True), encode_dna_and_pos_channels(w_te_dna, True)
    wb_va, wb_te = torch.from_numpy(poly_at_and_dinuc_features(w_va_dna)), torch.from_numpy(poly_at_and_dinuc_features(w_te_dna))
    wpf_va, wpf_te = get_pf(w_va_dna), get_pf(w_te_dna)

    fewshot_results = {}
    for n_shot in (100, 250):
        sub_dna, sub_y = w_tr_dna[:n_shot], w_tr_y[:n_shot]
        wm, ws = float(sub_y.mean()), float(sub_y.std()) + 1e-8
        wy_tr = torch.from_numpy(((sub_y - wm) / ws).astype(np.float32))
        wy_va = torch.from_numpy(((w_va_y - wm) / ws).astype(np.float32))
        w5_tr = encode_dna_and_pos_channels(sub_dna, False)
        w7_tr = encode_dna_and_pos_channels(sub_dna, True)
        wb_tr = torch.from_numpy(poly_at_and_dinuc_features(sub_dna))
        wpf_tr = get_pf(sub_dna)

        # B0. From-scratch Pure LegNet on N_shot WTC11 sequences
        set_seed(42)
        m_scr = MultiCellLegNetPure(n_cells=1, channels=32, n_blocks=2)
        opt = torch.optim.AdamW(m_scr.parameters(), lr=3e-3, weight_decay=5e-2)
        best_v, best_s = 1e18, None
        for _ in range(25):
            m_scr.train(); opt.zero_grad()
            F.mse_loss(m_scr(w5_tr, 0), wy_tr).backward(); opt.step()
            m_scr.eval()
            with torch.no_grad(): v = float(F.mse_loss(m_scr(w5_va, 0), wy_va))
            if v < best_v: best_v, best_s = v, {k: v_.detach().clone() for k, v_ in m_scr.state_dict().items()}
        m_scr.load_state_dict(best_s); m_scr.eval()
        with torch.no_grad():
            r_scr = eval_r2_r(w_te_y, m_scr(w5_te, 0).numpy() * ws + wm)

        # B1. Frozen Pure LegNet trunk -> fit ONLY new linear head (33 params)
        m_pure.eval()
        with torch.no_grad():
            z_tr, z_va, z_te = m_pure.encode_features(w5_tr), m_pure.encode_features(w5_va), m_pure.encode_features(w5_te)
        set_seed(42)
        head_pure = nn.Linear(32, 1)
        opt = torch.optim.AdamW(head_pure.parameters(), lr=2e-2, weight_decay=1e-1)
        best_v, best_s = 1e18, None
        for _ in range(100):
            opt.zero_grad(); F.mse_loss(head_pure(z_tr).squeeze(-1), wy_tr).backward(); opt.step()
            with torch.no_grad(): v = float(F.mse_loss(head_pure(z_va).squeeze(-1), wy_va))
            if v < best_v: best_v, best_s = v, {k: v_.detach().clone() for k, v_ in head_pure.state_dict().items()}
        head_pure.load_state_dict(best_s)
        with torch.no_grad():
            r_tp = eval_r2_r(w_te_y, head_pure(z_te).squeeze(-1).numpy() * ws + wm)

        # B2 & B3. Frozen Conditional-mu StatMech -> fit ONLY mu_WTC11 (16 scalars) + linear head (33 params) = 49 params!
        def adapt_cond_mu(m: ConditionalMuStatMechNet, use_pf: bool):
            m.eval()
            set_seed(42)
            mu_new = nn.Parameter(m.cell_mu.detach().mean(dim=0).clone())  # 16 scalars!
            head_new = nn.Linear(32, 1)
            opt = torch.optim.AdamW([mu_new, *head_new.parameters()], lr=2e-2, weight_decay=5e-2)
            best_v, best_m, best_h = 1e18, mu_new.detach().clone(), {k: v_.detach().clone() for k, v_ in head_new.state_dict().items()}
            for _ in range(30):
                opt.zero_grad()
                p_tr = m.forward_with_mu(w7_tr, wb_tr, mu_new, head_new, wpf_tr if use_pf else None)
                F.mse_loss(p_tr, wy_tr).backward()
                opt.step()
                with torch.no_grad():
                    p_va = m.forward_with_mu(w7_va, wb_va, mu_new, head_new, wpf_va if use_pf else None)
                    v = float(F.mse_loss(p_va, wy_va))
                if v < best_v:
                    best_v = v
                    best_m = mu_new.detach().clone()
                    best_h = {k: v_.detach().clone() for k, v_ in head_new.state_dict().items()}
            head_new.load_state_dict(best_h)
            with torch.no_grad():
                p_te = m.forward_with_mu(w7_te, wb_te, best_m, head_new, wpf_te if use_pf else None).numpy() * ws + wm
            return eval_r2_r(w_te_y, p_te), best_m, head_new

        r_tsm, mu_w_sm, hd_w_sm = adapt_cond_mu(m_sm, use_pf=False)
        r_tpf, mu_w_pf, hd_w_pf = adapt_cond_mu(m_pf, use_pf=True)
        fewshot_results[f"N={n_shot}"] = {
            "from_scratch_legnet": r_scr,
            "transfer_legnet_pure_head": r_tp,
            "transfer_cond_mu_statmech": r_tsm,
            "transfer_cond_mu_pfmc2_64tf": r_tpf,
        }
        print(
            f"WTC11 N={n_shot:3d} | scratch={r_scr['r2']:+.4f} | pure_head={r_tp['r2']:+.4f} | "
            f"cond_mu_sm={r_tsm['r2']:+.4f} (r={r_tsm['r']:+.4f}) | cond_mu_pfmc2={r_tpf['r2']:+.4f} (r={r_tpf['r']:+.4f})",
            flush=True,
        )

    # GAME Native == Local HTTP verification on conditional_mu_pfmc2_64tf (K562 head)
    def pred_k562_pfmc2(dna_list: List[str]) -> np.ndarray:
        x7 = encode_dna_and_pos_channels(dna_list, True)
        xb = torch.from_numpy(poly_at_and_dinuc_features(dna_list))
        pf = get_pf(dna_list)
        with torch.no_grad():
            return unnorm_y(m_pf(x7, xb, 0, pf).numpy().astype(np.float64), 0)

    srv, url = start_local_game_server(pred_k562_pfmc2)
    try:
        http_fn = make_http_game_client(url)
        nat_y = pred_k562_pfmc2(k_te_dna[:64])
        http_y = http_fn(k_te_dna[:64])
        max_diff = float(np.max(np.abs(nat_y - http_y)))
        assert max_diff < 1e-6, f"GAME mismatch: {max_diff}"
        print(f"GAME Native == Local HTTP VERIFIED (max_abs_diff={max_diff:.2e})", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()

    out_path = THIS_DIR / "results" / "human_3cell_conditional_mu_game.json"
    out_path.write_text(
        json.dumps(
            {
                "dataset": "Agarwal et al. / MPRA-LegNet Human K562 + HepG2 -> Few-Shot Unseen WTC11 iPSC (200-bp core, official folds 1-8/9/10)",
                "partA_multicell": {
                    "multitask_legnet_pure": {"K562": rk1, "HepG2": rh1, "Diff_K_minus_H": rd1},
                    "conditional_mu_statmech": {"K562": rk2, "HepG2": rh2, "Diff_K_minus_H": rd2},
                    "conditional_mu_pfmc2_64tf": {"K562": rk3, "HepG2": rh3, "Diff_K_minus_H": rd3},
                },
                "partB_fewshot_unseen_wtc11": fewshot_results,
                "game_equivalence": {"max_abs_diff": max_diff},
            },
            indent=2,
        )
    )
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
