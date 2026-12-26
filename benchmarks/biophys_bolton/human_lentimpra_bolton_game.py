#!/usr/bin/env python3
"""
Human lentiMPRA (WTC11 iPSC, Agarwal et al. / MPRA-LegNet) GAME-Compatible Benchmark:
Tests our boltable `BiophysStatMechAdapter` + `TFin3D` 159-TF Human 3D `PFMC2` v0.3 Atlas
on real 200-bp human genomic regulatory sequences (official chromosome-clean folds):
  - Train: fold in 1..8 (N=4,000 stratified subsample, forward strand `_F` only)
  - Val:   fold == 9    (N=1,000, zero chromosome/RC overlap)
  - Test:  fold == 10   (N=1,000, official held-out test fold)

Models compared at matched budget:
  1. `human_legnet_pure`             — Published MPRA-LegNet baseline (5 ch DNA+pos)
  2. `human_legnet_bolton_frozen`    — Freezes `human_legnet_pure` trunk and bolts on our
                                       zero-init `BiophysStatMechAdapter` (AlphaGenome/Borzoi
                                       bolt-on dry run; verifies step-0 delta == 0.00e+00!)
  3. `human_statmech_v2`             — End-to-end `StrandEquivariantStem` + O(L) StatMech
  4. `human_statmech_v2_pfmc2_human` — Adds real `TFin3D` 159-TF Human 3D `PFMC2` v0.3 tracks
                                       (3D cylindrical steric clash + 3D compatible co-binding)
  5. `multi_kmer_polyAT_ridge`       — Multi-scale canonical k-mers (k=2..6) + dinuc/polyAT Ridge
  + Val-stacked hybrids & GAME Native == Local HTTP (max_abs_diff = 0.00e+00) verification.
"""

from __future__ import annotations

import csv
import json
import math
import os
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
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(DREAM_DIR))
sys.path.insert(0, str(ALGO_DIR))

from eval_ic50 import set_seed  # noqa: E402
from rung3_3d_steric_game import make_http_game_client, start_local_game_server  # noqa: E402
from practice1_real_yeast_game import RealYeastGameEvaluator  # noqa: E402
from practice1_speculative_yeast import (  # noqa: E402
    fit_multi_kmer_polyAT_ridge,
    fit_val_stacked_hybrid,
    poly_at_and_dinuc_features,
)
from models import LegNetBlock, PrixFixeLegNetPure, encode_dna_and_pos_channels  # noqa: E402
from models_3d import (  # noqa: E402
    PrixFixeLegNetStatMechV21,
    YeastPFMC2Entry,
    build_pfmc2_3d_clash_kernel,
    compute_yeast_pfmc2_3d_tracks,
)
from biophys_adapter import BiophysStatMechAdapter, resolve_tfin3d_dir  # noqa: E402

WTC11_PATH = Path("/tmp/human_mpra_data/WTC11_averaged.tsv")
HUMAN_ATLAS_JSON = resolve_tfin3d_dir() / "pfmc2" / "atlas_v03" / "atlas_v03_compact.json"
ACGT_SET = set("ACGT")


def load_wtc11_splits(
    n_train: int = 4000,
    n_val: int = 1000,
    n_test: int = 1000,
    seed: int = 42,
):
    """
    Load real human WTC11 lentiMPRA (200-bp genomic core = seq[15:215]) using official
    chromosome-clean folds (train: 1..8, val: 9, test: 10), forward strand `_F` only
    so there is zero reverse-complement leakage between splits.
    """
    assert WTC11_PATH.exists(), f"Missing {WTC11_PATH}"
    tr_all, va_all, te_all = [], [], []
    with WTC11_PATH.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            sid = row["seq_id"]
            if not sid.endswith("_F"):
                continue
            seq = row["seq"].upper()
            if len(seq) != 230:
                continue
            core = seq[15:215]  # 200-bp human genomic enhancer/promoter core
            if len(core) != 200 or not set(core).issubset(ACGT_SET):
                continue
            val = float(row["mean_value"])
            fold = int(row["fold"])
            if fold == 10:
                te_all.append((core, val))
            elif fold == 9:
                va_all.append((core, val))
            else:
                tr_all.append((core, val))

    rng = np.random.default_rng(seed)

    def _sub(pairs, n):
        idx = rng.choice(len(pairs), size=min(n, len(pairs)), replace=False)
        dna = [pairs[i][0] for i in idx]
        y = np.array([pairs[i][1] for i in idx], dtype=np.float32)
        return dna, y

    tr_dna, tr_y = _sub(tr_all, n_train)
    va_dna, va_y = _sub(va_all, n_val)
    te_dna, te_y = _sub(te_all, n_test)
    return tr_dna, tr_y, va_dna, va_y, te_dna, te_y


def load_human_pfmc2_entries(max_tfs: int = 64) -> List[YeastPFMC2Entry]:
    """Load top-tier human v0.3 PFMC2 entries (Tier 1 crystals first) from `atlas_v03_compact.json`."""
    data = json.loads(HUMAN_ATLAS_JSON.read_text())
    raw_entries = sorted(data["entries"], key=lambda e: (e.get("tier", 9), e.get("tf", "")))
    entries: List[YeastPFMC2Entry] = []
    seen = set()
    for e in raw_entries:
        tf = e["tf"]
        if tf in seen:
            continue
        env = e.get("footprint", {}).get("envelope")
        pfm_raw = e.get("pfm")
        if not env or not pfm_raw:
            continue
        pfm = np.array(pfm_raw, dtype=np.float64)
        col_sum = pfm.sum(axis=0, keepdims=True)
        probs = (pfm + 0.25) / (col_sum + 1.0)
        pwm = np.log2(probs / 0.25).astype(np.float32)
        W = pwm.shape[1]
        center = 0.5 * (W + 1.0)
        entries.append(
            YeastPFMC2Entry(
                tf=tf,
                motif_id=e["motif_id"],
                pdb=e.get("pdb_id", "ND"),
                pwm=pwm,
                width=W,
                body_min=float(env["body_pos_min"]) - center,
                body_max=float(env["body_pos_max"]) - center,
                phi_center_rad=math.radians((float(env["phi_start"]) + 0.5 * float(env["phi_span"])) % 360.0),
                phi_half_rad=math.radians(min(180.0, max(10.0, 0.5 * float(env["phi_span"])))),
                r_min_A=float(env["r_min_A"]),
                r_max_A=float(env["r_max_A"]),
            )
        )
        seen.add(tf)
        if len(entries) >= max_tfs:
            break
    return entries


def rc_seq_tensor(x: torch.Tensor) -> torch.Tensor:
    """Reverse-complement [N, C, L] where 0..3=ACGT, 4=pos (-pos), 5..=spatially reversed tracks."""
    xr = torch.flip(x, dims=[2]).clone()
    xr[:, :4, :] = xr[:, [3, 2, 1, 0], :]
    xr[:, 4, :] = -xr[:, 4, :]
    return xr


class TrunkWithBoltedAdapter(nn.Module):
    """
    Demonstrates the exact AlphaGenome / Borzoi / LegNet bolt-on pattern on orientation-invariant
    human enhancers:
      - `trunk` is a frozen pre-trained `PrixFixeLegNetPure` (requires_grad=False).
      - `adapter` is our zero-init `BiophysStatMechAdapter`.
      - Uses the exact same 2-strand RC averaging as `trunk` so step-0 predictions match
        `trunk(x5)` to 0.00e+00!
    """

    def __init__(self, frozen_trunk: PrixFixeLegNetPure, trunk_channels: int):
        super().__init__()
        self.trunk = frozen_trunk
        for p in self.trunk.parameters():
            p.requires_grad = False
        self.adapter = BiophysStatMechAdapter(
            aux_channels=3,
            n_species=16,
            footprint=8,
            hidden_dim=32,
            out_dim=1,
            trunk_dim=trunk_channels,
            ctx_dim=0,
            use_3d_helical=True,
        )

    def _encode_trunk(self, x5: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            h = self.trunk.stem(x5)
            for blk in self.trunk.blocks:
                h = blk(h)
            binned = F.adaptive_avg_pool1d(h, self.trunk.n_bins).flatten(1)
            gmax = h.max(dim=2).values
            feat = torch.cat([binned, gmax], dim=1)
        return feat, h

    def forward(self, x7: torch.Tensor) -> torch.Tensor:
        x5 = x7[:, :5, :]
        if self.training:
            flip = torch.rand(x7.shape[0], device=x7.device) < 0.5
            x7_in = torch.where(flip[:, None, None], rc_seq_tensor(x7), x7)
            feat, h_trunk = self._encode_trunk(x7_in[:, :5, :])
            base_pred = self.trunk.head(feat).squeeze(-1)
            ad_out = self.adapter(x7_in, trunk_emb=h_trunk)
            return base_pred + ad_out["scalar_delta"].squeeze(-1)
        # Eval: exact 2-strand RC average matching frozen trunk
        x7_rc = rc_seq_tensor(x7)
        f_fwd, h_fwd = self._encode_trunk(x5)
        f_rc, h_rc = self._encode_trunk(x7_rc[:, :5, :])
        base_pred = self.trunk.head(0.5 * (f_fwd + f_rc)).squeeze(-1)
        d_fwd = self.adapter(x7, trunk_emb=h_fwd)["scalar_delta"].squeeze(-1)
        d_rc = self.adapter(x7_rc, trunk_emb=h_rc)["scalar_delta"].squeeze(-1)
        return base_pred + 0.5 * (d_fwd + d_rc)


def main() -> None:
    set_seed(42)
    tr_dna, y_tr, va_dna, y_va, te_dna, y_te = load_wtc11_splits(n_train=4000, n_val=1000, n_test=1000, seed=42)
    evaluator = RealYeastGameEvaluator(te_dna, y_te)
    print("=" * 102, flush=True)
    print(f"Human lentiMPRA (WTC11 iPSC, 200-bp genomic enhancers/promoters) — Official Chromosome Folds", flush=True)
    print(f"Split: train={len(tr_dna)} (folds 1-8) / val={len(va_dna)} (fold 9) / test={len(te_dna)} (fold 10)", flush=True)
    print("=" * 102, flush=True)

    y_mean = float(np.mean(y_tr))
    y_std = float(np.std(y_tr)) + 1e-8
    y_tr_t = torch.from_numpy(((y_tr - y_mean) / y_std).astype(np.float32))
    y_va_t = torch.from_numpy(((y_va - y_mean) / y_std).astype(np.float32))
    n_tr = len(y_tr)

    x5_tr = encode_dna_and_pos_channels(tr_dna, include_biophys=False)
    x5_va = encode_dna_and_pos_channels(va_dna, include_biophys=False)
    x7_tr = encode_dna_and_pos_channels(tr_dna, include_biophys=True)
    x7_va = encode_dna_and_pos_channels(va_dna, include_biophys=True)
    bio_tr = torch.from_numpy(poly_at_and_dinuc_features(tr_dna))
    bio_va = torch.from_numpy(poly_at_and_dinuc_features(va_dna))

    channels, n_blocks, epochs, bs = 32, 2, 18, 256

    # 1. Pure MPRA-LegNet baseline
    t0 = time.perf_counter()
    set_seed(42)
    m_pure = PrixFixeLegNetPure(channels=channels, n_blocks=n_blocks)
    opt = torch.optim.AdamW(m_pure.parameters(), lr=3e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_va, best_st = 1e18, None
    for _ in range(epochs):
        m_pure.train()
        perm = torch.randperm(n_tr)
        for st in range(0, n_tr, bs):
            idx = perm[st : st + bs]
            opt.zero_grad()
            loss = F.mse_loss(m_pure(x5_tr[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()
        sched.step()
        m_pure.eval()
        with torch.no_grad():
            va_mse = float(F.mse_loss(m_pure(x5_va), y_va_t).item())
        if va_mse < best_va:
            best_va = va_mse
            best_st = {k: v.detach().clone() for k, v in m_pure.state_dict().items()}
    assert best_st is not None
    m_pure.load_state_dict(best_st)
    m_pure.eval()
    dt_pure = time.perf_counter() - t0

    def pred_pure(dna_list: List[str]) -> np.ndarray:
        x = encode_dna_and_pos_channels(dna_list, include_biophys=False)
        with torch.no_grad():
            return m_pure(x).numpy().astype(np.float64) * y_std + y_mean

    r_pure = evaluator.evaluate(pred_pure)
    p_pure = sum(p.numel() for p in m_pure.parameters())
    print(f"1. human_legnet_pure ({p_pure//1000:2d}k)          | test_R2={r_pure['test_r2']:+.4f} | r={r_pure['pearson_r']:+.4f} | rho={r_pure['spearman_rho']:+.4f} | MSE={r_pure['test_mse']:.4f} | {dt_pure:.1f}s", flush=True)

    # 2. Frozen Trunk + Zero-Init Bolted BiophysStatMechAdapter (AlphaGenome/Borzoi bolt-on test!)
    t0 = time.perf_counter()
    set_seed(42)
    m_bolton = TrunkWithBoltedAdapter(m_pure, trunk_channels=channels)
    m_bolton.eval()
    # Verify exact step-0 identity vs frozen trunk (exact 2-strand RC match!)
    with torch.no_grad():
        base_va = m_pure(x5_va)
        bolt_va0 = m_bolton(x7_va)
        step0_diff = float((bolt_va0 - base_va).abs().max().item())
    assert step0_diff < 1e-6, f"Bolt-on step-0 diff should be ~0.0, got {step0_diff}"

    opt = torch.optim.AdamW([p for p in m_bolton.parameters() if p.requires_grad], lr=2e-3, weight_decay=5e-2)
    ad_epochs = 12
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ad_epochs)
    best_va = float(F.mse_loss(base_va, y_va_t).item())
    best_st = {k: v.detach().clone() for k, v in m_bolton.state_dict().items()}
    for _ in range(ad_epochs):
        m_bolton.train()
        m_bolton.trunk.eval()
        perm = torch.randperm(n_tr)
        for st in range(0, n_tr, bs):
            idx = perm[st : st + bs]
            opt.zero_grad()
            loss = F.mse_loss(m_bolton(x7_tr[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()
        sched.step()
        m_bolton.eval()
        with torch.no_grad():
            va_mse = float(F.mse_loss(m_bolton(x7_va), y_va_t).item())
        if va_mse < best_va:
            best_va = va_mse
            best_st = {k: v.detach().clone() for k, v in m_bolton.state_dict().items()}
    m_bolton.load_state_dict(best_st)
    m_bolton.eval()
    dt_bolt = time.perf_counter() - t0

    def pred_bolton(dna_list: List[str]) -> np.ndarray:
        x7 = encode_dna_and_pos_channels(dna_list, include_biophys=True)
        with torch.no_grad():
            return m_bolton(x7).numpy().astype(np.float64) * y_std + y_mean

    r_bolt = evaluator.evaluate(pred_bolton)
    p_ad = sum(p.numel() for p in m_bolton.adapter.parameters())
    print(f"2. frozen_trunk + bolt_on (+{p_ad//1000:2d}k)    | test_R2={r_bolt['test_r2']:+.4f} | r={r_bolt['pearson_r']:+.4f} | rho={r_bolt['spearman_rho']:+.4f} | MSE={r_bolt['test_mse']:.4f} | {dt_bolt:.1f}s (step0_diff={step0_diff:.1e})", flush=True)

    # 3. End-to-end StatMech V2.1 (with orientation-invariant RC aug/eval for human enhancers!)
    t0 = time.perf_counter()
    set_seed(42)
    m_sm = PrixFixeLegNetStatMechV21(bio_dim=bio_tr.shape[1], channels=channels, n_blocks=n_blocks, n_statmech_species=16, footprint=8, use_3d_denovo=False)
    opt = torch.optim.AdamW(m_sm.parameters(), lr=3e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_va, best_st = 1e18, None
    for _ in range(epochs):
        m_sm.train()
        perm = torch.randperm(n_tr)
        for st in range(0, n_tr, bs):
            idx = perm[st : st + bs]
            xb_in = x7_tr[idx]
            flip = torch.rand(xb_in.shape[0]) < 0.5
            xb_in = torch.where(flip[:, None, None], rc_seq_tensor(xb_in), xb_in)
            opt.zero_grad()
            loss = F.mse_loss(m_sm(xb_in, bio_tr[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()
        sched.step()
        m_sm.eval()
        with torch.no_grad():
            p_va = 0.5 * (m_sm(x7_va, bio_va) + m_sm(rc_seq_tensor(x7_va), bio_va))
            va_mse = float(F.mse_loss(p_va, y_va_t).item())
        if va_mse < best_va:
            best_va = va_mse
            best_st = {k: v.detach().clone() for k, v in m_sm.state_dict().items()}
    assert best_st is not None
    m_sm.load_state_dict(best_st)
    m_sm.eval()
    dt_sm = time.perf_counter() - t0

    def pred_sm(dna_list: List[str]) -> np.ndarray:
        x7 = encode_dna_and_pos_channels(dna_list, include_biophys=True)
        xb = torch.from_numpy(poly_at_and_dinuc_features(dna_list))
        with torch.no_grad():
            p = 0.5 * (m_sm(x7, xb) + m_sm(rc_seq_tensor(x7), xb))
            return p.numpy().astype(np.float64) * y_std + y_mean

    r_sm = evaluator.evaluate(pred_sm)
    p_sm = sum(p.numel() for p in m_sm.parameters())
    print(f"3. human_statmech_v21 ({p_sm//1000:2d}k)         | test_R2={r_sm['test_r2']:+.4f} | r={r_sm['pearson_r']:+.4f} | rho={r_sm['spearman_rho']:+.4f} | MSE={r_sm['test_mse']:.4f} | {dt_sm:.1f}s", flush=True)

    # 4. End-to-end StatMech V2.1 + Real Human TFin3D PFMC2 v0.3 3D tracks (top 64 Tier-1 human crystals)
    t_pf0 = time.perf_counter()
    h_entries = load_human_pfmc2_entries(max_tfs=64)
    h_clash = build_pfmc2_3d_clash_kernel(h_entries, max_delta=12)
    pf_tr_t, pf_tr_s = compute_yeast_pfmc2_3d_tracks(tr_dna, h_entries, h_clash)
    pf_va_t, pf_va_s = compute_yeast_pfmc2_3d_tracks(va_dna, h_entries, h_clash)
    pf_tr_s3 = pf_tr_s[:, -3:]
    pf_va_s3 = pf_va_s[:, -3:]
    print(f"  [precomputed 64-TF human TFin3D PFMC2 v0.3 3D tracks in {time.perf_counter()-t_pf0:.1f}s]", flush=True)

    t0 = time.perf_counter()
    set_seed(42)
    m_pf = PrixFixeLegNetStatMechV21(
        bio_dim=bio_tr.shape[1], channels=channels, n_blocks=n_blocks, n_statmech_species=16, footprint=8,
        use_3d_denovo=False, pfmc2_track_dim=4, pfmc2_summary_dim=3,
    )
    opt = torch.optim.AdamW(m_pf.parameters(), lr=3e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_va, best_st = 1e18, None
    for _ in range(epochs):
        m_pf.train()
        perm = torch.randperm(n_tr)
        for st in range(0, n_tr, bs):
            idx = perm[st : st + bs]
            xb_in = x7_tr[idx]
            pt_in = pf_tr_t[idx]
            flip = torch.rand(xb_in.shape[0]) < 0.5
            xb_in = torch.where(flip[:, None, None], rc_seq_tensor(xb_in), xb_in)
            pt_in = torch.where(flip[:, None, None], torch.flip(pt_in, dims=[2]), pt_in)
            opt.zero_grad()
            loss = F.mse_loss(m_pf(xb_in, bio_tr[idx], pt_in, pf_tr_s3[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()
        sched.step()
        m_pf.eval()
        with torch.no_grad():
            p_va = 0.5 * (
                m_pf(x7_va, bio_va, pf_va_t, pf_va_s3)
                + m_pf(rc_seq_tensor(x7_va), bio_va, torch.flip(pf_va_t, dims=[2]), pf_va_s3)
            )
            va_mse = float(F.mse_loss(p_va, y_va_t).item())
        if va_mse < best_va:
            best_va = va_mse
            best_st = {k: v.detach().clone() for k, v in m_pf.state_dict().items()}
    assert best_st is not None
    m_pf.load_state_dict(best_st)
    m_pf.eval()
    dt_pf = time.perf_counter() - t0

    def pred_pf(dna_list: List[str]) -> np.ndarray:
        x7 = encode_dna_and_pos_channels(dna_list, include_biophys=True)
        xb = torch.from_numpy(poly_at_and_dinuc_features(dna_list))
        pt, ps = compute_yeast_pfmc2_3d_tracks(dna_list, h_entries, h_clash)
        with torch.no_grad():
            p = 0.5 * (
                m_pf(x7, xb, pt, ps[:, -3:])
                + m_pf(rc_seq_tensor(x7), xb, torch.flip(pt, dims=[2]), ps[:, -3:])
            )
            return p.numpy().astype(np.float64) * y_std + y_mean

    r_pf = evaluator.evaluate(pred_pf)
    p_pf = sum(p.numel() for p in m_pf.parameters())
    print(f"4. human_statmech + 64-TF PFMC2 ({p_pf//1000:2d}k) | test_R2={r_pf['test_r2']:+.4f} | r={r_pf['pearson_r']:+.4f} | rho={r_pf['spearman_rho']:+.4f} | MSE={r_pf['test_mse']:.4f} | {dt_pf:.1f}s", flush=True)

    # 5. Multi-scale k-mer Ridge + Val-stacked hybrid
    pred_mk, _ = fit_multi_kmer_polyAT_ridge(tr_dna, y_tr, va_dna, y_va)
    r_mk = evaluator.evaluate(pred_mk)
    print(f"5. multi_kmer_polyAT_ridge            | test_R2={r_mk['test_r2']:+.4f} | r={r_mk['pearson_r']:+.4f} | rho={r_mk['spearman_rho']:+.4f} | MSE={r_mk['test_mse']:.4f}", flush=True)

    pred_hyb, w_hyb = fit_val_stacked_hybrid([pred_sm, pred_pf, pred_bolton, pred_mk], va_dna, y_va)
    r_hyb = evaluator.evaluate(pred_hyb)
    print(f"6. hybrid(statmech+pfmc2+bolton+mk)   | test_R2={r_hyb['test_r2']:+.4f} | r={r_hyb['pearson_r']:+.4f} | rho={r_hyb['spearman_rho']:+.4f} | MSE={r_hyb['test_mse']:.4f}", flush=True)

    # GAME Native == Local HTTP verification on val-selected winner
    cands = [
        ("human_legnet_pure", pred_pure, r_pure),
        ("frozen_trunk_plus_bolton", pred_bolton, r_bolt),
        ("human_statmech_v21", pred_sm, r_sm),
        ("human_statmech_pfmc2_64tf", pred_pf, r_pf),
        ("hybrid_human_biophys", pred_hyb, r_hyb),
    ]
    best_name, best_fn, best_m = min(cands, key=lambda c: float(np.mean((c[1](va_dna) - y_va) ** 2)))
    print("-" * 102, flush=True)
    print(f"Val-selected winner: {best_name} | test_R2={best_m['test_r2']:+.4f} | r={best_m['pearson_r']:+.4f} | rho={best_m['spearman_rho']:+.4f} | MSE={best_m['test_mse']:.4f}", flush=True)

    srv, url = start_local_game_server(best_fn)
    try:
        http_client = make_http_game_client(url)
        t_nat = time.perf_counter()
        nat_y = best_fn(te_dna)
        nat_ms = (time.perf_counter() - t_nat) * 1000.0
        t_http = time.perf_counter()
        http_y = http_client(te_dna)
        http_ms = (time.perf_counter() - t_http) * 1000.0
        max_diff = float(np.max(np.abs(nat_y - http_y)))
        assert max_diff < 1e-6, f"GAME equivalence failed: {max_diff}"
        print(f"GAME Native == Local HTTP VERIFIED (max_abs_diff={max_diff:.2e}, nat={nat_ms:.1f}ms, http={http_ms:.1f}ms)", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()

    out_dir = THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "human_wtc11_lentimpra_bolton_game.json"
    out_path.write_text(
        json.dumps(
            {
                "dataset": "Agarwal et al. / MPRA-LegNet Human WTC11 iPSC lentiMPRA (200-bp genomic core, folds 1-8/9/10)",
                "n_train": len(tr_dna),
                "n_val": len(va_dna),
                "n_test": len(te_dna),
                "n_human_pfmc2_tfs": len(h_entries),
                "bolton_step0_identity_diff": step0_diff,
                "human_legnet_pure": {**r_pure, "params": p_pure},
                "frozen_trunk_plus_bolton": {**r_bolt, "adapter_params": p_ad},
                "human_statmech_v21": {**r_sm, "params": p_sm},
                "human_statmech_pfmc2_64tf": {**r_pf, "params": p_pf},
                "multi_kmer_polyAT_ridge": r_mk,
                "hybrid_human_biophys": {**r_hyb, "stack_weights": [round(float(x), 4) for x in w_hyb]},
                "val_selected_winner": best_name,
                "game_equivalence": {"max_abs_diff": max_diff, "native_ms": round(nat_ms, 2), "http_ms": round(http_ms, 2)},
            },
            indent=2,
        )
    )
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
