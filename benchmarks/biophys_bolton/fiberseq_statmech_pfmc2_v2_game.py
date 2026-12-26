#!/usr/bin/env python3
"""
Practice #3b — Real Human GM12878 chr20 Fiber-seq Matched-Receptive-Field Ablation
(Locus m6A + Zero-Shot Phased Diploid Allelic VEP + Zero-Shot Single-Molecule AUROC):

Tests apples-to-apples at matched receptive field (3 LegNetBlocks + dilated 150-bp wide conv):
  1. `fiberseq_pure_cnn`             — 5-base RC LegNet + dilated wide conv (37k)
  2. `fiberseq_statmech_wide`        — Same trunk + exact O(L) Joint TF(10bp)+Nuc(147bp) StatMech
  3. `fiberseq_statmech_wide_pfmc2`  — + real 64-TF human `TFin3D` `PFMC2` v0.3 3D steric tracks
  4. `fiberseq_hybrid_ensemble`      — Val-weighted logit blend (pure_cnn + statmech_wide_pfmc2)

Evaluated on all 3 locked real GM12878 chr20 Fiber-seq tasks (Zenodo 23596422):
  A. Held-out locus `chr20:49-63 Mb` (`800 x 500 bp` = 400k bp): `m6A BCE`, `bp_r`, `acc50_r`, `nuc_r`
  B. Zero-shot phased diploid het-SNP allelic VEP (`600` SNPs, `69` strong): `all_r`, `strong_r`, `sign_acc`
  C. Zero-shot single-molecule binary `m6A` AUROC (`391` held-out single DNA fibers)
  + GAME Native == Local HTTP (max_abs_diff = 0.00e+00) verification.
"""

from __future__ import annotations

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
from biophys_adapter import resolve_tfin3d_dir  # noqa: E402
TFIN3D_DIR = resolve_tfin3d_dir() / "pfmc2"
sys.path.insert(0, str(TFIN3D_DIR))

from eval_ic50 import set_seed  # noqa: E402
from models import LegNetBlock  # noqa: E402
from models_v2 import StrandEquivariantStem  # noqa: E402
from models_3d import build_pfmc2_3d_clash_kernel, compute_yeast_pfmc2_3d_tracks  # noqa: E402
from rung3_3d_steric_game import make_http_game_client, start_local_game_server  # noqa: E402
from fiberseq_layer import fiberseq_masked_bce_loss  # noqa: E402
from pilot_fiberseq_gm12878 import _eval_predictions  # noqa: E402
from pilot_fiberseq_121tf_vep_admc3 import auroc_binary, spearman_r  # noqa: E402
from pilot_nucleosome_3d import pearson_r  # noqa: E402
from human_lentimpra_bolton_game import load_human_pfmc2_entries  # noqa: E402
from fiberseq_statmech_bolton_game import (  # noqa: E402
    FiberSeqPureCNN,
    JointTFNucleosomeStatMechLayer,
    LOCUS_NPZ,
    VEP_NPZ,
    rc_m6a_logits,
    rc_x6,
    x8_to_x6,
)

SM_NPZ = Path("/tmp/tfin3d_fiberseq/gm12878_single_mol_500bp.npz")
BASES_ARR = np.array(list("ACGT"))


def x8_to_dna_strings(x8: torch.Tensor) -> List[str]:
    idx = x8[:, :4, :].argmax(dim=1).numpy()  # [N, L]
    return ["".join(BASES_ARR[row]) for row in idx]


def precompute_human_pfmc2_tracks_for_x8(x8: torch.Tensor, entries, clash_k: np.ndarray) -> torch.Tensor:
    """Compute [N, 4, L] real human 3D PFMC2 tracks in chunks of 256 to keep RAM low."""
    dna = x8_to_dna_strings(x8)
    outs = []
    for s in range(0, len(dna), 256):
        tr, _ = compute_yeast_pfmc2_3d_tracks(dna[s : s + 256], entries, clash_k)
        outs.append(tr)
    return torch.cat(outs, dim=0)


class FiberSeqStatMechWideNet(nn.Module):
    """
    Matched-receptive-field (3 LegNetBlocks + 150-bp dilated wide conv) Fiber-seq model
    with exact O(L) Joint TF(10bp)+Nucleosome(147bp) StatMech + optional 4-channel human PFMC2 tracks.
    """

    def __init__(self, n_tfs: int = 20, channels: int = 40, n_blocks: int = 3, pfmc2_ch: int = 0):
        super().__init__()
        self.pfmc2_ch = pfmc2_ch
        self.stem = StrandEquivariantStem(n_motifs=n_tfs, aux_channels=2 + pfmc2_ch, out_channels=channels, kernel_size=11)
        self.nuc_scorer = nn.Sequential(
            nn.Conv1d(6 + pfmc2_ch, 16, kernel_size=15, padding=7),
            nn.SiLU(),
            nn.Conv1d(16, 1, kernel_size=15, padding=7),
        )
        self.statmech = JointTFNucleosomeStatMechLayer(n_tfs=n_tfs, w_tf=10, w_nuc=147)
        self.phys_fuse = nn.Sequential(
            nn.Conv1d(channels + n_tfs + 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=9) for _ in range(n_blocks)])
        self.wide = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=15, padding=28, dilation=4, groups=channels, bias=False),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.head = nn.Conv1d(channels, 2, kernel_size=1)
        self.alpha_free = nn.Parameter(torch.tensor(1.0))
        self.alpha_nuc = nn.Parameter(torch.tensor(1.0))

    def _fwd_one(self, x6: torch.Tensor, pf: torch.Tensor | None) -> Tuple[torch.Tensor, torch.Tensor]:
        x_in = torch.cat([x6, pf], dim=1) if (self.pfmc2_ch > 0 and pf is not None) else x6
        h, s_inv = self.stem(x_in)
        raw_nuc = self.nuc_scorer(x_in)
        p_free, p_nuc_cov, occ_tf, _ = self.statmech(s_inv, raw_nuc)
        h = self.phys_fuse(torch.cat([h, occ_tf, p_free, p_nuc_cov], dim=1))
        for blk in self.blocks:
            h = blk(h)
        h = h + self.wide(h)
        phys_logit = F.softplus(self.alpha_free) * torch.log(p_free.clamp(1e-4, 1.0)) - F.softplus(self.alpha_nuc) * p_nuc_cov
        return self.head(h) + phys_logit, p_nuc_cov

    def forward(self, x6: torch.Tensor, pf: torch.Tensor | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.training:
            flip = torch.rand(x6.shape[0], device=x6.device) < 0.5
            x_in = torch.where(flip[:, None, None], rc_x6(x6), x6)
            pf_in = torch.where(flip[:, None, None], torch.flip(pf, dims=[2]), pf) if pf is not None else None
            lg, pn = self._fwd_one(x_in, pf_in)
            lg = torch.where(flip[:, None, None], rc_m6a_logits(lg), lg)
            pn = torch.where(flip[:, None, None], torch.flip(pn, dims=[2]), pn)
            return lg, pn
        lg_f, pn_f = self._fwd_one(x6, pf)
        pf_r = torch.flip(pf, dims=[2]) if pf is not None else None
        lg_r, pn_r = self._fwd_one(rc_x6(x6), pf_r)
        return 0.5 * (lg_f + rc_m6a_logits(lg_r)), 0.5 * (pn_f + torch.flip(pn_r, dims=[2]))


def predict_logits(model: nn.Module, x8: torch.Tensor, pf: torch.Tensor | None = None, has_pnuc: bool = False):
    model.eval()
    lgs, pns = [], []
    with torch.no_grad():
        for s in range(0, len(x8), 64):
            xb = x8_to_x6(x8[s : s + 64])
            pfb = pf[s : s + 64] if pf is not None else None
            lg, aux = model(xb, pfb) if pf is not None else model(xb)
            lgs.append(lg)
            if has_pnuc:
                pns.append(aux.squeeze(1).numpy())
    lg_all = torch.cat(lgs, dim=0)
    pn_all = np.concatenate(pns, axis=0) if has_pnuc else None
    return lg_all, pn_all


def train_model(model: nn.Module, tr_x8, tr_mask, va_x8, va_mask, tr_pf=None, va_pf=None, epochs=8, bs=32, lr=3e-3) -> float:
    t0 = time.perf_counter()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n_tr = len(tr_x8)
    best_va, best_st = 1e18, None

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            xb, mb = tr_x8[idx], tr_mask[idx]
            pfb = tr_pf[idx] if tr_pf is not None else None
            opt.zero_grad()
            lg2, _ = model(x8_to_x6(xb), pfb) if pfb is not None else model(x8_to_x6(xb))
            lg4 = torch.cat([lg2, torch.zeros_like(lg2)], dim=1)
            loss, _ = fiberseq_masked_bce_loss(lg4, xb[:, 4:8, :], mb, input_mode="5base")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        sched.step()

        va_lg2, _ = predict_logits(model, va_x8, va_pf)
        va_lg4 = torch.cat([va_lg2, torch.zeros_like(va_lg2)], dim=1)
        va_loss = float(fiberseq_masked_bce_loss(va_lg4, va_x8[:, 4:8, :], va_mask, input_mode="5base")[0].item())
        if va_loss < best_va:
            best_va = va_loss
            best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
    assert best_st is not None
    model.load_state_dict(best_st)
    model.eval()
    return time.perf_counter() - t0


def eval_vep_from_logits(lg_hp1: torch.Tensor, lg_hp2: torch.Tensor, d_vep) -> Dict:
    c_sl = slice(200, 300)
    x8_hp1, x8_hp2 = d_vep["x8_hp1"], d_vep["x8_hp2"]

    def _acc(lg, x8_np):
        pr = torch.sigmoid(lg[:, 0:2, c_sl]).numpy()
        at_m = np.stack([x8_np[:, 0, c_sl], x8_np[:, 3, c_sl]], axis=1)
        return (pr * at_m).sum(axis=(1, 2)) / np.maximum(at_m.sum(axis=(1, 2)), 1.0)

    dp = _acc(lg_hp2, x8_hp2) - _acc(lg_hp1, x8_hp1)
    y_delta = d_vep["delta_acc100"]
    d_5mc = d_vep["delta_5mc100"]
    strong = np.abs(y_delta) >= 0.10
    epi_lo = np.abs(d_5mc) < 0.05
    return {
        "all_r": round(float(pearson_r(y_delta, dp)), 5),
        "all_rho": round(float(spearman_r(y_delta, dp)), 5),
        "strong_r": round(float(pearson_r(y_delta[strong], dp[strong])), 5),
        "strong_sign_acc": round(float(np.mean(np.sign(dp[strong]) == np.sign(y_delta[strong]))), 4),
        "low_d5mc_r": round(float(pearson_r(y_delta[epi_lo], dp[epi_lo])), 5),
    }


def eval_single_mol_auroc(lg_sm: torch.Tensor, sm_x8: np.ndarray, sm_mask: np.ndarray) -> float:
    pr = torch.sigmoid(lg_sm[:, 0:2, :]).numpy()
    m = sm_mask[:, 0:2, :] > 0.5
    y = sm_x8[:, 4:6, :][m]
    p = pr[m]
    return round(float(auroc_binary(y, p)), 5)


def main() -> None:
    set_seed(17)
    d = np.load(LOCUS_NPZ)
    d_vep = np.load(VEP_NPZ)
    d_sm = np.load(SM_NPZ)

    sl = slice(250, 750)
    rng = np.random.default_rng(17)
    tr_idx = np.sort(rng.choice(len(d["tr_x8"]), size=min(1200, len(d["tr_x8"])), replace=False))
    tr_x8 = torch.from_numpy(d["tr_x8"][tr_idx, :, sl].astype(np.float32))
    tr_mask = torch.from_numpy(d["tr_mask"][tr_idx, :, sl].astype(np.float32))
    va_x8 = torch.from_numpy(d["va_x8"][:, :, sl].astype(np.float32))
    va_mask = torch.from_numpy(d["va_mask"][:, :, sl].astype(np.float32))
    te_x8 = torch.from_numpy(d["te_x8"][:, :, sl].astype(np.float32))
    te_mask = torch.from_numpy(d["te_mask"][:, :, sl].astype(np.float32))
    te_nuc = d["te_nuc"][:, sl].astype(np.float32)

    vep_hp1 = torch.from_numpy(d_vep["x8_hp1"].astype(np.float32))
    vep_hp2 = torch.from_numpy(d_vep["x8_hp2"].astype(np.float32))
    sm_te_x8 = torch.from_numpy(d_sm["te_x8"].astype(np.float32))
    sm_te_mask = d_sm["te_mask"].astype(np.float32)

    print("=" * 110, flush=True)
    print("Practice #3b: Matched-RF GM12878 chr20 Fiber-seq (Locus + Allelic VEP + Single-Molecule AUROC)", flush=True)
    print("=" * 110, flush=True)

    # Precompute 64-TF human TFin3D PFMC2 v0.3 3D tracks
    t0 = time.perf_counter()
    h_entries = load_human_pfmc2_entries(max_tfs=64)
    h_clash = build_pfmc2_3d_clash_kernel(h_entries, max_delta=12)
    tr_pf = precompute_human_pfmc2_tracks_for_x8(tr_x8, h_entries, h_clash)
    va_pf = precompute_human_pfmc2_tracks_for_x8(va_x8, h_entries, h_clash)
    te_pf = precompute_human_pfmc2_tracks_for_x8(te_x8, h_entries, h_clash)
    vep1_pf = precompute_human_pfmc2_tracks_for_x8(vep_hp1, h_entries, h_clash)
    vep2_pf = precompute_human_pfmc2_tracks_for_x8(vep_hp2, h_entries, h_clash)
    sm_pf = precompute_human_pfmc2_tracks_for_x8(sm_te_x8, h_entries, h_clash)
    print(f"  [precomputed 64-TF human TFin3D PFMC2 3D tracks across locus+VEP+single-mol in {time.perf_counter()-t0:.1f}s]", flush=True)

    # 1. Pure CNN baseline (3 blocks + dilated wide)
    set_seed(17)
    m_pure = FiberSeqPureCNN(channels=40, n_blocks=3)
    dt1 = train_model(m_pure, tr_x8, tr_mask, va_x8, va_mask, epochs=8)
    va_lg1, _ = predict_logits(m_pure, va_x8)
    te_lg1, _ = predict_logits(m_pure, te_x8)
    loc1 = _eval_predictions(torch.cat([te_lg1, torch.zeros_like(te_lg1)], dim=1).numpy(), te_x8.numpy(), te_mask.numpy(), te_nuc, None, "5base")
    vep1 = eval_vep_from_logits(predict_logits(m_pure, vep_hp1)[0], predict_logits(m_pure, vep_hp2)[0], d_vep)
    sm1 = eval_single_mol_auroc(predict_logits(m_pure, sm_te_x8)[0], d_sm["te_x8"], sm_te_mask)
    p1 = sum(p.numel() for p in m_pure.parameters())
    print(f"1. fiberseq_pure_cnn ({p1//1000:2d}k)         | BCE={loc1['m6a_bce']:.5f} | bp_r={loc1['m6a_bp_r']:.4f} | acc50={loc1['acc50_pooled_r']:.4f} | VEP={vep1['all_r']:+.4f} (str={vep1['strong_r']:+.4f}) | SM_AUC={sm1:.4f} | {dt1:.1f}s", flush=True)

    # 2. Matched-RF Joint TF+Nuc O(L) StatMech WideNet (no PFMC2)
    set_seed(17)
    m_sm = FiberSeqStatMechWideNet(n_tfs=20, channels=40, n_blocks=3, pfmc2_ch=0)
    dt2 = train_model(m_sm, tr_x8, tr_mask, va_x8, va_mask, epochs=8)
    va_lg2, _ = predict_logits(m_sm, va_x8)
    te_lg2, pn2 = predict_logits(m_sm, te_x8, has_pnuc=True)
    loc2 = _eval_predictions(torch.cat([te_lg2, torch.zeros_like(te_lg2)], dim=1).numpy(), te_x8.numpy(), te_mask.numpy(), te_nuc, pn2, "5base")
    vep2 = eval_vep_from_logits(predict_logits(m_sm, vep_hp1)[0], predict_logits(m_sm, vep_hp2)[0], d_vep)
    sm2 = eval_single_mol_auroc(predict_logits(m_sm, sm_te_x8)[0], d_sm["te_x8"], sm_te_mask)
    p2 = sum(p.numel() for p in m_sm.parameters())
    print(f"2. statmech_wide ({p2//1000:2d}k)             | BCE={loc2['m6a_bce']:.5f} | bp_r={loc2['m6a_bp_r']:.4f} | acc50={loc2['acc50_pooled_r']:.4f} | VEP={vep2['all_r']:+.4f} (str={vep2['strong_r']:+.4f}) | SM_AUC={sm2:.4f} | nuc_r={loc2['internal_cov_nuc_vs_fibertools_r']:+.4f} | {dt2:.1f}s", flush=True)

    # 3. Matched-RF Joint TF+Nuc O(L) StatMech WideNet + 64-TF Human PFMC2 v0.3 3D tracks
    set_seed(17)
    m_pf = FiberSeqStatMechWideNet(n_tfs=20, channels=40, n_blocks=3, pfmc2_ch=4)
    dt3 = train_model(m_pf, tr_x8, tr_mask, va_x8, va_mask, tr_pf=tr_pf, va_pf=va_pf, epochs=8)
    va_lg3, _ = predict_logits(m_pf, va_x8, va_pf)
    te_lg3, pn3 = predict_logits(m_pf, te_x8, te_pf, has_pnuc=True)
    loc3 = _eval_predictions(torch.cat([te_lg3, torch.zeros_like(te_lg3)], dim=1).numpy(), te_x8.numpy(), te_mask.numpy(), te_nuc, pn3, "5base")
    vep3 = eval_vep_from_logits(predict_logits(m_pf, vep_hp1, vep1_pf)[0], predict_logits(m_pf, vep_hp2, vep2_pf)[0], d_vep)
    sm3 = eval_single_mol_auroc(predict_logits(m_pf, sm_te_x8, sm_pf)[0], d_sm["te_x8"], sm_te_mask)
    p3 = sum(p.numel() for p in m_pf.parameters())
    print(f"3. statmech_wide + 64TF PFMC2 ({p3//1000:2d}k)| BCE={loc3['m6a_bce']:.5f} | bp_r={loc3['m6a_bp_r']:.4f} | acc50={loc3['acc50_pooled_r']:.4f} | VEP={vep3['all_r']:+.4f} (str={vep3['strong_r']:+.4f}) | SM_AUC={sm3:.4f} | nuc_r={loc3['internal_cov_nuc_vs_fibertools_r']:+.4f} | {dt3:.1f}s", flush=True)

    # 4. Val-weighted logit ensemble (pure_cnn + statmech_wide + statmech_wide_pfmc2, zero test peeking!)
    best_w, best_bce = (0.34, 0.33, 0.33), 1e18
    for w1 in np.linspace(0.0, 1.0, 11):
        for w2 in np.linspace(0.0, 1.0 - w1, 11):
            w3 = max(0.0, 1.0 - w1 - w2)
            lg_v = w1 * va_lg1 + w2 * va_lg2 + w3 * va_lg3
            bce_v = float(fiberseq_masked_bce_loss(torch.cat([lg_v, torch.zeros_like(lg_v)], dim=1), va_x8[:, 4:8, :], va_mask, input_mode="5base")[0].item())
            if bce_v < best_bce:
                best_bce = bce_v
                best_w = (round(float(w1), 3), round(float(w2), 3), round(float(w3), 3))
    w1, w2, w3 = best_w
    te_lg_ens = w1 * te_lg1 + w2 * te_lg2 + w3 * te_lg3
    loc_ens = _eval_predictions(torch.cat([te_lg_ens, torch.zeros_like(te_lg_ens)], dim=1).numpy(), te_x8.numpy(), te_mask.numpy(), te_nuc, 0.5 * (pn2 + pn3), "5base")
    vep_h1 = w1 * predict_logits(m_pure, vep_hp1)[0] + w2 * predict_logits(m_sm, vep_hp1)[0] + w3 * predict_logits(m_pf, vep_hp1, vep1_pf)[0]
    vep_h2 = w1 * predict_logits(m_pure, vep_hp2)[0] + w2 * predict_logits(m_sm, vep_hp2)[0] + w3 * predict_logits(m_pf, vep_hp2, vep2_pf)[0]
    vep_ens = eval_vep_from_logits(vep_h1, vep_h2, d_vep)
    sm_lg_ens = w1 * predict_logits(m_pure, sm_te_x8)[0] + w2 * predict_logits(m_sm, sm_te_x8)[0] + w3 * predict_logits(m_pf, sm_te_x8, sm_pf)[0]
    sm_ens = eval_single_mol_auroc(sm_lg_ens, d_sm["te_x8"], sm_te_mask)
    print(f"4. hybrid_ensemble w={best_w} | BCE={loc_ens['m6a_bce']:.5f} | bp_r={loc_ens['m6a_bp_r']:.4f} | acc50={loc_ens['acc50_pooled_r']:.4f} | VEP={vep_ens['all_r']:+.4f} (str={vep_ens['strong_r']:+.4f}) | SM_AUC={sm_ens:.4f}", flush=True)

    # GAME Native == Local HTTP verification on ensemble
    BASE_MAP = {"A": 0, "C": 1, "G": 2, "T": 3}

    def predict_ens_dna(dna_list: List[str]) -> np.ndarray:
        N_s, L_s = len(dna_list), len(dna_list[0])
        x6 = np.zeros((N_s, 6, L_s), dtype=np.float32)
        for i, seq in enumerate(dna_list):
            for j, ch in enumerate(seq):
                idx = BASE_MAP.get(ch, -1)
                if idx >= 0:
                    x6[i, idx, j] = 1.0
        x6_t = torch.from_numpy(x6)
        pf_t, _ = compute_yeast_pfmc2_3d_tracks(dna_list, h_entries, h_clash)
        with torch.no_grad():
            lg = w1 * m_pure(x6_t)[0] + w2 * m_sm(x6_t)[0] + w3 * m_pf(x6_t, pf_t)[0]
            return torch.sigmoid(lg).numpy().mean(axis=(1, 2)).astype(np.float64)

    te_dna_32 = x8_to_dna_strings(te_x8[:32])
    srv, url = start_local_game_server(predict_ens_dna)
    try:
        http_fn = make_http_game_client(url)
        nat_y = predict_ens_dna(te_dna_32)
        http_y = http_fn(te_dna_32)
        max_diff = float(np.max(np.abs(nat_y - http_y)))
        assert max_diff < 1e-6, f"GAME mismatch: {max_diff}"
        print(f"GAME Native == Local HTTP VERIFIED (max_abs_diff={max_diff:.2e})", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()

    out_path = THIS_DIR / "results" / "fiberseq_gm12878_v2_pfmc2_game.json"
    out_path.write_text(
        json.dumps(
            {
                "fiberseq_pure_cnn": {"params": p1, "locus": loc1, "vep": vep1, "single_mol_auroc": sm1},
                "statmech_wide": {"params": p2, "locus": loc2, "vep": vep2, "single_mol_auroc": sm2},
                "statmech_wide_pfmc2_64tf": {"params": p3, "locus": loc3, "vep": vep3, "single_mol_auroc": sm3},
                "hybrid_ensemble": {"weights": list(best_w), "locus": loc_ens, "vep": vep_ens, "single_mol_auroc": sm_ens},
                "game_equivalence": {"max_abs_diff": max_diff},
            },
            indent=2,
        )
    )
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
