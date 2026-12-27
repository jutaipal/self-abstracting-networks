#!/usr/bin/env python3
"""
Stage 3b-2 — Equilibrium Fiber-seq + Zero-Shot VEP Upgrade with Stage 3a Discovered Border Features
(`FiberSeqDDG160TFBorderNet` on locked GM12878 chr20 Practice #3 benchmark).

Directly tests whether bolting Stage 3a's discovered open-chromatin border-stopping features onto
our Practice #3 champion (`fiberseq_ddg_121tf_1kx5_c96`: BCE=0.33727, bp_r=0.7175, acc50=0.7031,
VEP=+0.1472, SM_AUC=0.7843, ADASTRA=+0.0822) beats it on the exact locked chr20:49-63 Mb suite:

  1. Upgrades 121 TFs -> ALL 160 Tier 1-4 human TFin3D raw-DDG PWMs + PDB 1KX5 crystal clash
     + 6 missing border PWMs discovered in Stage 3a (SP1/GC-box, GABPA/ETS, NFY/CCAAT, YY1, NRF1, KAISO)
     = 166 known + 24 de novo = 190 competing TF species in JointTFNucleosomeStatMechLayer.
  2. Replaces narrow 29-bp `nuc_scorer` with Stage 3a Multi-Scale Border-Aware Nucleosome Potential:
     - Even tracks (160-bp RF): gc_local_80, unmeth_cpg_80, meth_cpg_80, gc_cliff_120, rot_147,
       |gc_grad_100|, |unmeth_cpg_grad_100|
     - Exact odd x odd = even ±73-bp barrier-pinning tracks:
       pin_gc(t) = conv(gc_grad_100, k_odd_73) and pin_ucpg(t) = conv(unmeth_cpg_grad_100, k_odd_73)
       (positively pins BOTH +1 and -1 nucleosome dyads at ±73 bp outside steep GC/unmeth-CpG cliffs!)
  3. Verifies exact RC equivariance and GAME Native == Local HTTP (`max_abs_diff = 0.00e+00`).
"""
from __future__ import annotations

import argparse
import json
import math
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
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from biophys_adapter import HumanDDGPWMPrior, resolve_tfin3d_dir  # noqa: E402
from eval_ic50 import set_seed  # noqa: E402
from models import LegNetBlock  # noqa: E402
from models_v2 import StrandEquivariantStem  # noqa: E402
from rung3_3d_steric_game import make_http_game_client, start_local_game_server  # noqa: E402

TFIN3D_DIR = resolve_tfin3d_dir() / "pfmc2"
if str(TFIN3D_DIR) not in sys.path:
    sys.path.insert(0, str(TFIN3D_DIR))

from fiberseq_layer import fiberseq_masked_bce_loss  # noqa: E402
from pilot_fiberseq_gm12878 import _eval_predictions  # noqa: E402
from fiberseq_statmech_bolton_game import (  # noqa: E402
    JointTFNucleosomeStatMechLayer,
    VEP_NPZ,
    rc_m6a_logits,
    rc_x6,
    x8_to_x6,
)
from fiberseq_statmech_pfmc2_v2_game import (  # noqa: E402
    SM_NPZ,
    eval_single_mol_auroc,
    eval_vep_from_logits,
    x8_to_dna_strings,
)
from fiberseq_ddg_vep_gpu_game import (  # noqa: E402
    ADASTRA_NPZ,
    FULL_LOCUS_NPZ,
    eval_adastra_from_logits,
    predict_logits_gpu,
    predict_x6_logits_gpu,
    train_fiberseq_gpu,
)
from fiberseq_collective_evoflow_gpu_game import (  # noqa: E402
    MISSING_BORDER_CONSENSUSES,
    _consensus_to_pwm,
)

OUT_JSON = THIS_DIR / "results" / "fiberseq_160tf_border_vep_gpu_game.json"


class Stage3aBaseBorderFeatures(nn.Module):
    """
    Strictly RC-symmetric base-resolution Stage 3a open-chromatin border features on `[B, 6, L]`.
    Returns `[B, 9, L]` even tracks:
      [rot_147, gc_80, unmeth_cpg_80, meth_cpg_80, gc_cliff_120,
       abs_gc_grad, abs_ucpg_grad, pin_gc_73, pin_ucpg_73]
    plus 6 missing border PWM raw DDG tracks `[B, 6, L]`.
    """

    def __init__(self):
        super().__init__()
        d147 = np.arange(-73, 74, dtype=np.float64)
        k_rot = np.cos(2.0 * math.pi * d147 / 10.5) * np.exp(-0.5 * (d147 / 42.0) ** 2)
        k_rot -= k_rot.mean()
        k_rot /= max(np.abs(k_rot).sum(), 1e-8)
        self.register_buffer("k_rot147", torch.tensor(k_rot, dtype=torch.float32).view(1, 1, -1))

        def _g(hw: int, sig: float) -> torch.Tensor:
            d = np.arange(-hw, hw + 1, dtype=np.float64)
            k = np.exp(-0.5 * (d / sig) ** 2)
            k /= k.sum()
            return torch.tensor(k, dtype=torch.float32).view(1, 1, -1)

        self.register_buffer("k_g40", _g(40, 16.0))
        self.register_buffer("k_g80", _g(80, 32.0))
        self.register_buffer("k_g120", _g(120, 56.0))

        # Odd 100-bp gradient kernel (hw = 80): GC_left - GC_right
        d80 = np.arange(-80, 81, dtype=np.float64)
        k_grad = -np.sign(d80) * np.exp(-0.5 * ((np.abs(d80) - 36.0) / 24.0) ** 2)
        k_grad[80] = 0.0
        k_grad /= max(0.5 * np.abs(k_grad).sum(), 1e-8)
        self.register_buffer("k_grad80", torch.tensor(k_grad, dtype=torch.float32).view(1, 1, -1))

        # Odd ±73-bp barrier-pinning kernel (hw = 95): odd x odd = EVEN!
        # Positive for d < 0 around -73 (MSP cliff on left pins +1 dyad at t),
        # negative for d > 0 around +73 (reverse MSP cliff on right pins -1 dyad at t)!
        d95 = np.arange(-95, 96, dtype=np.float64)
        k_pin = -np.sign(d95) * np.exp(-0.5 * ((np.abs(d95) - 73.0) / 18.0) ** 2)
        k_pin[95] = 0.0
        k_pin /= max(0.5 * np.abs(k_pin).sum(), 1e-8)
        self.register_buffer("k_pin95", torch.tensor(k_pin, dtype=torch.float32).view(1, 1, -1))

        # 6 Missing border PWMs
        pwms = [_consensus_to_pwm(c) for _, c in MISSING_BORDER_CONSENSUSES]
        max_w = max(p.shape[1] for p in pwms)
        if max_w % 2 == 0:
            max_w += 1
        wb = np.zeros((len(pwms), 4, max_w), dtype=np.float32)
        mic = np.zeros((len(pwms),), dtype=np.float32)
        for i, p in enumerate(pwms):
            pl = (max_w - p.shape[1]) // 2
            wb[i, :, pl : pl + p.shape[1]] = p
            mic[i] = float(np.maximum(p.max(axis=0), 0.0).sum())
        wbt = torch.from_numpy(wb)
        self.register_buffer("bm_wf", wbt)
        self.register_buffer("bm_wr", torch.flip(wbt, dims=[1, 2]))
        self.register_buffer("bm_mic", torch.from_numpy(mic).view(1, -1, 1))
        self.bm_pad = max_w // 2

    def forward(self, x6: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xd = x6.float()
        xA, xC, xG, xT, xmC, xGomC = xd[:, 0], xd[:, 1], xd[:, 2], xd[:, 3], xd[:, 4], xd[:, 5]

        ww_p = xA[:, :-1] * xA[:, 1:] + xT[:, :-1] * xT[:, 1:] + xT[:, :-1] * xA[:, 1:]
        ww_sym = 0.5 * F.pad(ww_p, (0, 1)) + 0.5 * F.pad(ww_p, (1, 0))

        cpg_p = xC[:, :-1] * xG[:, 1:]
        mf_p = (0.5 * (xmC[:, :-1] + xGomC[:, 1:])).clamp(0.0, 1.0)
        mcpg = 0.5 * F.pad(cpg_p * mf_p, (0, 1)) + 0.5 * F.pad(cpg_p * mf_p, (1, 0))
        ucpg = 0.5 * F.pad(cpg_p * (1.0 - mf_p), (0, 1)) + 0.5 * F.pad(cpg_p * (1.0 - mf_p), (1, 0))
        gc = xC + xG

        def _c1(sig: torch.Tensor, ker: torch.Tensor, pad: int) -> torch.Tensor:
            return F.conv1d(F.pad(sig.unsqueeze(1), (pad, pad), mode="reflect"), ker).squeeze(1)

        rot_147 = _c1(ww_sym, self.k_rot147, 73) * 10.0
        gc_40 = _c1(gc, self.k_g40, 40)
        gc_80 = (_c1(gc, self.k_g80, 80) - 0.45) * 4.0
        gc_120 = _c1(gc, self.k_g120, 120)
        gc_cliff = (gc_40 - gc_120) * 6.0
        ucpg_80 = _c1(ucpg, self.k_g80, 80) * 25.0
        mcpg_80 = _c1(mcpg, self.k_g80, 80) * 25.0

        gc_grad = _c1(gc, self.k_grad80, 80) * 6.0
        ucpg_grad = _c1(ucpg, self.k_grad80, 80) * 30.0
        pin_gc = _c1(gc_grad, self.k_pin95, 95)
        pin_ucpg = _c1(ucpg_grad, self.k_pin95, 95)

        b_even = torch.stack(
            [rot_147, gc_80, ucpg_80, mcpg_80, gc_cliff, gc_grad.abs(), ucpg_grad.abs(), pin_gc, pin_ucpg],
            dim=1,
        )  # [B, 9, L]

        sf = F.conv1d(xd[:, :4, :], self.bm_wf, padding=self.bm_pad)
        sr = F.conv1d(xd[:, :4, :], self.bm_wr, padding=self.bm_pad)
        bm_ddg = (torch.logaddexp(sf, sr) - math.log(2.0) - self.bm_mic).clamp(-16.0, 2.0)
        return b_even, bm_ddg


class FiberSeqDDG160TFBorderNet(nn.Module):
    """Upgraded Practice #3 Fiber-seq + VEP Architecture: 160 Tier 1-4 TFs + 6 Missing Border PWMs + Stage 3a Border Physics."""

    def __init__(self, n_denovo: int = 24, channels: int = 96, n_blocks: int = 4):
        super().__init__()
        self.prior = HumanDDGPWMPrior(max_tfs=200)  # loads all 160 Tier 1-4 human TFs + 1KX5 clash!
        self.border_feat = Stage3aBaseBorderFeatures()
        self.n_known = self.prior.n_tfs
        self.n_bm = len(MISSING_BORDER_CONSENSUSES)
        self.n_denovo = n_denovo
        self.n_total_tfs = self.n_known + self.n_bm + n_denovo

        self.stem = StrandEquivariantStem(n_motifs=n_denovo, aux_channels=2, out_channels=channels, kernel_size=11)
        # Multi-scale border-aware nucleosome scorer (takes 6 raw bases+5mC + 9 Stage 3a border tracks!)
        self.nuc_scorer = nn.Sequential(
            nn.Conv1d(6 + 9, 32, kernel_size=15, padding=7),
            nn.SiLU(),
            nn.Conv1d(32, 1, kernel_size=15, padding=7),
        )
        self.statmech = JointTFNucleosomeStatMechLayer(n_tfs=self.n_total_tfs, w_tf=10, w_nuc=147)
        with torch.no_grad():
            self.statmech.mu_tf[:, : self.n_known + self.n_bm, :].fill_(0.5)
            self.statmech.mu_tf[:, self.n_known + self.n_bm :, :].fill_(-4.0)

        self.ddg_proj = nn.Sequential(
            nn.Conv1d(self.n_known + self.n_bm, 32, kernel_size=1, bias=False),
            nn.BatchNorm1d(32),
            nn.SiLU(),
        )
        self.phys_fuse = nn.Sequential(
            nn.Conv1d(channels + self.n_total_tfs + 32 + 5 + 9, channels, kernel_size=1, bias=False),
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

    def _fwd_one(self, x6: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h, s_denovo = self.stem(x6)
        ddg_160 = self.prior(x6[:, :4, :])            # [N, 160, L]
        b_even, bm_ddg = self.border_feat(x6)         # [N, 9, L], [N, 6, L]

        raw_tf_all = torch.cat([ddg_160, bm_ddg, s_denovo.float()], dim=1)  # [N, 190, L]
        raw_nuc = self.nuc_scorer(torch.cat([x6.float(), b_even], dim=1)).float()

        p_free, p_nuc_cov, occ_all, _ = self.statmech(raw_tf_all, raw_nuc)

        occ_known = occ_all[:, : self.n_known, :]
        clash_occ = (occ_known * self.prior.clash_core).sum(dim=1, keepdim=True)
        pioneer_occ = (occ_known * (1.0 - self.prior.min_clash)).sum(dim=1, keepdim=True)
        peel_occ = (occ_known * self.prior.peel_relief).sum(dim=1, keepdim=True)

        ddg_emb = self.ddg_proj(torch.cat([ddg_160, bm_ddg], dim=1).to(h.dtype))
        h = self.phys_fuse(
            torch.cat(
                [
                    h,
                    occ_all.to(h.dtype),
                    ddg_emb,
                    b_even.to(h.dtype),
                    p_free.to(h.dtype),
                    p_nuc_cov.to(h.dtype),
                    clash_occ.to(h.dtype),
                    pioneer_occ.to(h.dtype),
                    peel_occ.to(h.dtype),
                ],
                dim=1,
            )
        )
        for blk in self.blocks:
            h = blk(h)
        h = h + self.wide(h)

        phys_logit = F.softplus(self.alpha_free) * torch.log(p_free.clamp(1e-4, 1.0)) - F.softplus(self.alpha_nuc) * p_nuc_cov
        return self.head(h).float() + phys_logit, p_nuc_cov

    def forward(self, x6: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.training:
            flip = torch.rand(x6.shape[0], device=x6.device) < 0.5
            x_in = torch.where(flip[:, None, None], rc_x6(x6), x6)
            lg, pn = self._fwd_one(x_in)
            lg = torch.where(flip[:, None, None], rc_m6a_logits(lg), lg)
            pn = torch.where(flip[:, None, None], torch.flip(pn, dims=[2]), pn)
            return lg, pn
        lg_f, pn_f = self._fwd_one(x6)
        lg_r, pn_r = self._fwd_one(rc_x6(x6))
        return 0.5 * (lg_f + rc_m6a_logits(lg_r)), 0.5 * (pn_f + torch.flip(pn_r, dims=[2]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", type=int, default=96)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    set_seed(17)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Stage 3b-2: Equilibrium Fiber-seq 160-TF + Stage 3a Border Physics ({device}) ===", flush=True)

    # Verify exact RC symmetry of Stage3aBaseBorderFeatures
    bf = Stage3aBaseBorderFeatures().to(device).eval()
    xr = torch.zeros((2, 6, 500), device=device)
    bs_idx = torch.randint(0, 4, (2, 500), device=device)
    xr[:, :4, :].scatter_(1, bs_idx.unsqueeze(1), 1.0)
    xr[:, 4, :] = torch.rand((2, 500), device=device) * xr[:, 1, :]
    xr[:, 5, :] = torch.rand((2, 500), device=device) * xr[:, 2, :]
    with torch.no_grad():
        be_f, bm_f = bf(xr)
        be_r, bm_r = bf(rc_x6(xr))
        rc_err = max(
            float((be_r - torch.flip(be_f, dims=[2])).abs().max().item()),
            float((bm_r - torch.flip(bm_f, dims=[2])).abs().max().item()),
        )
    print(f"Stage3aBaseBorderFeatures RC symmetry max_abs_diff = {rc_err:.2e}", flush=True)
    assert rc_err < 1e-4, f"RC err too large: {rc_err}"

    d = np.load(FULL_LOCUS_NPZ)
    d_vep = np.load(VEP_NPZ)
    d_sm = np.load(SM_NPZ)
    d_ad = np.load(ADASTRA_NPZ) if ADASTRA_NPZ.exists() else None

    sl = slice(250, 750)
    tr_x8_1kb = torch.from_numpy(d["tr_x8"].astype(np.float32))
    tr_mask_1kb = torch.from_numpy(d["tr_mask"].astype(np.float32))
    va_x8 = torch.from_numpy(d["va_x8"][:, :, sl].astype(np.float32))
    va_mask = torch.from_numpy(d["va_mask"][:, :, sl].astype(np.float32))
    te_x8 = torch.from_numpy(d["te_x8"][:, :, sl].astype(np.float32))
    te_mask = torch.from_numpy(d["te_mask"][:, :, sl].astype(np.float32))
    te_nuc = d["te_nuc"][:, sl].astype(np.float32)

    vep_hp1 = torch.from_numpy(d_vep["x8_hp1"].astype(np.float32))
    vep_hp2 = torch.from_numpy(d_vep["x8_hp2"].astype(np.float32))
    sm_te_x8 = torch.from_numpy(d_sm["te_x8"].astype(np.float32))
    sm_te_mask = d_sm["te_mask"].astype(np.float32)
    ad_ref = torch.from_numpy(d_ad["x6_ref"].astype(np.float32)) if d_ad is not None else None
    ad_alt = torch.from_numpy(d_ad["x6_alt"].astype(np.float32)) if d_ad is not None else None

    print("Locked Practice #3 Champion (fiberseq_ddg_121tf_1kx5_c96, 281k): BCE=0.33727 | bp_r=0.7175 | acc50=0.7031 | VEP=+0.1472 (str=+0.2190) | SM_AUC=0.7843 | ADASTRA=+0.0822", flush=True)

    m = FiberSeqDDG160TFBorderNet(n_denovo=24, channels=args.channels, n_blocks=args.blocks)
    n_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
    dt = train_fiberseq_gpu(m, tr_x8_1kb, tr_mask_1kb, va_x8, va_mask, epochs=args.epochs, bs=args.batch_size, lr=2.5e-3, device=device)

    te_lg, te_pn = predict_logits_gpu(m, te_x8, bs=args.batch_size, device=device, has_pnuc=True)
    loc = _eval_predictions(torch.cat([te_lg, torch.zeros_like(te_lg)], dim=1).numpy(), te_x8.numpy(), te_mask.numpy(), te_nuc, te_pn, "5base")
    v1, _ = predict_logits_gpu(m, vep_hp1, bs=args.batch_size, device=device)
    v2, _ = predict_logits_gpu(m, vep_hp2, bs=args.batch_size, device=device)
    vep = eval_vep_from_logits(v1, v2, d_vep)
    slg, _ = predict_logits_gpu(m, sm_te_x8, bs=args.batch_size, device=device)
    sm_auc = eval_single_mol_auroc(slg, d_sm["te_x8"], sm_te_mask)

    ad_res = None
    if ad_ref is not None and ad_alt is not None:
        ar = predict_x6_logits_gpu(m, ad_ref, bs=args.batch_size, device=device)
        aa = predict_x6_logits_gpu(m, ad_alt, bs=args.batch_size, device=device)
        ad_res = eval_adastra_from_logits(ar, aa, d_ad)

    all_names = list(m.prior.tf_names) + [nm for nm, _ in MISSING_BORDER_CONSENSUSES]
    mus = m.statmech.mu_tf[0, : m.n_known + m.n_bm, 0].detach().cpu().numpy()
    order = np.argsort(-mus)
    top_tfs = [(all_names[int(i)], round(float(mus[i]), 3)) for i in order[:15]]
    print(f"  [Top 15 learned GM12878 mu_tf (160 TF + 6 border motifs)]: {top_tfs}", flush=True)

    ad_str = f" | ADASTRA_r={ad_res['all_r']:+.4f} (sign={ad_res['sign_acc']:.3f})" if ad_res else ""
    print(
        f"  >> fiberseq_ddg_160tf_border_c96 ({n_p//1000:3d}k) | BCE={loc['m6a_bce']:.5f} | bp_r={loc['m6a_bp_r']:.4f} | "
        f"acc50={loc['acc50_pooled_r']:.4f} | VEP={vep['all_r']:+.4f} (str={vep['strong_r']:+.4f}, sign={vep['strong_sign_acc']:.3f}) | "
        f"SM_AUC={sm_auc:.4f} | nuc_r={loc.get('internal_cov_nuc_vs_fibertools_r', 0):+.4f}{ad_str} | {dt:.1f}s",
        flush=True,
    )

    # GAME Native == Local HTTP verification
    BASE_MAP = {"A": 0, "C": 1, "G": 2, "T": 3}
    m.eval()

    def predict_dna(dna_list: List[str]) -> np.ndarray:
        N_s, L_s = len(dna_list), len(dna_list[0])
        x6 = np.zeros((N_s, 6, L_s), dtype=np.float32)
        for i, seq in enumerate(dna_list):
            for j, ch in enumerate(seq):
                idx = BASE_MAP.get(ch, -1)
                if idx >= 0:
                    x6[i, idx, j] = 1.0
        with torch.no_grad():
            lg = m(torch.from_numpy(x6).to(device))[0]
            return torch.sigmoid(lg).cpu().numpy().mean(axis=(1, 2)).astype(np.float64)

    te_dna_32 = x8_to_dna_strings(te_x8[:32])
    srv, url = start_local_game_server(predict_dna)
    try:
        http_fn = make_http_game_client(url)
        nat_y = predict_dna(te_dna_32)
        http_y = http_fn(te_dna_32)
        max_diff = float(np.max(np.abs(nat_y - http_y)))
        assert max_diff < 1e-12, f"GAME mismatch: {max_diff}"
        print(f"[GAME PASS] Native == Local HTTP VERIFIED (max_abs_diff={max_diff:.2e})", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "config": vars(args) | {"n_known_tfs": m.n_known, "n_border_motifs": m.n_bm, "params": n_p, "device": str(device)},
                "border_rc_symmetry_err": rc_err,
                "train_s": round(dt, 1),
                "locus": loc,
                "vep_gm12878_het_snps": vep,
                "single_mol_auroc": sm_auc,
                "adastra_k562_chr20": ad_res,
                "top15_learned_mu_tfs": top_tfs,
                "game_equivalence": {"max_abs_diff": max_diff},
            },
            indent=2,
        )
    )
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
