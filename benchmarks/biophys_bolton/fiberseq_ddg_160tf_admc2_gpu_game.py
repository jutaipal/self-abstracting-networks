#!/usr/bin/env python3
"""
Priority 1B — Upgraded Practice #3: GM12878 Full chr20 20x Fiber-seq with
160-TF Tier 1-4 Raw Calibrated Delta-Delta-G + PDB 1KX5 Clash Atlas + ProBound .admc2 Dinucleotides.

Upgrades the locked `flagship` Fiber-seq champion (`fiberseq_ddg_121tf_1kx5_c96`:
  bp_r=0.7175, acc50=0.7031, VEP=+0.1472 [strong=+0.2190], SM_AUC=0.7844, ADASTRA=+0.0822)
on the EXACT same locked data splits (`25,000` 1-kb train / `400` val / `800` test / `600` phased
het-SNPs / `391` single-molecule / `241` ADASTRA), exact same `c=96, b=4, epochs=12, bs=64, seed=17`
GPU budget:
  1. `fiberseq_ddg_160tf_admc2_c96`:
       - 160 unique human TFs across Tiers 1-4 (+23 Boltz-2 C2H2 ZFs, GATA1, TAL1)
       - PDB 1KX5 C=10 crystal nucleosome clash buffers for all 160 TFs
       - ProBound/ENA `.admc2` sparse dinucleotide PMI residuals + learnable double-centered
         L1-gated `.admc2` couplings on 24 de novo motifs (184 competing TF species + 147-bp Nuc)
  2. `fiberseq_ddg_160tf_admc2_cycle0_c96` (Watchlist Ablation — Cycle-0 Null Silence):
       - Adds dinucleotide-shuffled null-sequence variance/activity silence penalty on de novo
         motif activations so spurious non-motif flank clutter stays quiet on 1-bp VEP.
  3. Verifies exact GAME Native == Local HTTP equivalence (`max_abs_diff < 1e-5`).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
DREAM_DIR = THIS_DIR.parent / "dream_prixfixe_biophys"
ALGO_DIR = THIS_DIR.parent / "algo_eval_ic50"
for p in (THIS_DIR, DREAM_DIR, ALGO_DIR):
    sys.path.insert(0, str(p))

from biophys_adapter import (  # noqa: E402
    HumanDDGPWMPrior,
    StrandEquivariantADMC2Stem,
    resolve_tfin3d_dir,
)

TFIN3D_PFMC2_DIR = resolve_tfin3d_dir() / "pfmc2"
sys.path.insert(0, str(TFIN3D_PFMC2_DIR))

from eval_ic50 import set_seed  # noqa: E402
from models import LegNetBlock  # noqa: E402
from rung3_3d_steric_game import make_http_game_client, start_local_game_server  # noqa: E402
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
)
from fiberseq_ddg_vep_gpu_game import (  # noqa: E402
    ADASTRA_NPZ,
    FULL_LOCUS_NPZ,
    eval_adastra_from_logits,
    predict_logits_gpu,
    predict_x6_logits_gpu,
)


def dinuc_shuffle_batch_x6(x6: torch.Tensor) -> torch.Tensor:
    """Fast GPU cyclic/block-permuted null DNA preserving GC & local base composition (zero real motifs)."""
    N, C, L = x6.shape
    # Reverse + random block shuffle of 4-bp windows breaks TF motifs while preserving composition
    n_blk = L // 4
    x_trim = x6[:, :, : n_blk * 4].view(N, C, n_blk, 4)
    perm = torch.randperm(n_blk, device=x6.device)
    x_shuf = x_trim[:, :, perm, :].reshape(N, C, n_blk * 4)
    if n_blk * 4 < L:
        x_shuf = torch.cat([x_shuf, x6[:, :, n_blk * 4 :]], dim=2)
    return x_shuf


class FiberSeqDDG160TFADMC2Net(nn.Module):
    """
    Upgraded GM12878 Fiber-seq Architecture:
      - 160-TF Tier 1-4 unsaturated raw Delta-Delta-G PWM + ProBound/ENA `.admc2` dinucleotides
      - PDB `1KX5` C=10 crystal nucleosome clash profiles for all 160 TFs (+23 Boltz-2 C2H2 ZFs, GATA1, TAL1)
      - 24 de novo `StrandEquivariantADMC2Stem` motifs with double-centered L1-gated `.admc2` dinucleotides
      - Joint exact O(L) TF (160 + 24 = 184 species) + 147-bp Nucleosome partition function
    """

    def __init__(
        self,
        n_denovo: int = 24,
        channels: int = 96,
        n_blocks: int = 4,
        atlas_version: str = "v03_160tf",
        use_admc2_dinuc: bool = True,
    ):
        super().__init__()
        self.pwm_scanner = HumanDDGPWMPrior(
            max_tfs=256,
            atlas_version=atlas_version,
            use_admc2_dinuc=use_admc2_dinuc,
        )
        self.n_known = self.pwm_scanner.n_tfs
        self.n_denovo = n_denovo
        self.n_total_tfs = self.n_known + n_denovo

        self.stem = StrandEquivariantADMC2Stem(
            n_motifs=n_denovo,
            aux_channels=2,
            out_channels=channels,
            kernel_size=11,
            dinuc_l1=1e-3,
            dinuc_l2=1e-3,
        )
        self.nuc_scorer = nn.Sequential(
            nn.Conv1d(6, 24, kernel_size=15, padding=7),
            nn.SiLU(),
            nn.Conv1d(24, 1, kernel_size=15, padding=7),
        )
        self.statmech = JointTFNucleosomeStatMechLayer(n_tfs=self.n_total_tfs, w_tf=10, w_nuc=147)
        with torch.no_grad():
            self.statmech.mu_tf[:, : self.n_known, :].fill_(0.5)
            self.statmech.mu_tf[:, self.n_known :, :].fill_(-4.0)

        self.ddg_proj = nn.Sequential(
            nn.Conv1d(self.n_known, 24, kernel_size=1, bias=False),
            nn.BatchNorm1d(24),
            nn.SiLU(),
        )
        self.phys_fuse = nn.Sequential(
            nn.Conv1d(channels + self.n_total_tfs + 24 + 5, channels, kernel_size=1, bias=False),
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
        ddg_rel = self.pwm_scanner(x6[:, :4, :])
        raw_tf_all = torch.cat([ddg_rel, s_denovo.float()], dim=1)
        raw_nuc = self.nuc_scorer(x6).float()

        p_free, p_nuc_cov, occ_all, _ = self.statmech(raw_tf_all, raw_nuc)

        occ_known = occ_all[:, : self.n_known, :]
        clash_occ = (occ_known * self.pwm_scanner.clash_core).sum(dim=1, keepdim=True)
        pioneer_occ = (occ_known * (1.0 - self.pwm_scanner.min_clash)).sum(dim=1, keepdim=True)
        peel_occ = (occ_known * self.pwm_scanner.peel_relief).sum(dim=1, keepdim=True)

        ddg_emb = self.ddg_proj(ddg_rel.to(h.dtype))
        h = self.phys_fuse(
            torch.cat(
                [
                    h,
                    occ_all.to(h.dtype),
                    ddg_emb,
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


def train_fiberseq_v3_gpu(
    model: FiberSeqDDG160TFADMC2Net,
    tr_x8_1kb: torch.Tensor,
    tr_mask_1kb: torch.Tensor,
    va_x8: torch.Tensor,
    va_mask: torch.Tensor,
    epochs: int = 12,
    bs: int = 64,
    lr: float = 2.5e-3,
    cycle0_lambda: float = 0.0,
    device: torch.device = torch.device("cuda"),
) -> float:
    t0 = time.perf_counter()
    model = model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=2e-3)
    n_tr = len(tr_x8_1kb)
    steps_per_ep = max(1, (n_tr + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best_va, best_st = 1e18, None
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            off = int(torch.randint(0, 501, (1,)).item())
            xb = tr_x8_1kb[idx, :, off : off + 500].to(device, non_blocking=True)
            mb = tr_mask_1kb[idx, :, off : off + 500].to(device, non_blocking=True)
            x6 = x8_to_x6(xb)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                lg2, _ = model(x6)
                lg4 = torch.cat([lg2.float(), torch.zeros_like(lg2.float())], dim=1)
                loss, _ = fiberseq_masked_bce_loss(lg4, xb[:, 4:8, :], mb, input_mode="5base")
                loss = loss + model.stem.regularization_loss()
                if cycle0_lambda > 0.0:
                    # Cycle-0 Null Silence: suppress spurious de novo motif activations on block-shuffled background
                    x6_null = dinuc_shuffle_batch_x6(x6[: max(8, len(x6) // 4)])
                    _, s_null = model.stem(x6_null)
                    loss = loss + cycle0_lambda * F.relu(s_null).pow(2).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

        va_lg2, _ = predict_logits_gpu(model, va_x8, bs=bs, device=device)
        va_lg4 = torch.cat([va_lg2, torch.zeros_like(va_lg2)], dim=1)
        va_loss, _ = fiberseq_masked_bce_loss(va_lg4, va_x8[:, 4:8, :], va_mask, input_mode="5base")
        va_val = float(va_loss.item())
        if va_val < best_va:
            best_va = va_val
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"    ep {ep:2d}/{epochs} | val_bce={va_val:.5f} (best={best_va:.5f})", flush=True)

    assert best_st is not None
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    return time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", type=int, default=96)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-train", type=int, default=0, help="Optional cap for smoke testing (0 = full 25,000)")
    ap.add_argument("--include-cycle0", action="store_true", help="Also run Cycle-0 Null Silence ablation")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=THIS_DIR / "results" / "fiberseq_gm12878_ddg_160tf_admc2_gpu_game.json",
    )
    args = ap.parse_args()

    set_seed(17)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | TFin3D: {resolve_tfin3d_dir()}", flush=True)

    d = np.load(FULL_LOCUS_NPZ)
    d_vep = np.load(VEP_NPZ)
    d_sm = np.load(SM_NPZ)
    d_ad = np.load(ADASTRA_NPZ) if ADASTRA_NPZ.exists() else None

    sl = slice(250, 750)
    tr_x8_1kb = torch.from_numpy(d["tr_x8"].astype(np.float32))
    tr_mask_1kb = torch.from_numpy(d["tr_mask"].astype(np.float32))
    if args.max_train > 0:
        tr_x8_1kb = tr_x8_1kb[: args.max_train]
        tr_mask_1kb = tr_mask_1kb[: args.max_train]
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

    # Load locked flagship baseline JSON for transparent side-by-side comparison
    flagship_ref_path = THIS_DIR / "results" / "fiberseq_gm12878_ddg_121tf_1kx5_gpu_game.json"
    flagship_ref = json.loads(flagship_ref_path.read_text()) if flagship_ref_path.exists() else None

    arms = [("fiberseq_ddg_160tf_admc2_c96", 0.0)]
    if args.include_cycle0:
        arms.append(("fiberseq_ddg_160tf_admc2_cycle0_c96", 0.02))

    results: Dict[str, Dict] = {}
    best_model = None
    best_name = None
    best_bpr = -1.0

    for name, c0_lam in arms:
        print(f"\n=== Training {name} (N_train={len(tr_x8_1kb):,}, cycle0_lambda={c0_lam}) ===", flush=True)
        set_seed(17)
        m = FiberSeqDDG160TFADMC2Net(
            n_denovo=24,
            channels=args.channels,
            n_blocks=args.blocks,
            atlas_version="v03_160tf",
            use_admc2_dinuc=True,
        )
        assert m.n_known == 160, f"Expected 160 unique human TFs, got {m.n_known}"
        n_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
        dt = train_fiberseq_v3_gpu(
            m,
            tr_x8_1kb,
            tr_mask_1kb,
            va_x8,
            va_mask,
            epochs=args.epochs,
            bs=args.batch_size,
            lr=2.5e-3,
            cycle0_lambda=c0_lam,
            device=device,
        )

        te_lg, te_pn = predict_logits_gpu(m, te_x8, bs=args.batch_size, device=device, has_pnuc=True)
        loc = _eval_predictions(
            torch.cat([te_lg, torch.zeros_like(te_lg)], dim=1).numpy(),
            te_x8.numpy(),
            te_mask.numpy(),
            te_nuc,
            te_pn,
            "5base",
        )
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

        mus = m.statmech.mu_tf[0, : m.n_known, 0].detach().cpu().numpy()
        order = np.argsort(-mus)
        top_tfs = [(m.pwm_scanner.tf_names[i], round(float(mus[i]), 3)) for i in order[:15]]
        _, gates = m.stem.effective_dinuc_weights()
        mean_admc2_gate = round(float(gates.detach().mean().item()), 4)

        print(
            f"  [{name}] params={n_p:,} ({dt:.1f}s) | BCE={loc['m6a_bce']:.5f} bp_r={loc['m6a_bp_r']:.5f} "
            f"acc50={loc['acc50_pooled_r']:.5f} | VEP={vep['all_r']:+.5f} (strong={vep['strong_r']:+.5f}) | "
            f"SM_AUC={sm_auc:.5f} | ADASTRA={ad_res['all_r']:+.5f} | admc2_gate={mean_admc2_gate:.4f}",
            flush=True,
        )
        print(f"  [Top 15 learned GM12878 mu_tf]: {top_tfs}", flush=True)

        results[name] = {
            "params": int(n_p),
            "n_known_tfs": int(m.n_known),
            "n_admc2_selex_tfs": int(m.pwm_scanner.n_admc2_tfs),
            "mean_denovo_admc2_gate": mean_admc2_gate,
            "train_s": round(dt, 1),
            "locus": {k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v) for k, v in loc.items()},
            "vep_gm12878_het_snps": {k: round(float(v), 5) for k, v in vep.items()},
            "single_mol_auroc": round(float(sm_auc), 5),
            "adastra_k562_chr20": ad_res,
            "top_learned_mu_tfs": top_tfs,
        }

        if float(loc["m6a_bp_r"]) > best_bpr:
            best_bpr = float(loc["m6a_bp_r"])
            best_model = m.cpu()
            best_name = name
        else:
            del m
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Verify GAME Native == Local HTTP equivalence on 20 test windows
    assert best_model is not None
    best_model = best_model.to(device).eval()
    sub_x8 = te_x8[:20]

    def _encode_seqs_from_x8(x8_t: torch.Tensor) -> List[str]:
        idx = x8_t[:, :4, :].argmax(dim=1).numpy()
        lut = np.array(list("ACGT"))
        return ["".join(lut[row].tolist()) for row in idx]

    sub_seqs = _encode_seqs_from_x8(sub_x8)
    seq_to_x6 = {s: x8_to_x6(sub_x8[i : i + 1]) for i, s in enumerate(sub_seqs)}

    def _predict_game(seqs: List[str]) -> np.ndarray:
        xb = torch.cat([seq_to_x6[s] for s in seqs], dim=0).to(device)
        with torch.no_grad():
            lg, _ = best_model(xb)
        return torch.sigmoid(lg).mean(dim=(1, 2)).float().cpu().numpy()

    native_preds = _predict_game(sub_seqs)
    srv, url = start_local_game_server(_predict_game)
    try:
        http_client = make_http_game_client(url)
        http_preds = np.asarray(http_client(sub_seqs), dtype=np.float64)
    finally:
        srv.shutdown()
        srv.server_close()

    max_diff = float(np.max(np.abs(native_preds.astype(np.float64) - http_preds)))
    print(f"\n[GAME Equivalence ({best_name})] max_abs_diff = {max_diff:.2e}", flush=True)
    assert max_diff < 1e-5, f"GAME equivalence failed: {max_diff}"

    payload = {
        "config": {
            "n_train_1kb": int(len(tr_x8_1kb)),
            "n_val_500bp": int(len(va_x8)),
            "n_test_500bp": int(len(te_x8)),
            "channels": args.channels,
            "blocks": args.blocks,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": 17,
            "atlas_version": "v03_160tf",
            "device": str(device),
        },
        "locked_flagship_121tf_reference": flagship_ref["models"]["fiberseq_ddg_121tf_1kx5_c96"] if flagship_ref else None,
        "locked_flagship_pure_cnn_reference": flagship_ref["models"]["fiberseq_pure_cnn_c96"] if flagship_ref else None,
        "models": results,
        "game_equivalence": {"model": best_name, "n_windows": len(sub_seqs), "max_abs_diff": max_diff},
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
