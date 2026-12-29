#!/usr/bin/env python3
"""
Option 3 — Collective 6-op EvoFlow + Wall 5 ModDrop & Annealed Correlate-Scaffold Collapse
+ Expanded 173-TF Human Atlas (+13 Missing Housekeeping/Border JASPAR PFMs).

Tests two direct scientific hypotheses on real GM12878 chr20 single-fiber chromatin:
  1. Temporary Correlate Memorization -> Annealed Correlate-Scaffold Collapse:
     In `flagship` Stage 3b (`unified_tf160_border_coll_6op`), broad 80-120 bp GC/CpG-cliff
     tracks (`b_even`, `b_odd`) lifted Boltz m6A correlation to r = -0.713, but starved
     the 1-bp causal TF PWMs so zero-shot het-SNP VEP stayed at r = +0.207.
     We compare:
       - `flagship_6op_160tf_baseline`:   p_drop_border = 0.0 (reproduces Stage 3b)
       - `6op_160tf_moddrop_p05`:         constant Wall 5 ModDrop (p_drop_border = 0.5)
       - `6op_160tf_scaffold_collapse`:   annealed p_drop_border: 0.0 -> 0.85 over ep 1..16
                                          (memorize broad correlate scaffold early, then
                                           collapse it so 1-bp TF PWMs absorb the causal signal!)
  2. Expanded 173-TF Atlas (+13 Missing Housekeeping/Border TFs: SP1, SP3, KLF5, KLF9,
     NFYA, NFYB, GABPA, E2F1, E2F4, ZBTB33, THAP11, ATF1, REST):
       - `6op_173tf_moddrop_p05`:         173 TFs + constant ModDrop p = 0.5
       - `6op_173tf_scaffold_collapse`:   173 TFs + annealed correlate-scaffold collapse

Evaluated on locked GM12878 chr20:49-63 Mb (1,000 held-out loci, ~17.4k fibers):
  - Held-out CTMC edit-step NLL, Top-1 / Top-5 (+ paired locus-cluster bootstrap z-scores)
  - Exact analytical Boltzmann marginals (loc_cov_r, loc_m6a_anti_r, profile_24bp_r)
  - Vectorized Gillespie rollout (20,000 fibers: dyads, NRL JSD, unconfounded collective_shift)
  - Zero-shot phased diploid het-SNP VEP (600 GM12878 SNPs, 69 strong, low-d5mC + paired bootstrap Δr)
  - Zero-shot chr20 ADASTRA SNPs (241 SNPs)
  - Exact float64 RC-equivariance (< 1e-11) & GAME Native == Local HTTP (0.00e+00).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import os

THIS_DIR = Path(__file__).resolve().parent
DREAM_DIR = THIS_DIR.parent / "dream_prixfixe_biophys"
ALGO_DIR = THIS_DIR.parent / "algo_eval_ic50"
TFIN3D_ROOT = Path(os.environ.get("TFIN3D_DIR", "/workspace/TFin3D"))
for p in (THIS_DIR, DREAM_DIR, ALGO_DIR, TFIN3D_ROOT / "pfmc2"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault("TFIN3D_DIR", str(TFIN3D_ROOT))

from biophys_adapter import HumanDDGPWMPrior  # noqa: E402
from eval_ic50 import set_seed  # noqa: E402
from fiberseq_collective_evoflow_gpu_game import (  # noqa: E402
    BUNDLES_NPZ,
    MISSING_BORDER_CONSENSUSES,
    N_BINS,
    OP_COLL_LEFT,
    OP_COLL_RIGHT,
    OP_LEFT,
    OP_RIGHT,
    VEP_NPZ,
    WIN_LEN,
    CollectiveBarrierEvoFlow,
    Stage3BiophysicalFeatureExtractor,
    border_peak_sharpness,
    build_split_transitions,
    compute_nrl_hist,
    ct_loss,
    gather_feats,
    jsd,
    paired_locus_bootstrap_z,
    pearson_r,
    precompute_split_features,
    pseudo_likelihood_loss,
    rc_x6,
    spearman_r,
    unconfounded_collective_shift_r,
    verify_game_http,
)
from human_lentimpra_3seed_cagi5_rigor_gpu_game import fisher_z_ci, paired_bootstrap_delta_r  # noqa: E402

ADASTRA_NPZ = Path("/tmp/tfin3d_fiberseq/chr20_adastra_vep.npz")
EXTRA_PFMS_JSON = THIS_DIR / "data" / "housekeeping_13tf_pfms.json"
OUT_JSON = THIS_DIR / "results" / "fiberseq_evoflow_moddrop_173tf_gpu_game.json"


class HumanDDGPWMPrior173(HumanDDGPWMPrior):
    """
    160 Tier 1-4 TFin3D human TFs + 13 missing housekeeping/border/repressor JASPAR PFMs
    (SP1, SP3, KLF5, KLF9, NFYA, NFYB, GABPA, E2F1, E2F4, ZBTB33, THAP11, ATF1, REST) = 173 TFs.
    Zero sigmoid saturation, exact RC symmetry, padded to shared odd kernel width.
    """

    def __init__(self, extra_pfms_path: Optional[Path] = EXTRA_PFMS_JSON, max_tfs: int = 200):
        super().__init__(max_tfs=max_tfs)
        if extra_pfms_path is None or not Path(extra_pfms_path).exists():
            return

        extra_entries = json.loads(Path(extra_pfms_path).read_text())
        seen = set(self.tf_names)
        extra_pwms, extra_names = [], []
        for entry in extra_entries:
            tf = entry["tf"]
            if tf in seen:
                continue
            pfm = np.array(entry["pfm"], dtype=np.float64)
            probs = (pfm + 0.25) / (pfm.sum(axis=0, keepdims=True) + 1.0)
            pwm = np.log2(probs / 0.25).astype(np.float32)
            extra_pwms.append(pwm)
            extra_names.append(tf)
            seen.add(tf)

        if not extra_pwms:
            return

        old_w = self.w_fwd.shape[2]
        max_w = max(old_w, max(p.shape[1] for p in extra_pwms))
        if max_w % 2 == 0:
            max_w += 1
        self.pad = max_w // 2

        n_old = self.n_tfs
        n_ext = len(extra_pwms)
        n_new = n_old + n_ext

        w_new = np.zeros((n_new, 4, max_w), dtype=np.float32)
        old_pad_l = (max_w - old_w) // 2
        w_new[:n_old, :, old_pad_l : old_pad_l + old_w] = self.w_fwd.cpu().numpy()

        max_ic_new = np.zeros((n_new,), dtype=np.float32)
        max_ic_new[:n_old] = self.max_ic.view(-1).cpu().numpy()

        # Sensible biophysical defaults for housekeeping promoter/border TFs (strong nucleosome displacement)
        clash_new = np.full((n_new,), 0.45, dtype=np.float32)
        min_clash_new = np.full((n_new,), 0.25, dtype=np.float32)
        peel_new = np.full((n_new,), 0.15, dtype=np.float32)
        clash_new[:n_old] = self.clash_core.view(-1).cpu().numpy()
        min_clash_new[:n_old] = self.min_clash.view(-1).cpu().numpy()
        peel_new[:n_old] = self.peel_relief.view(-1).cpu().numpy()

        for i, pwm in enumerate(extra_pwms):
            pl = (max_w - pwm.shape[1]) // 2
            w_new[n_old + i, :, pl : pl + pwm.shape[1]] = pwm
            max_ic_new[n_old + i] = float(np.maximum(pwm.max(axis=0), 0.0).sum())

        self.n_tfs = n_new
        self.tf_names = list(self.tf_names) + extra_names
        w_t = torch.from_numpy(w_new)
        self.w_fwd = w_t
        self.w_rc = torch.flip(w_t, dims=[1, 2])
        self.max_ic = torch.from_numpy(max_ic_new).view(1, -1, 1)
        self.clash_core = torch.from_numpy(clash_new).view(1, -1, 1)
        self.min_clash = torch.from_numpy(min_clash_new).view(1, -1, 1)
        self.peel_relief = torch.from_numpy(peel_new).view(1, -1, 1)


class Stage3BiophysicalFeatureExtractor173(Stage3BiophysicalFeatureExtractor):
    """Exact Stage 3b extractor upgraded to 173 human TFs (+13 missing housekeeping/border PFMs)."""

    def __init__(self, use_173: bool = True, dtype: torch.dtype = torch.float32):
        super().__init__(dtype=dtype)
        if use_173:
            self.prior = HumanDDGPWMPrior173(extra_pfms_path=EXTRA_PFMS_JSON, max_tfs=200)
            self.n_tfs = self.prior.n_tfs
            self.tf_names = list(self.prior.tf_names)


def verify_rc_equivariance_173_float64(device: torch.device) -> Dict[str, float]:
    """Verify exact float64 RC equivariance (< 1e-11) for 173-TF extractor + 6-op EvoFlow."""
    torch.manual_seed(7)
    ext64 = Stage3BiophysicalFeatureExtractor173(use_173=True, dtype=torch.float64).to(device).eval()
    model64 = CollectiveBarrierEvoFlow(
        n_ops=6, use_tf160=True, use_border=True, n_tfs=ext64.n_tfs, dtype=torch.float64
    ).to(device).eval()
    with torch.no_grad():
        for p in model64.parameters():
            p.copy_(torch.randn_like(p) * 0.2)

    B = 4
    bases = torch.randint(0, 4, (B, WIN_LEN), device=device)
    x6 = torch.zeros((B, 6, WIN_LEN), device=device, dtype=torch.float64)
    x6[:, :4, :].scatter_(1, bases.unsqueeze(1), 1.0)
    x6[:, 4, :] = torch.rand((B, WIN_LEN), device=device, dtype=torch.float64) * x6[:, 1, :]
    x6[:, 5, :] = torch.rand((B, WIN_LEN), device=device, dtype=torch.float64) * x6[:, 2, :]

    st = torch.zeros((B, N_BINS), device=device, dtype=torch.float64)
    st[0, [5, 25, 45]] = 1.0
    st[1, [8, 28]] = 1.0
    st[2, [4, 20, 40, 58]] = 1.0
    st[3, [12, 35, 55]] = 1.0

    with torch.no_grad():
        f_fwd = ext64(x6)
        f_rc = ext64(rc_x6(x6))
        feat_err = 0.0
        for k in ("a_nuc", "tf_ddg", "clash_3", "b_even", "b_motifs"):
            feat_err = max(feat_err, float((f_rc[k] - torch.flip(f_fwd[k], dims=[2])).abs().max().item()))
        odd_err = float((f_rc["b_odd"] + torch.flip(f_fwd["b_odd"], dims=[2])).abs().max().item())

        r_fwd, _, _, _ = model64(st, f_fwd)
        r_rc, _, _, _ = model64(torch.flip(st, dims=[1]), f_rc)
        perm6 = [0, 1, 3, 2, 5, 4]
        rate_err = float((r_rc - torch.flip(r_fwd[:, perm6, :], dims=[2])).abs().max().item())

        m_fwd = model64.exact_boltzmann_marginals(f_fwd, B, device)
        m_rc = model64.exact_boltzmann_marginals(f_rc, B, device)
        marg_err = float((m_rc - torch.flip(m_fwd, dims=[1])).abs().max().item())

    return {
        "n_tfs": ext64.n_tfs,
        "even_feat_rc_err": feat_err,
        "odd_feat_rc_err": odd_err,
        "rate_6op_rc_err": rate_err,
        "boltzmann_marg_rc_err": marg_err,
    }


def apply_border_dropout(fb: Dict[str, torch.Tensor], p_drop: float) -> Dict[str, torch.Tensor]:
    """
    Drop broad 80-120 bp correlate scaffold tracks (`b_even`, `b_odd`) per sample with
    probability `p_drop`, while keeping 1-bp causal TF PWMs (`tf_ddg`, `b_motifs`) and
    `a_nuc` / `clash_3` 100% active!
    """
    if p_drop <= 0.0:
        return fb
    B = fb["b_even"].shape[0]
    dev = fb["b_even"].device
    keep = (torch.rand((B, 1, 1), device=dev) >= p_drop).to(dtype=fb["b_even"].dtype)
    out = dict(fb)
    out["b_even"] = fb["b_even"] * keep
    out["b_odd"] = fb["b_odd"] * keep
    return out


def p_drop_schedule(ep: int, epochs: int, mode: str) -> float:
    if mode == "none":
        return 0.0
    if mode == "moddrop_p05":
        return 0.5
    if mode == "scaffold_collapse":
        # Epochs 1..4: warm-start broad correlate scaffold (p = 0.0)
        # Epochs 5..16: linearly collapse scaffold 0.0 -> 0.85 so 1-bp TF PWMs absorb causal signal
        # Epochs 17..epochs: hold at 0.85 (retaining slight border calibration for inference!)
        if ep <= 4:
            return 0.0
        ramp_end = max(12, int(round(0.8 * epochs)))
        if ep >= ramp_end:
            return 0.85
        frac = (ep - 4) / float(ramp_end - 4)
        return 0.85 * frac
    raise ValueError(f"Unknown schedule mode: {mode}")


def train_and_eval_evoflow_arm(
    arm_name: str,
    *,
    schedule_mode: str,
    n_tfs: int,
    tf_names: List[str],
    tr_trans: Dict[str, np.ndarray],
    va_trans: Dict[str, np.ndarray],
    te_trans: Dict[str, np.ndarray],
    tr_fib: np.ndarray,
    tr_nfib: np.ndarray,
    te_fib: np.ndarray,
    te_nfib: np.ndarray,
    tr_feats: Dict[str, torch.Tensor],
    va_feats: Dict[str, torch.Tensor],
    te_feats: Dict[str, torch.Tensor],
    vep_hp1_feats: Dict[str, torch.Tensor],
    vep_hp2_feats: Dict[str, torch.Tensor],
    vep_data: Dict[str, np.ndarray],
    adastra_ref_feats: Optional[Dict[str, torch.Tensor]],
    adastra_alt_feats: Optional[Dict[str, torch.Tensor]],
    adastra_y: Optional[np.ndarray],
    real_te_stats: Dict,
    epochs: int,
    batch_size: int,
    device: torch.device,
    seed: int = 17,
) -> Tuple[CollectiveBarrierEvoFlow, Dict, np.ndarray, np.ndarray]:
    t0 = time.perf_counter()
    set_seed(seed)
    model = CollectiveBarrierEvoFlow(
        n_ops=6, use_tf160=True, use_border=True, n_tfs=n_tfs
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    high_dim_params, core_params = [], []
    for name, p in model.named_parameters():
        if "w_tf_" in name or "w_bm_" in name:
            high_dim_params.append(p)
        else:
            core_params.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": core_params, "lr": 1.5e-2, "weight_decay": 1e-4},
            {"params": high_dim_params, "lr": 8e-3, "weight_decay": 1e-2},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-4)

    pl_loc, pl_st = [], []
    for li in range(tr_fib.shape[0]):
        for fi in range(int(tr_nfib[li])):
            pl_loc.append(li)
            pl_st.append(tr_fib[li, fi])
    pl_loc_t = torch.tensor(pl_loc, dtype=torch.long, device=device)
    pl_st_t = torch.from_numpy(np.stack(pl_st, axis=0)).to(device=device, dtype=torch.float32)

    tr_loc_t = torch.from_numpy(tr_trans["loc"]).to(device=device, dtype=torch.long)
    tr_st_t = torch.from_numpy(tr_trans["state"]).to(device=device, dtype=torch.float32)
    tr_op_t = torch.from_numpy(tr_trans["op"]).to(device=device, dtype=torch.long)
    tr_u_t = torch.from_numpy(tr_trans["u"]).to(device=device, dtype=torch.long)
    tr_dt_t = torch.from_numpy(tr_trans["dt"]).to(device=device, dtype=torch.float32)

    va_loc_t = torch.from_numpy(va_trans["loc"]).to(device=device, dtype=torch.long)
    va_st_t = torch.from_numpy(va_trans["state"]).to(device=device, dtype=torch.float32)
    va_op_t = torch.from_numpy(va_trans["op"]).to(device=device, dtype=torch.long)
    va_u_t = torch.from_numpy(va_trans["u"]).to(device=device, dtype=torch.long)
    va_dt_t = torch.from_numpy(va_trans["dt"]).to(device=device, dtype=torch.float32)

    best_va = 1e9
    best_sd = None
    best_ep = 0
    min_select_ep = max(12, int(round(0.75 * epochs))) if schedule_mode == "scaffold_collapse" else 1
    n_tr = len(tr_loc_t)
    n_pl = len(pl_loc_t)
    ep_traj = []

    for ep in range(1, epochs + 1):
        p_drop = p_drop_schedule(ep, epochs, schedule_mode)
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            li = tr_loc_t[idx]
            st = tr_st_t[idx]
            op = tr_op_t[idx]
            u = tr_u_t[idx]
            dt = tr_dt_t[idx]
            fb = gather_feats(tr_feats, li, device)

            if torch.rand(1).item() < 0.5:
                st = torch.flip(st, dims=[1])
                u = (N_BINS - 1) - u
                op_swap = op.clone()
                op_swap[op == OP_LEFT] = OP_RIGHT
                op_swap[op == OP_RIGHT] = OP_LEFT
                op_swap[op == OP_COLL_LEFT] = OP_COLL_RIGHT
                op_swap[op == OP_COLL_RIGHT] = OP_COLL_LEFT
                op = op_swap
                fb = {
                    k: (-torch.flip(v, dims=[2]) if k == "b_odd" else torch.flip(v, dims=[2]))
                    for k, v in fb.items()
                }

            fb_tr = apply_border_dropout(fb, p_drop)
            rates, lr, legal, _ = model(st, fb_tr)
            loss_ct, _, _, _ = ct_loss(rates, lr, legal, op, u, dt)

            p_idx = torch.randint(0, n_pl, (min(512, n_pl),), device=device)
            p_li = pl_loc_t[p_idx]
            p_st = pl_st_t[p_idx]
            p_fb = apply_border_dropout(gather_feats(tr_feats, p_li, device), p_drop)
            loss_pl = pseudo_likelihood_loss(model, p_st, p_fb)

            loss = loss_ct + 0.35 * loss_pl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        va_nlls = []
        with torch.no_grad():
            for i in range(0, len(va_loc_t), 2048):
                li = va_loc_t[i : i + 2048]
                st = va_st_t[i : i + 2048]
                op = va_op_t[i : i + 2048]
                u = va_u_t[i : i + 2048]
                dt = va_dt_t[i : i + 2048]
                fb = gather_feats(va_feats, li, device)
                r, lr, leg, _ = model(st, fb)
                _, pn, _, _ = ct_loss(r, lr, leg, op, u, dt)
                va_nlls.append(pn.cpu().numpy())
        va_nll = float(np.concatenate(va_nlls).mean())
        ep_traj.append({"ep": ep, "p_drop": round(p_drop, 3), "va_nll": round(va_nll, 5)})
        if ep >= min_select_ep and va_nll < best_va:
            best_va = va_nll
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict(best_sd)
    model.eval()

    # 1. Held-out chr20:49-63 Mb Edit-Step NLL & Top-1 / Top-5
    te_loc_t = torch.from_numpy(te_trans["loc"]).to(device=device, dtype=torch.long)
    te_st_t = torch.from_numpy(te_trans["state"]).to(device=device, dtype=torch.float32)
    te_op_t = torch.from_numpy(te_trans["op"]).to(device=device, dtype=torch.long)
    te_u_t = torch.from_numpy(te_trans["u"]).to(device=device, dtype=torch.long)
    te_dt_t = torch.from_numpy(te_trans["dt"]).to(device=device, dtype=torch.float32)

    te_nlls, t1s, t5s, cnts = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(te_loc_t), 2048):
            li = te_loc_t[i : i + 2048]
            st = te_st_t[i : i + 2048]
            op = te_op_t[i : i + 2048]
            u = te_u_t[i : i + 2048]
            dt = te_dt_t[i : i + 2048]
            fb = gather_feats(te_feats, li, device)
            r, lr, leg, _ = model(st, fb)
            _, pn, t1, t5 = ct_loss(r, lr, leg, op, u, dt)
            bs = len(li)
            te_nlls.append(pn.cpu().numpy())
            t1s.append(t1 * bs); t5s.append(t5 * bs); cnts.append(bs)
    te_nll_vec = np.concatenate(te_nlls)
    te_nll = float(te_nll_vec.mean())
    te_top1 = float(sum(t1s) / sum(cnts))
    te_top5 = float(sum(t5s) / sum(cnts))

    # 2. Vectorized Gillespie Steady-State Rollout (20,000 fibers)
    n_loci = te_fib.shape[0]
    nf_sim = 20
    sim_all = np.zeros((n_loci, nf_sim, N_BINS), dtype=np.uint8)
    tot_ops = {"ins": 0, "del": 0, "left": 0, "right": 0, "coll_left": 0, "coll_right": 0}
    with torch.no_grad():
        for i in range(0, n_loci, 100):
            j = min(i + 100, n_loci)
            L_sub = j - i
            idx_rep = torch.arange(i, j).repeat_interleave(nf_sim)
            fb = gather_feats(te_feats, idx_rep, device)
            st_sim, oc = model.simulate_gillespie_vec(
                fb, batch_size=L_sub * nf_sim, horizon_T=8.0, max_jumps=96, seed=100 + i
            )
            sim_all[i:j] = (st_sim.cpu().numpy().reshape(L_sub, nf_sim, N_BINS) > 0.5).astype(np.uint8)
            for k in tot_ops:
                tot_ops[k] += oc[k]

    nf_arr = np.full(n_loci, nf_sim, dtype=np.int16)
    sim_loc_mean = sim_all.sum(axis=2).mean(axis=1)
    sim_loc_std = sim_all.sum(axis=2).std(axis=1)
    sim_prof = sim_all.mean(axis=1)
    ker = np.array([0.2, 0.6, 0.2], dtype=np.float64)
    real_prof_sm = np.apply_along_axis(lambda x: np.convolve(x, ker, mode="same"), 1, real_te_stats["real_prof"])
    sim_prof_sm = np.apply_along_axis(lambda x: np.convolve(x, ker, mode="same"), 1, sim_prof)
    nrl_sim, nrl_p_sim = compute_nrl_hist(sim_all, nf_arr)
    coll_sim = unconfounded_collective_shift_r(sim_all, nf_arr, seed=77)
    sim_sharp = border_peak_sharpness(sim_all, nf_arr)
    valid_sh = np.isfinite(real_te_stats["real_sharp"]) & np.isfinite(sim_sharp)

    rollout = {
        "mean_dyads_per_512bp": round(float(sim_loc_mean.mean()), 3),
        "loc_cov_r": round(pearson_r(sim_loc_mean, real_te_stats["real_loc_mean"]), 4),
        "loc_m6a_anti_r": round(pearson_r(sim_loc_mean, real_te_stats["real_m6a_mean"]), 4),
        "profile_24bp_r": round(pearson_r(sim_prof_sm, real_prof_sm), 4),
        "het_std_r": round(pearson_r(sim_loc_std, real_te_stats["real_loc_std"]), 4),
        "nrl_mean_bp": round(nrl_sim, 2),
        "nrl_jsd": round(jsd(real_te_stats["nrl_p_real"], nrl_p_sim), 5),
        "collective_shift": coll_sim,
        "border_sharpness_r": round(pearson_r(sim_sharp[valid_sh], real_te_stats["real_sharp"][valid_sh]), 4) if valid_sh.sum() > 20 else 0.0,
        "op_counts": tot_ops,
    }

    # 3. Exact Analytical Boltzmann Marginals
    with torch.no_grad():
        all_idx = torch.arange(n_loci)
        fb_te_all = gather_feats(te_feats, all_idx, device)
        marg_te = model.exact_boltzmann_marginals(fb_te_all, n_loci, device).cpu().numpy()
    marg_prof_sm = np.apply_along_axis(lambda x: np.convolve(x, ker, mode="same"), 1, marg_te)
    boltz_loc_mean = marg_te.sum(axis=1)
    boltz_metrics = {
        "mean_dyads_per_512bp": round(float(boltz_loc_mean.mean()), 3),
        "loc_cov_r": round(pearson_r(boltz_loc_mean, real_te_stats["real_loc_mean"]), 4),
        "loc_m6a_anti_r": round(pearson_r(boltz_loc_mean, real_te_stats["real_m6a_mean"]), 4),
        "profile_24bp_r": round(pearson_r(marg_prof_sm, real_prof_sm), 4),
    }

    # 4. Zero-Shot Phased Diploid Het-SNP VEP (600 SNPs, 69 strong) + ADASTRA (241 SNPs)
    nuc_k = np.ones(19, dtype=np.float64)
    def _boltz_delta_acc(f_a: Dict[str, torch.Tensor], f_b: Dict[str, torch.Tensor], n_s: int) -> np.ndarray:
        with torch.no_grad():
            m_a = model.exact_boltzmann_marginals(f_a, n_s, device).cpu().numpy()
            m_b = model.exact_boltzmann_marginals(f_b, n_s, device).cpu().numpy()
        c_a = np.apply_along_axis(lambda x: np.convolve(x, nuc_k, mode="same"), 1, m_a)
        c_b = np.apply_along_axis(lambda x: np.convolve(x, nuc_k, mode="same"), 1, m_b)
        return -(c_a[:, 26:38].mean(axis=1) - c_b[:, 26:38].mean(axis=1))

    n_vep = len(vep_data["delta_acc100"])
    v_idx = torch.arange(n_vep)
    # Full features VEP (border ON at inference) AND pure-causal VEP (border OFF at inference)
    f1 = gather_feats(vep_hp1_feats, v_idx, device)
    f2 = gather_feats(vep_hp2_feats, v_idx, device)
    pred_dacc = _boltz_delta_acc(f1, f2, n_vep)

    # Also compute border-ablated VEP (b_even=0, b_odd=0) to isolate 1-bp TF causal sharpness!
    f1_nob = dict(f1); f1_nob["b_even"] = torch.zeros_like(f1["b_even"]); f1_nob["b_odd"] = torch.zeros_like(f1["b_odd"])
    f2_nob = dict(f2); f2_nob["b_even"] = torch.zeros_like(f2["b_even"]); f2_nob["b_odd"] = torch.zeros_like(f2["b_odd"])
    pred_dacc_nob = _boltz_delta_acc(f1_nob, f2_nob, n_vep)

    obs_dacc = vep_data["delta_acc100"]
    strong = np.abs(obs_dacc) >= 0.08
    low_mc = np.abs(vep_data["delta_5mc100"]) < 0.05
    r_all = pearson_r(pred_dacc, obs_dacc)
    r_str = pearson_r(pred_dacc[strong], obs_dacc[strong])
    lo_a, hi_a, pv_a = fisher_z_ci(r_all, n_vep)
    lo_s, hi_s, pv_s = fisher_z_ci(r_str, int(strong.sum()))
    vep_metrics = {
        "all_600_r": round(r_all, 4),
        "all_600_ci95": [lo_a, hi_a],
        "all_600_p": pv_a,
        "all_600_rho": round(spearman_r(pred_dacc, obs_dacc), 4),
        "strong_69_r": round(r_str, 4),
        "strong_69_ci95": [lo_s, hi_s],
        "strong_sign_acc": round(float(np.mean(np.sign(pred_dacc[strong]) == np.sign(obs_dacc[strong]))), 4),
        "low_d5mc_r": round(pearson_r(pred_dacc[low_mc], obs_dacc[low_mc]), 4),
        "border_off_all_600_r": round(pearson_r(pred_dacc_nob, obs_dacc), 4),
        "border_off_strong_69_r": round(pearson_r(pred_dacc_nob[strong], obs_dacc[strong]), 4),
    }

    adastra_metrics = None
    if adastra_ref_feats is not None and adastra_alt_feats is not None and adastra_y is not None:
        n_ad = len(adastra_y)
        ad_idx = torch.arange(n_ad)
        # ADASTRA label is alt - ref ASB effect -> pred_alt - pred_ref = -(cov_alt - cov_ref)
        pred_ad = _boltz_delta_acc(
            gather_feats(adastra_alt_feats, ad_idx, device),
            gather_feats(adastra_ref_feats, ad_idx, device),
            n_ad,
        )
        r_ad = pearson_r(pred_ad, adastra_y)
        lo_ad, hi_ad, pv_ad = fisher_z_ci(r_ad, n_ad)
        adastra_metrics = {
            "n_snps": n_ad,
            "all_r": round(r_ad, 4),
            "all_rho": round(spearman_r(pred_ad, adastra_y), 4),
            "ci95": [lo_ad, hi_ad],
            "p": pv_ad,
        }

    w_ev = model.w_tf_evict.detach().cpu().numpy()
    top_ev = np.argsort(-w_ev)[:12]
    tf_ev_norm = float(np.linalg.norm(w_ev))
    b_even_norm = float(torch.linalg.norm(model.w_border_even_e).item())
    learned = {
        "best_epoch": best_ep,
        "w_tf_evict_l2": round(tf_ev_norm, 4),
        "w_border_even_l2": round(b_even_norm, 4),
        "top12_evictor_tfs": [(tf_names[int(k)], round(float(w_ev[k]), 3)) for k in top_ev],
        "w_border_even_e": dict(zip(
            ["gc_local_80", "unmeth_cpg_80", "meth_cpg_80", "gc_cliff_120"],
            [round(float(x), 3) for x in model.w_border_even_e.detach().cpu().tolist()],
        )),
        "w_border_odd_push": dict(zip(
            ["gc_grad_100", "unmeth_cpg_grad_100"],
            [round(float(x), 3) for x in model.w_border_odd_push.detach().cpu().tolist()],
        )),
    }

    res = {
        "arm": arm_name,
        "schedule_mode": schedule_mode,
        "n_tfs": n_tfs,
        "params": n_params,
        "train_s": round(time.perf_counter() - t0, 1),
        "val_nll": round(best_va, 5),
        "test_nll": round(te_nll, 5),
        "test_top1": round(te_top1, 4),
        "test_top5": round(te_top5, 4),
        "boltzmann_exact": boltz_metrics,
        "gillespie_rollout": rollout,
        "zeroshot_het_snp_vep": vep_metrics,
        "zeroshot_adastra_241": adastra_metrics,
        "learned_biophysics": learned,
        "epoch_trajectory": ep_traj,
    }
    ad_str = f" | ADASTRA241={adastra_metrics['all_r']:+.4f}" if adastra_metrics else ""
    print(
        f"[{arm_name:30s}] ep={best_ep:2d} te_nll={te_nll:.4f} | "
        f"Boltz cov_r={boltz_metrics['loc_cov_r']:+.4f} m6a_r={boltz_metrics['loc_m6a_anti_r']:+.4f} prof_r={boltz_metrics['profile_24bp_r']:+.4f} | "
        f"Gill NRL={rollout['nrl_mean_bp']:.1f}(JSD={rollout['nrl_jsd']:.4f}) coll_r={rollout['collective_shift']['same_mol_r']:+.4f} | "
        f"VEP600={vep_metrics['all_600_r']:+.4f} (str={vep_metrics['strong_69_r']:+.4f}, nob={vep_metrics['border_off_all_600_r']:+.4f}){ad_str} | "
        f"||w_tf||={tf_ev_norm:.3f} ||w_b||={b_even_norm:.3f}",
        flush=True,
    )
    return model, res, te_nll_vec, pred_dacc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Option 3: 6-op Collective EvoFlow + ModDrop / Annealed Scaffold Collapse + 173 TFs ({device}) ===", flush=True)

    rc_audit = verify_rc_equivariance_173_float64(device)
    print("Exact float64 173-TF RC equivariance audit:", json.dumps(rc_audit), flush=True)
    assert max(
        rc_audit["even_feat_rc_err"],
        rc_audit["odd_feat_rc_err"],
        rc_audit["rate_6op_rc_err"],
        rc_audit["boltzmann_marg_rc_err"],
    ) < 1e-11, f"RC equivariance failed: {rc_audit}"

    d = np.load(BUNDLES_NPZ, allow_pickle=True)
    tr_x6, tr_fib, tr_nfib = d["tr_x6"], d["tr_fib"], d["tr_nfib"]
    va_x6, va_fib, va_nfib = d["va_x6"], d["va_fib"], d["va_nfib"]
    te_x6, te_fib, te_nfib, te_m6a = d["te_x6"], d["te_fib"], d["te_nfib"], d["te_m6a"]

    real_loc_mean = np.array([te_fib[i, : int(te_nfib[i])].sum(axis=1).mean() for i in range(len(te_nfib))])
    real_loc_std = np.array([te_fib[i, : int(te_nfib[i])].sum(axis=1).std() for i in range(len(te_nfib))])
    real_prof = np.stack([te_fib[i, : int(te_nfib[i])].mean(axis=0) for i in range(len(te_nfib))], axis=0)
    real_m6a_mean = te_m6a.sum(axis=1) / np.maximum((te_x6[:, 0] + te_x6[:, 3]).sum(axis=1), 1.0)
    nrl_real, nrl_p_real = compute_nrl_hist(te_fib, te_nfib)
    real_coll = unconfounded_collective_shift_r(te_fib, te_nfib, seed=77)
    real_sharp = border_peak_sharpness(te_fib, te_nfib)
    real_te_stats = {
        "real_loc_mean": real_loc_mean,
        "real_loc_std": real_loc_std,
        "real_prof": real_prof,
        "real_m6a_mean": real_m6a_mean,
        "nrl_mean_bp": round(nrl_real, 2),
        "nrl_p_real": nrl_p_real,
        "collective_shift": real_coll,
        "real_sharp": real_sharp,
    }

    vd = np.load(VEP_NPZ, allow_pickle=True)
    def _x8_500_to_x6_512(x8: np.ndarray) -> np.ndarray:
        x6 = np.concatenate([x8[:, :4, :], x8[:, 6:8, :]], axis=1)
        return np.pad(x6, ((0, 0), (0, 0), (6, 6)), mode="constant", constant_values=0.0).astype(np.float32)

    vep_hp1_x6 = _x8_500_to_x6_512(vd["x8_hp1"])
    vep_hp2_x6 = _x8_500_to_x6_512(vd["x8_hp2"])
    vep_data = {
        "delta_acc100": vd["delta_acc100"].astype(np.float64),
        "delta_5mc100": vd["delta_5mc100"].astype(np.float64),
    }

    ad_ref_x6, ad_alt_x6, ad_y = None, None, None
    if ADASTRA_NPZ.exists():
        ad = np.load(ADASTRA_NPZ, allow_pickle=True)
        # x6_ref / x6_alt are [N, 6, 500] -> pad symmetrically to 512 bp
        ad_ref_x6 = np.pad(ad["x6_ref"].astype(np.float32), ((0, 0), (0, 0), (6, 6)), mode="constant")
        ad_alt_x6 = np.pad(ad["x6_alt"].astype(np.float32), ((0, 0), (0, 0), (6, 6)), mode="constant")
        for k_y in ("asb_es", "es", "effect", "y", "delta_es", "mean_es"):
            if k_y in ad.files:
                ad_y = ad[k_y].astype(np.float64)
                break
        if ad_y is None:
            print(f"Note: ADASTRA keys={ad.files}", flush=True)

    # Precompute both 160-TF and 173-TF feature banks cleanly
    ext160 = Stage3BiophysicalFeatureExtractor173(use_173=False).to(device).eval()
    ext173 = Stage3BiophysicalFeatureExtractor173(use_173=True).to(device).eval()
    print(f"Loaded feature extractors: ext160={ext160.n_tfs} TFs, ext173={ext173.n_tfs} TFs", flush=True)

    feats_bank = {}
    for tag, ext in (("160", ext160), ("173", ext173)):
        feats_bank[tag] = {
            "ext": ext,
            "tr": precompute_split_features(ext, tr_x6, device),
            "va": precompute_split_features(ext, va_x6, device),
            "te": precompute_split_features(ext, te_x6, device),
            "v1": precompute_split_features(ext, vep_hp1_x6, device),
            "v2": precompute_split_features(ext, vep_hp2_x6, device),
            "ar": precompute_split_features(ext, ad_ref_x6, device) if ad_ref_x6 is not None else None,
            "aa": precompute_split_features(ext, ad_alt_x6, device) if ad_alt_x6 is not None else None,
        }

    # Build 6-op edit graph once (identical across all 5 arms!)
    t_g = time.perf_counter()
    tr_t6 = build_split_transitions(tr_fib, tr_nfib, allow_collective=True)
    va_t6 = build_split_transitions(va_fib, va_nfib, allow_collective=True)
    te_t6 = build_split_transitions(te_fib, te_nfib, allow_collective=True)
    print(
        f"6-op edit graph built in {time.perf_counter()-t_g:.1f}s | "
        f"tr={tr_t6['n_steps']} va={va_t6['n_steps']} te={te_t6['n_steps']}",
        flush=True,
    )

    arms_cfg = [
        ("flagship_6op_160tf_baseline", "160", "none"),
        ("6op_160tf_moddrop_p05", "160", "moddrop_p05"),
        ("6op_160tf_scaffold_collapse", "160", "scaffold_collapse"),
        ("6op_173tf_moddrop_p05", "173", "moddrop_p05"),
        ("6op_173tf_scaffold_collapse", "173", "scaffold_collapse"),
    ]

    results, nll_vecs, vep_preds, models = {}, {}, {}, {}
    for arm_name, tag, sched_mode in arms_cfg:
        fb = feats_bank[tag]
        m, res, nv, vp = train_and_eval_evoflow_arm(
            arm_name,
            schedule_mode=sched_mode,
            n_tfs=fb["ext"].n_tfs,
            tf_names=fb["ext"].tf_names,
            tr_trans=tr_t6,
            va_trans=va_t6,
            te_trans=te_t6,
            tr_fib=tr_fib,
            tr_nfib=tr_nfib,
            te_fib=te_fib,
            te_nfib=te_nfib,
            tr_feats=fb["tr"],
            va_feats=fb["va"],
            te_feats=fb["te"],
            vep_hp1_feats=fb["v1"],
            vep_hp2_feats=fb["v2"],
            vep_data=vep_data,
            adastra_ref_feats=fb["ar"],
            adastra_alt_feats=fb["aa"],
            adastra_y=ad_y,
            real_te_stats=real_te_stats,
            epochs=args.epochs,
            batch_size=args.batch_size,
            device=device,
            seed=args.seed,
        )
        results[arm_name] = res
        nll_vecs[arm_name] = nv
        vep_preds[arm_name] = vp
        models[arm_name] = m

    # Paired significance tests vs flagship_6op_160tf_baseline
    base = "flagship_6op_160tf_baseline"
    obs_vep = vep_data["delta_acc100"]
    strong = np.abs(obs_vep) >= 0.08
    paired_nll = {}
    paired_vep = {}
    for arm_name, _, _ in arms_cfg[1:]:
        paired_nll[f"{arm_name}_vs_baseline"] = paired_locus_bootstrap_z(nll_vecs[base], nll_vecs[arm_name], te_t6["loc"])
        paired_vep[f"{arm_name}_vs_baseline_vep600"] = paired_bootstrap_delta_r(obs_vep, vep_preds[base], vep_preds[arm_name])
        paired_vep[f"{arm_name}_vs_baseline_strong69"] = paired_bootstrap_delta_r(obs_vep[strong], vep_preds[base][strong], vep_preds[arm_name][strong])

    print("\nPaired Locus-Cluster Bootstrap ΔNLL vs flagship baseline:", json.dumps(paired_nll, indent=2), flush=True)
    print("Paired Bootstrap Δr (VEP600 / Strong69) vs flagship baseline:", json.dumps(paired_vep, indent=2), flush=True)

    # GAME Native == Local HTTP on best 173-TF arm
    best_173_arm = max(
        ("6op_173tf_moddrop_p05", "6op_173tf_scaffold_collapse"),
        key=lambda a: results[a]["zeroshot_het_snp_vep"]["all_600_r"],
    )
    game_eq = verify_game_http(ext173, models[best_173_arm], te_x6, device)
    assert game_eq["max_abs_diff"] == 0.0, f"GAME mismatch: {game_eq}"

    out = {
        "config": vars(args) | {"device": str(device), "best_173_arm_game_checked": best_173_arm},
        "rc_equivariance_173tf_float64": rc_audit,
        "arms": results,
        "paired_locus_bootstrap_nll": paired_nll,
        "paired_bootstrap_vep": paired_vep,
        "game_equivalence": game_eq,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
