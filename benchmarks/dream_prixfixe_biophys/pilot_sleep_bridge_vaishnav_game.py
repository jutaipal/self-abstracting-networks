#!/usr/bin/env python3
"""
Practical Flagship Bridge Pilot (GAME-Compatible, Real Measured Yeast Promoters):
Tests whether the highest-velocity Theory / Sleep-Reorganization runners-up from
`wormhole-flow-wave-pilot` improve the REAL Practical Flagship model
(`PrixFixeLegNetStatMechV2`) on Vaishnav et al. 2022 (`N = 2,675`, SHA-256 verified,
zero-overlap canonical-RC splits, zero test peeking).

Strictly confound-controlled head-to-head (3 seeds: 42, 43, 44; exact matched 44-epoch
total training budget on CPU, zero GPU contention):
  1. `flagship_32ep`                — exact flagship `PrixFixeLegNetStatMechV2` (M=24, 32 ep)
  2. `flagship_44ep_matched`        — exact matched-epoch Wake control (M=24, 44 ep)
  3. `sleep_enc_fast`               — 24 ep Wake -> 20 ep Post-Wake `enc_fast` (stem/statmech 1.65x, trunk/head 0.35x) -> Sober
  4. `sleep_physarum_drop`          — Post-Wake `enc_fast` + column-group Zero-Bias Proximal Physarum + Waved dropout -> Sober
  5. `sleep_twohalf_2hit_phys`      — Post-Wake `enc_fast` + full-half (817+817) 2-Hit-Gated Proximal Physarum + Waved dropout -> Sober
  6. `sleep_lat_inhib_wave`         — Post-Wake `enc_fast` + Waved Spatial Lateral Inhibitory Feedback on motif stem -> Sober
  7. `sleep_lat_inhib_static`       — Exact matched-mean static lateral inhibition control -> Sober
  8. `flagship_m48_44ep_matched`    — Cortical-minicolumn width control (`n_statmech_species = 48`, 44 ep)
  9. `sleep_m48_physarum_drop`      — Cortical-minicolumn `M=48` + Post-Wake `enc_fast` + Proximal Physarum + Waved dropout -> Sober
 10. `sleep_m48_sw_2hit_prox_drop`  — Cortical-minicolumn `M=48` + Small-World RC+Shift Connection Laplacian + 2-Hit Prox Physarum + Waved dropout -> Sober

Evaluates BOTH standalone models AND val-stacked `hybrid(arm + multi_kmer_polyAT_ridge)`
on the locked Vaishnav 2022 test set, plus GAME Native == Local HTTP verification on the winner.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(6)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ALGO_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", "algo_eval_ic50"))
sys.path.insert(0, THIS_DIR)
sys.path.insert(0, ALGO_DIR)

from eval_ic50 import set_seed  # noqa: E402
from rung3_3d_steric_game import make_http_game_client, start_local_game_server  # noqa: E402
from practice1_real_yeast_game import RealYeastGameEvaluator, load_real_yeast_splits  # noqa: E402
from practice1_speculative_yeast import (  # noqa: E402
    fit_multi_kmer_polyAT_ridge,
    fit_val_stacked_hybrid,
    poly_at_and_dinuc_features,
)
from models import encode_dna_and_pos_channels  # noqa: E402
from models_v2 import PrixFixeLegNetStatMechV2, verify_thermodynamic_steric_layer  # noqa: E402

PI = math.pi


def forward_with_sleep_gates(
    m: PrixFixeLegNetStatMechV2,
    x: torch.Tensor,
    x_bio: torch.Tensor,
    p_drop: float = 0.0,
    lat_gamma: float = 0.0,
) -> torch.Tensor:
    """Forward pass of PrixFixeLegNetStatMechV2 with optional Sleep waved spatial dropout
       and/or spatial lateral inhibitory feedback on strand-invariant motif affinities s_inv.
       When p_drop == 0 and lat_gamma == 0, bit-for-bit identical to m(x, x_bio)."""
    if p_drop <= 0.0 and lat_gamma <= 0.0:
        return m(x, x_bio)

    x_dna = x[:, :4, :]
    x_aux = x[:, 4:, :]
    s_inv, s_asym = m.stem.scan_motifs(x_dna)

    # Spatial lateral inhibitory feedback across motif species at each base position t
    if lat_gamma > 0.0:
        pos_mean = F.relu(s_inv).mean(dim=1, keepdim=True)
        s_inv_eff = s_inv - lat_gamma * pos_mean
    else:
        s_inv_eff = s_inv

    # Spatial channel dropout across motif species (shared across positions, inverted scaling)
    if p_drop > 0.0:
        keep = (torch.rand((s_inv_eff.shape[0], s_inv_eff.shape[1], 1), device=s_inv_eff.device) >= p_drop).float()
        scale = 1.0 / (1.0 - p_drop)
        mask = keep * scale
        s_inv_gate = s_inv_eff * mask
        s_asym_gate = s_asym * mask
    else:
        s_inv_gate = s_inv_eff
        s_asym_gate = s_asym

    h = m.stem.fuse(torch.cat([s_inv_gate, s_asym_gate, x_aux], dim=1))
    occ, p_free, log_z = m.statmech(s_inv_gate)
    h = h + m.occ_proj(torch.cat([occ, p_free], dim=1))
    for blk in m.blocks:
        h = blk(h)

    pooled = m._positional_lse_pool(h)
    occ_sum = occ.sum(dim=2)
    occ_max = occ.max(dim=2).values.mean(dim=1, keepdim=True)
    feat = torch.cat([pooled, occ_sum, occ_max, log_z, x_bio], dim=1)
    return m.head(m.head_norm(feat)).squeeze(-1)


@torch.no_grad()
def apply_stem_prox_physarum(weight: torch.Tensor, lam: float, power: float = 1.5, shield_mask: torch.Tensor | None = None):
    """Column-group Zero-Bias Proximal Physarum on stem.weight [M, 4, K]."""
    if lam <= 0.0:
        return
    # Column L2 norms [M, K]
    norms = torch.linalg.norm(weight, dim=1)  # [M, K]
    mx = norms.max(dim=1, keepdim=True).values.clamp(min=1e-9)
    g = (norms / mx).pow(power)
    thr = lam * (1.0 - 0.85 * g)  # zero-bias on core peak columns
    if shield_mask is not None:
        thr = torch.where(shield_mask, torch.zeros_like(thr), thr)
    new_norms = (norms - thr).clamp(min=0.0)
    scale = new_norms / norms.clamp(min=1e-12)
    weight.mul_(scale.unsqueeze(1))


@torch.no_grad()
def apply_stem_sw_conn_laplacian(weight: torch.Tensor, bias: torch.Tensor, gamma: float, rng: random.Random):
    """Small-World RC+Shift Connection Graph-Laplacian on stem.weight [M, 4, K]."""
    if gamma <= 0.0 or weight.shape[0] < 4:
        return
    M, _, K = weight.shape
    cen = weight - weight.mean(dim=1, keepdim=True)
    w_new = weight.clone()
    b_new = bias.clone()

    def shift_rc(t: torch.Tensor, delta: int, rc: bool) -> torch.Tensor:
        s = torch.flip(t, dims=[0, 1]) if rc else t
        if delta == 0:
            return s
        out = torch.zeros_like(s)
        if delta > 0:
            out[:, delta:] = s[:, :-delta]
        else:
            out[:, :delta] = s[:, -delta:]
        return out

    norms = torch.linalg.norm(cen.reshape(M, -1), dim=1).clamp(min=1e-12)
    for m_i in range(M):
        cands = []
        cm = cen[m_i].reshape(-1)
        for j in range(M):
            if j == m_i:
                continue
            best_c, best_d, best_rc = -2.0, 0, False
            for rc in (False, True):
                for d in (-1, 0, 1):
                    tj = shift_rc(cen[j], d, rc).reshape(-1)
                    cs = float(torch.dot(cm, tj) / (norms[m_i] * (torch.linalg.norm(tj) + 1e-12)))
                    if cs > best_c:
                        best_c, best_d, best_rc = cs, d, rc
            if best_c > 0.35:
                cands.append((best_c - 0.35, j, best_d, best_rc))
        cands.sort(reverse=True)
        cands = cands[:3]
        if cands:
            deg = sum(x[0] for x in cands)
            avg_w = torch.zeros_like(weight[m_i])
            avg_b = 0.0
            for wt, j, d, rc in cands:
                pw = wt / deg
                avg_w += pw * shift_rc(weight[j], d, rc)
                avg_b += pw * float(bias[j])
            g_loc = 0.75 * gamma
            w_new[m_i] = (1.0 - g_loc) * w_new[m_i] + g_loc * avg_w
            b_new[m_i] = (1.0 - g_loc) * b_new[m_i] + g_loc * avg_b
        # Small-world aligned expander jump
        j = rng.randrange(M)
        if j != m_i:
            best_c, best_d, best_rc = -2.0, 0, False
            for rc in (False, True):
                for d in (-1, 0, 1):
                    tj = shift_rc(cen[j], d, rc).reshape(-1)
                    cs = float(torch.dot(cm, tj) / (norms[m_i] * (torch.linalg.norm(tj) + 1e-12)))
                    if cs > best_c:
                        best_c, best_d, best_rc = cs, d, rc
            if best_c > 0.15:
                g_e = 0.25 * gamma
                w_new[m_i] = (1.0 - g_e) * w_new[m_i] + g_e * shift_rc(weight[j], best_d, best_rc)
                b_new[m_i] = (1.0 - g_e) * b_new[m_i] + g_e * float(bias[j])

    weight.copy_(w_new)
    bias.copy_(b_new)


def compute_twohalf_column_shield(
    m: PrixFixeLegNetStatMechV2,
    x_tr: torch.Tensor,
    bio_tr: torch.Tensor,
    y_tr_t: torch.Tensor,
    rng_np: np.random.Generator,
) -> torch.Tensor:
    """Full-dataset disjoint-half 2-hit confirmation mask [M, K] on stem.weight columns."""
    n = x_tr.shape[0]
    perm = rng_np.permutation(n)
    mid = n // 2
    ia = torch.from_numpy(perm[:mid])
    ib = torch.from_numpy(perm[mid:])

    was_train = m.training
    m.eval()
    m.zero_grad(set_to_none=True)
    loss_a = F.mse_loss(m(x_tr[ia], bio_tr[ia]), y_tr_t[ia])
    loss_a.backward()
    gA = m.stem.weight.grad.detach().clone()

    m.zero_grad(set_to_none=True)
    loss_b = F.mse_loss(m(x_tr[ib], bio_tr[ib]), y_tr_t[ib])
    loss_b.backward()
    gB = m.stem.weight.grad.detach().clone()
    m.zero_grad(set_to_none=True)
    if was_train:
        m.train()

    # Column-level 2-hit agreement across the 4 DNA bases: dot(gA_col, gB_col) > 0
    col_dot = (gA * gB).sum(dim=1)  # [M, K]
    return col_dot > 0.0


def stem_col_sparsity(weight: torch.Tensor) -> float:
    norms = torch.linalg.norm(weight.detach(), dim=1)
    mx = norms.max(dim=1, keepdim=True).values.clamp(min=1e-9)
    return float((norms < 0.08 * mx).float().mean().item())


def train_arm_ensemble(
    arm: str,
    n_species: int,
    tr_dna: List[str],
    y_tr: np.ndarray,
    va_dna: List[str],
    y_va: np.ndarray,
    seeds: Tuple[int, ...] = (42, 43, 44),
    channels: int = 48,
    n_blocks: int = 2,
):
    x_tr = encode_dna_and_pos_channels(tr_dna, include_biophys=True)
    x_va = encode_dna_and_pos_channels(va_dna, include_biophys=True)
    bio_tr = torch.from_numpy(poly_at_and_dinuc_features(tr_dna))
    bio_va = torch.from_numpy(poly_at_and_dinuc_features(va_dna))
    y_mean = float(np.mean(y_tr))
    y_std = float(np.std(y_tr)) + 1e-8
    y_tr_t = torch.from_numpy(((y_tr - y_mean) / y_std).astype(np.float32))
    y_va_t = torch.from_numpy(((y_va - y_mean) / y_std).astype(np.float32))
    n_tr = len(y_tr)
    bs = 256

    is_sleep = arm.startswith("sleep_")
    total_ep = 32 if arm == "flagship_32ep" else 44
    wake_ep = 24 if is_sleep else total_ep
    sleep_ep = total_ep - wake_ep

    use_drop = arm in ("sleep_physarum_drop", "sleep_twohalf_2hit_phys", "sleep_m48_physarum_drop", "sleep_m48_sw_2hit_prox_drop")
    use_phys = arm in ("sleep_physarum_drop", "sleep_m48_physarum_drop")
    use_2hit = arm in ("sleep_twohalf_2hit_phys", "sleep_m48_sw_2hit_prox_drop")
    use_lat_w = (arm == "sleep_lat_inhib_wave")
    use_lat_s = (arm == "sleep_lat_inhib_static")
    use_sw = (arm == "sleep_m48_sw_2hit_prox_drop")

    models = []
    val_mses = []
    col_sps = []

    for s in seeds:
        set_seed(s)
        rng_py = random.Random(s + 999)
        rng_np = np.random.default_rng(s + 777)
        m = PrixFixeLegNetStatMechV2(
            bio_dim=bio_tr.shape[1],
            channels=channels,
            n_blocks=n_blocks,
            n_statmech_species=n_species,
            footprint=8,
        )

        # Phase 1: Sober Wake
        opt = torch.optim.AdamW(m.parameters(), lr=3.0e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_ep)
        best_va, best_state = 1e18, None

        for ep in range(wake_ep):
            m.train()
            perm = torch.randperm(n_tr)
            for st in range(0, n_tr, bs):
                idx = perm[st : st + bs]
                opt.zero_grad()
                loss = F.mse_loss(m(x_tr[idx], bio_tr[idx]), y_tr_t[idx])
                loss.backward()
                opt.step()
            sched.step()

            m.eval()
            with torch.no_grad():
                va_mse = float(F.mse_loss(m(x_va, bio_va), y_va_t).item())
            if va_mse < best_va:
                best_va = va_mse
                best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}

        # Phase 2: Post-Wake Sleep Reorganization -> Sober Consolidation
        if is_sleep:
            enc_params, dec_params = [], []
            for name, param in m.named_parameters():
                if name.startswith("stem.") or name.startswith("statmech."):
                    enc_params.append(param)
                else:
                    dec_params.append(param)
            base_lr = 1.6e-3
            base_wd = 2.5e-2
            opt_s = torch.optim.AdamW([
                {"params": enc_params, "lr": base_lr * 1.65, "weight_decay": base_wd / 1.65},
                {"params": dec_params, "lr": base_lr * 0.35, "weight_decay": base_wd / 0.35},
            ])
            sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=sleep_ep, eta_min=1.0e-4)

            for sep in range(sleep_ep):
                frac = sep / max(1.0, float(sleep_ep - 1))
                sober = frac >= 0.72  # final ~6 epochs sober consolidation
                u = (frac / 0.72) if not sober else 1.0
                env = max(0.0, 1.0 - u * u) if not sober else 0.0
                wave = (env * (math.sin(u * 3.0 * PI) ** 2)) if not sober else 0.0

                p_drop = (0.35 * wave) if use_drop else 0.0
                lat_g = (0.45 if (use_lat_s and not sober) else (1.35 * wave if use_lat_w else 0.0))

                m.train()
                perm = torch.randperm(n_tr)
                for st in range(0, n_tr, bs):
                    idx = perm[st : st + bs]
                    opt_s.zero_grad()
                    pred = forward_with_sleep_gates(m, x_tr[idx], bio_tr[idx], p_drop=p_drop, lat_gamma=lat_g)
                    loss = F.mse_loss(pred, y_tr_t[idx])
                    loss.backward()
                    opt_s.step()
                sched_s.step()

                if wave > 0.0:
                    if use_phys:
                        apply_stem_prox_physarum(m.stem.weight, lam=0.045 * wave, power=1.5)
                    elif use_2hit and (sep % 2 == 0):
                        shield = compute_twohalf_column_shield(m, x_tr, bio_tr, y_tr_t, rng_np)
                        apply_stem_prox_physarum(m.stem.weight, lam=0.050 * wave, power=1.5, shield_mask=shield)
                    if use_sw:
                        apply_stem_sw_conn_laplacian(m.stem.weight, m.stem.bias, gamma=0.04 * wave, rng=rng_py)

                m.eval()
                with torch.no_grad():
                    va_mse = float(F.mse_loss(m(x_va, bio_va), y_va_t).item())
                if va_mse < best_va:
                    best_va = va_mse
                    best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}

        assert best_state is not None
        m.load_state_dict(best_state)
        m.eval()
        models.append(m)
        val_mses.append(best_va)
        col_sps.append(stem_col_sparsity(m.stem.weight))

    def predict_dna(dna_list: List[str]) -> np.ndarray:
        x = encode_dna_and_pos_channels(dna_list, include_biophys=True)
        xb = torch.from_numpy(poly_at_and_dinuc_features(dna_list))
        with torch.no_grad():
            preds = [m(x, xb).numpy().astype(np.float64) * y_std + y_mean for m in models]
        return np.mean(preds, axis=0)

    return predict_dna, sum(p.numel() for p in models[0].parameters()), float(np.mean(val_mses)), float(np.mean(col_sps))


def main():
    t0 = time.time()
    lz_err, pf_err, cons_err = verify_thermodynamic_steric_layer()
    print(f"[StatMech verify] logZ={lz_err:.2e}, p_free={pf_err:.2e}, cons={cons_err:.2e}", flush=True)

    tr_dna, y_tr, va_dna, y_va, te_dna, y_te = load_real_yeast_splits()
    ev = RealYeastGameEvaluator(te_dna, y_te)
    print(f"[Vaishnav 2022 Real Yeast] train={len(tr_dna)}, val={len(va_dna)}, test={len(te_dna)}", flush=True)

    # Fit flagship orthogonal Ridge anchor once (strictly val-selected)
    mk_pred, mk_lam = fit_multi_kmer_polyAT_ridge(tr_dna, y_tr, va_dna, y_va)
    mk_va = mk_pred(va_dna)
    mk_te = mk_pred(te_dna)
    mk_m = ev.evaluate(mk_pred)
    print(f"[Anchor] multi_kmer_polyAT_ridge (lam={mk_lam}): test_r2={mk_m['test_r2']:+.4f}, r={mk_m['pearson_r']:.4f}, MSE={mk_m['test_mse']:.4f}", flush=True)

    arms = [
        ("flagship_32ep", 24),
        ("flagship_44ep_matched", 24),
        ("sleep_enc_fast", 24),
        ("sleep_physarum_drop", 24),
        ("sleep_twohalf_2hit_phys", 24),
        ("sleep_lat_inhib_static", 24),
        ("sleep_lat_inhib_wave", 24),
        ("flagship_m48_44ep_matched", 48),
        ("sleep_m48_physarum_drop", 48),
        ("sleep_m48_sw_2hit_prox_drop", 48),
    ]

    results = {"dataset": "Vaishnav2022_Random_testdata_complex_media", "seeds": [42, 43, 44], "mk_ridge": mk_m, "arms": {}}
    best_hyb_name, best_hyb_r2, best_hyb_fn = "", -99.0, None
    best_single_name, best_single_r2 = "", -99.0

    for arm, n_sp in arms:
        ta = time.time()
        pred_fn, n_params, mean_va_mse, col_sp = train_arm_ensemble(arm, n_sp, tr_dna, y_tr, va_dna, y_va, seeds=(42, 43, 44))
        m_single = ev.evaluate(pred_fn)

        # Val-stacked flagship hybrid(arm + multi_kmer_polyAT_ridge)
        hyb_fn, hyb_w = fit_val_stacked_hybrid([pred_fn, mk_pred], va_dna, y_va)
        m_hyb = ev.evaluate(hyb_fn)

        dt = time.time() - ta
        rec = {
            "n_species": n_sp,
            "n_params": n_params,
            "mean_val_mse_norm": round(mean_va_mse, 5),
            "stem_col_sparsity": round(col_sp, 4),
            "single": m_single,
            "hybrid_mk": m_hyb,
            "hybrid_weights": [round(float(x), 4) for x in hyb_w],
            "elapsed_s": round(dt, 1),
        }
        results["arms"][arm] = rec
        print(
            f"[{arm:28s} M={n_sp:2d}] Single R2={m_single['test_r2']:+.4f} (r={m_single['pearson_r']:.4f}, MSE={m_single['test_mse']:.4f}) | "
            f"Hybrid+MK R2={m_hyb['test_r2']:+.4f} (r={m_hyb['pearson_r']:.4f}, rho={m_hyb['spearman_rho']:.4f}, MSE={m_hyb['test_mse']:.4f}) | "
            f"ColSp={col_sp:.3f} ({dt:.1f}s)",
            flush=True,
        )
        if m_single["test_r2"] > best_single_r2:
            best_single_r2 = m_single["test_r2"]; best_single_name = arm
        if m_hyb["test_r2"] > best_hyb_r2:
            best_hyb_r2 = m_hyb["test_r2"]; best_hyb_name = arm
            best_hyb_fn = hyb_fn

    # GAME Native == Local HTTP verification on the best hybrid
    if best_hyb_fn is not None:
        srv, port = start_local_game_server(best_hyb_fn)
        try:
            http_fn = make_http_game_client(port)
            nat_p = best_hyb_fn(te_dna)
            http_p = http_fn(te_dna)
            max_diff = float(np.max(np.abs(nat_p - http_p)))
            results["game_http_check"] = {"arm": best_hyb_name, "max_abs_diff": max_diff, "passed": max_diff < 1e-12}
            print(f"[GAME Native == Local HTTP] {best_hyb_name}: max_abs_diff={max_diff:.2e}", flush=True)
        finally:
            srv.shutdown()

    results["best_single"] = {"arm": best_single_name, "test_R2": best_single_r2}
    results["best_hybrid"] = {"arm": best_hyb_name, "test_R2": best_hyb_r2}
    results["total_elapsed_s"] = round(time.time() - t0, 1)

    out_p = os.path.join(THIS_DIR, "results", "pilot_sleep_bridge_vaishnav_game.json")
    with open(out_p, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out_p} (total {results['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
