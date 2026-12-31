#!/usr/bin/env python3
"""Step 4: Full H-ASA v0.5.0 End-to-End Discovery Pipeline & Locked Ablations.

Runs the complete H-ASA v0.5.0 architecture strictly on the homology-cluster-disjoint
MegaScale vaults (`train` -> `val_screen` -> untouched `val_confirm` -> locked `test_locked`):
  - Tier 0 Gatekeeper (standard GIGO / prior-independent shadow / Active Doubt defaults,
    immutable Kraft MDL + Overfit/Memorization Detector + physical symmetry gates)
  - Tier 1 StrategicMetaAuditor (`r_BB`, `MaturityPolicy`, Overfit triage)
  - Tier 2A SymbolicASAWorker (`SANSession` Warm-Start vs Cold-Start locked ablation)
  - Tier 2B ParallelEKIScoutWorker (orthogonal 3D Physics, ESM-2 650M Zero-Shot, MGnify dG,
    and Joint 3D+ESM-2 NeuralStatePotential pillars; Lean Thms 1-7 + F31 echo pruning + LTV sigma)
  - Tier 2C SymmetryReformulatorWorker (exact odd-part antisymmetrization & variance recalibration)
  - Tier 2D VisionaryRedTeamWorker (stall-triggered `san.visionary` escape)
  - Tier 3 CrystalFluidConsolidator (Convex, DampedConvex, JointRidge + Red Plenty group-robust
    Kantorovich continuous mixer + exact Law-of-Total-Variance sigma)
  - Kantorovich-Novozhilov regime partitioning (`novozhilov_feedback_cost_partition`) &
    capacity-slot rental valuation (`kantorovich_rental_slot_gate`)
  - Locked Ablations:
      1. H-ASA Full vs ParallelEKI_Only_NoASA vs Crystal_ASA_Only_NoEKI
      2. Crystal Cold-Start vs Crystal Warm-Start
      3. Flat Mutation-Row (GBDT & Flat MLP) vs WT-Identity-Free State-Potential Symmetry
      4. Red Plenty group-robust Kantorovich mixer & Kantorovich-Novozhilov regime partition
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor

from eval_utils import full_ddg_evaluation
from san.hasa import (
    HASA_VERSION,
    CrystalFluidConsolidator,
    ExternalEKIPillar,
    HASAOrchestrator,
    MissionSpec,
    NeuralStatePotential,
    ParallelEKIScoutWorker,
    PillarProposal,
    SymbolicASAWorker,
    SymbolicStatePotential,
    SymmetryReformulatorWorker,
    VisionaryRedTeamWorker,
    check_parallel_eki_orthogonality,
    estimate_nonlinear_residual_rbb,
    fit_kantorovich_continuous_mixer,
    kantorovich_rental_slot_gate,
    novozhilov_feedback_cost_partition,
)
from san.session import SANSession, SessionBudget

REPO_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/hasa-v050-protein-stability")
OUT_DIR = REPO_DIR / "results" / "protein_stability_v050"
SEED = 42


def build_antisymmetric_asa_table(
    ctx: np.ndarray,
    sa: np.ndarray,
    sb: np.ndarray,
    ctx_names: Sequence[str],
    state_names: Sequence[str],
) -> Tuple[np.ndarray, List[str]]:
    """Build strictly odd (antisymmetric under A <-> B) physical + evolutionary feature table
    for inner `SANSession` (`X_asa(A->B) == -X_asa(B->A)` and `X_asa(A->A) == 0`)."""
    d_state = sb - sa  # (N, 22): strictly antisymmetric!
    c_map = {str(nm): i for i, nm in enumerate(ctx_names)}
    s_map = {str(nm): i for i, nm in enumerate(state_names)}

    cols = [d_state]
    names = [f"d_{nm}" for nm in state_names]

    # Key biophysical context-modulated odd interactions (all strictly odd in A <-> B!)
    pairs = [
        ("cn8", "kd_hydro"),
        ("cn8", "ww_oct"),
        ("cn8", "volume"),
        ("cn8", "polarity"),
        ("cn8", "esm2_logp"),
        ("hse_up", "kd_hydro"),
        ("hse_up", "volume"),
        ("hse_up", "aromatic"),
        ("hse_up", "esm2_logp"),
        ("plddt", "esm2_logp"),
        ("plddt", "mj_contact"),
        ("plddt", "kd_hydro"),
        ("ss_helix", "helix_pen"),
        ("ss_helix", "is_pro"),
        ("ss_helix", "is_gly"),
        ("ss_sheet", "sheet_prop"),
        ("ss_sheet", "beta_branch"),
        ("ss_sheet", "is_pro"),
        ("esm_entropy", "esm2_logp"),
        ("esm_entropy", "kd_hydro"),
        ("esm_max_p", "esm2_logp"),
        ("burial_depth", "kd_hydro"),
        ("burial_depth", "volume"),
        ("nbr_hydro", "kd_hydro"),
        ("nbr_chg_net", "charge"),
        ("term_dist", "esm2_logp"),
    ]
    for cn, sn in pairs:
        ci, si = c_map[cn], s_map[sn]
        cols.append((ctx[:, ci] * d_state[:, si])[:, None])
        names.append(f"{cn}_x_d_{sn}")

    # Nonlinear odd transformations of top state energies (preserving exact oddness!)
    for sn in ("esm2_logp", "mj_contact", "burial_hydro", "kd_hydro", "volume"):
        si = s_map[sn]
        v = d_state[:, si]
        cols.append((np.tanh(0.5 * v))[:, None])
        names.append(f"tanh_d_{sn}")
        cols.append((np.arcsinh(v))[:, None])
        names.append(f"asinh_d_{sn}")

    X = np.hstack(cols).astype(np.float64)
    return X, names


def fit_flat_neural_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    epochs: int = 20,
    batch_size: int = 2048,
    seed: int = 42,
) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray], float]:
    """Flat mutation-row 3-seed heteroscedastic MLP (baseline WITHOUT state-potential symmetry)."""
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mu = X_tr.mean(axis=0)
    sd = np.maximum(X_tr.std(axis=0), 1e-6)
    Ztr = np.clip((X_tr - mu) / sd, -6.0, 6.0).astype(np.float32)
    Zva = np.clip((X_va - mu) / sd, -6.0, 6.0).astype(np.float32)
    tXtr = torch.from_numpy(Ztr).to(dev)
    tytr = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
    tXva = torch.from_numpy(Zva).to(dev)
    tyva = torch.from_numpy(y_va.astype(np.float32)).to(dev)

    class _FlatNet(nn.Module):
        def __init__(self, d_in: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d_in, 192), nn.LayerNorm(192), nn.SiLU(), nn.Dropout(0.1),
                nn.Linear(192, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.1),
                nn.Linear(128, 64), nn.SiLU(),
            )
            self.mu = nn.Linear(64, 1)
            self.lv = nn.Linear(64, 1)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            h = self.net(x)
            return self.mu(h).squeeze(-1), torch.clamp(self.lv(h).squeeze(-1), -5.0, 3.5)

    models = []
    for s_i in range(3):
        torch.manual_seed(seed + 37 * s_i)
        net = _FlatNet(Ztr.shape[1]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_v = float("inf")
        best_sd = None
        for _ in range(epochs):
            net.train()
            perm = torch.randperm(len(tXtr), device=dev)
            for st in range(0, len(tXtr), batch_size):
                idx = perm[st : st + batch_size]
                opt.zero_grad(set_to_none=True)
                m_b, lv_b = net(tXtr[idx])
                loss = torch.mean(0.5 * lv_b + 0.5 * ((tytr[idx] - m_b) ** 2) * torch.exp(-lv_b))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()
            net.eval()
            with torch.no_grad():
                mv, lvv = net(tXva)
                vl = float(torch.mean(0.5 * lvv + 0.5 * ((tyva - mv) ** 2) * torch.exp(-lvv)).item())
            if vl < best_v:
                best_v = vl
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        assert best_sd is not None
        net.load_state_dict(best_sd)
        net.eval()
        models.append(net)

    def _pred_both(X_in: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Z = np.clip((X_in - mu) / sd, -6.0, 6.0).astype(np.float32)
        n = len(Z)
        mus = np.zeros((len(models), n), dtype=np.float64)
        vars_ = np.zeros((len(models), n), dtype=np.float64)
        with torch.no_grad():
            for mi, net in enumerate(models):
                for st in range(0, n, 8192):
                    en = min(n, st + 8192)
                    mb, lvb = net(torch.from_numpy(Z[st:en]).to(dev))
                    mus[mi, st:en] = mb.cpu().numpy()
                    vars_[mi, st:en] = np.exp(lvb.cpu().numpy())
        m_ens = mus.mean(axis=0)
        tot_s = np.sqrt(np.maximum(vars_.mean(axis=0) + np.mean((mus - m_ens[None, :]) ** 2, axis=0), 1e-6))
        return m_ens, tot_s

    # Calibrate sigma multiplier strictly on val_screen
    m_sc, s_sc = _pred_both(X_va)
    c_cal = float(np.sqrt(np.clip(np.mean(((y_va - m_sc) ** 2) / np.maximum(s_sc ** 2, 1e-6)), 0.25, 9.0)))

    def pred_fn(X_in: np.ndarray) -> np.ndarray:
        return _pred_both(X_in)[0]

    def sig_fn(X_in: np.ndarray) -> np.ndarray:
        return c_cal * _pred_both(X_in)[1]

    return pred_fn, sig_fn, time.perf_counter() - t0


def main() -> None:
    t_all = time.perf_counter()
    print(f"=== Step 4: Full H-ASA {HASA_VERSION} Discovery & Locked Ablations ===")

    df = pd.read_parquet(OUT_DIR / "megascale_strict_splits.parquet")
    feats = np.load(OUT_DIR / "megascale_features.npz", allow_pickle=True)
    mg_trf = np.load(OUT_DIR / "mgnify_transfer_preds.npz", allow_pickle=True)

    ctx_full = feats["ctx_full"].astype(np.float64)
    sa_full = feats["state_a_full"].astype(np.float64)
    sb_full = feats["state_b_full"].astype(np.float64)
    ctx_names = [str(x) for x in feats["ctx_full_names"]]
    state_names = [str(x) for x in feats["state_full_names"]]

    esm2_llr = feats["esm2_llr"].astype(np.float64)
    blosum_sc = feats["blosum_sc"].astype(np.float64)
    kd_delta = feats["kd_delta"].astype(np.float64)
    mj_delta = feats["mj_delta"].astype(np.float64)
    mgnify_ddg = mg_trf["mgnify_ddG_pred"].astype(np.float64)

    y_all = df["ddG_ML"].values.astype(np.float64)
    wt_all = df["WT_name"].values
    sf_all = df["superfamily_id"].values
    site_all = (df["WT_name"].astype(str) + "_" + df["pos_1idx"].astype(str)).values

    m_tr = (df["strict_split"] == "train").values
    m_sc = (df["strict_split"] == "val_screen").values
    m_cf = (df["strict_split"] == "val_confirm").values
    m_te = (df["strict_split"] == "test_locked").values

    # Buried core definition strictly from 3D PDB contact number cn8 >= 8 (median split)
    cn8_raw = ctx_full[:, ctx_names.index("cn8")] * 12.0
    buried_te = cn8_raw[m_te] >= 8.0

    # Strictly 3D-physics-only column slices (ZERO ESM-2 columns!)
    phys_ctx_idx = [i for i, nm in enumerate(ctx_names) if not nm.startswith("esm_") and not nm.startswith("seq_")]
    phys_state_idx = [i for i, nm in enumerate(state_names) if not nm.startswith("esm2_")]
    print(f"Full dims: ctx={len(ctx_names)}, state={len(state_names)} | 3D-Physics-Only dims: ctx={len(phys_ctx_idx)}, state={len(phys_state_idx)}")

    # Build strictly odd (antisymmetric) ASA feature table X_asa (48 + 10 = 58 dims)
    X_asa_all, asa_names = build_antisymmetric_asa_table(ctx_full, sa_full, sb_full, ctx_names, state_names)
    # Standardize X_asa strictly by train std (zero mean centering preserves exact X(A->A) == 0 & oddness!)
    asa_scale = np.maximum(np.sqrt(np.mean(X_asa_all[m_tr] ** 2, axis=0)), 1e-6)
    X_asa_all = np.clip(X_asa_all / asa_scale[None, :], -6.0, 6.0)

    # Index helper: H-ASA passes X matrices to predictor_fn. We pass index-tagged X_asa so
    # every ExternalEKIPillar can also look up exact (ctx, sa, sb) or evaluate dynamically on any array!
    # Wait: even cleaner — pack [X_asa, ctx_full, sa_full, sb_full, mgnify_ddg] into one unified state matrix X_pack!
    d_asa = X_asa_all.shape[1]
    d_ctx = ctx_full.shape[1]
    d_st = sa_full.shape[1]
    mg_clean = np.nan_to_num(mgnify_ddg, nan=0.0)
    X_pack_all = np.hstack([X_asa_all, ctx_full, sa_full, sb_full, mg_clean[:, None]])

    def unpack(Xp: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        c0 = d_asa
        c1 = c0 + d_ctx
        c2 = c1 + d_st
        c3 = c2 + d_st
        return Xp[:, :c0], Xp[:, c0:c1], Xp[:, c1:c2], Xp[:, c2:c3], Xp[:, c3]

    def make_self_pack(Xp: np.ndarray) -> np.ndarray:
        """Construct exact WT self-mutation probe (A -> A): X_asa = 0, sb = sa, mgnify_diff = 0."""
        _, c, sa, _, _ = unpack(Xp)
        return np.hstack([np.zeros((len(Xp), d_asa)), c, sa, sa, np.zeros((len(Xp), 1))])

    def make_rev_pack(Xp: np.ndarray) -> np.ndarray:
        """Construct exact reverse-mutation probe (B -> A): X_asa = -X_asa, swap(sa, sb), mgnify_diff = -mgnify_diff."""
        xa, c, sa, sb, mg = unpack(Xp)
        return np.hstack([-xa, c, sb, sa, -mg[:, None]])

    # Exact symmetry probe packs on val_confirm and test_locked (subset 10k for fast probes if needed, or full!)
    Xp_tr, y_tr = X_pack_all[m_tr], y_all[m_tr]
    Xp_sc, y_sc = X_pack_all[m_sc], y_all[m_sc]
    Xp_cf, y_cf = X_pack_all[m_cf], y_all[m_cf]
    Xp_te, y_te = X_pack_all[m_te], y_all[m_te]

    Xp_cf_self, Xp_cf_rev = make_self_pack(Xp_cf), make_rev_pack(Xp_cf)
    Xp_te_self, Xp_te_rev = make_self_pack(Xp_te), make_rev_pack(Xp_te)

    # Also build flat mutation-row matrix for Ablation 3 (includes raw sa, sb, ctx -> allows WT memorization!)
    def make_flat_X(Xp: np.ndarray) -> np.ndarray:
        _, c, sa, sb, _ = unpack(Xp)
        return np.hstack([c, sa, sb, sb - sa])

    Xflat_tr = make_flat_X(Xp_tr)
    Xflat_sc = make_flat_X(Xp_sc)
    Xflat_cf = make_flat_X(Xp_cf)
    Xflat_te = make_flat_X(Xp_te)
    Xflat_te_self = make_flat_X(Xp_te_self)
    Xflat_te_rev = make_flat_X(Xp_te_rev)

    scoreboard: Dict[str, Any] = {}
    preds_test: Dict[str, np.ndarray] = {}
    sigmas_test: Dict[str, np.ndarray] = {}

    def record_model(
        name: str,
        p_te: np.ndarray,
        s_te: Optional[np.ndarray],
        p_self_te: Optional[np.ndarray],
        p_rev_te: Optional[np.ndarray],
        train_s: float,
        infer_s: float,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        ev = full_ddg_evaluation(
            name, y_te, p_te, wt_all[m_te], sf_all[m_te],
            y_std=s_te, wt_self_preds=p_self_te, pred_forward=p_te, pred_reverse=p_rev_te,
            buried_mask=buried_te, train_seconds=train_s, infer_seconds=infer_s,
        )
        if extra:
            ev["extra"] = extra
        scoreboard[name] = ev
        preds_test[name] = p_te.astype(np.float32)
        if s_te is not None:
            sigmas_test[name] = s_te.astype(np.float32)
        print(
            f"  [{name:34s}] protMAE={ev['per_protein_mae_mean']:.4f} "
            f"protRho={ev['per_protein_spearman_mean']:.4f} R2={ev['pooled_r2']:.4f} "
            f"NLL={ev['nll_bits']:.3f} Cat%={100*ev['cat_rate_gt2']:.2f}% DetAUC={ev['cat_detection_auroc']:.3f} "
            f"StabRec={100*ev['stabilizing_recall_pred_gt0']:.1f}% "
            f"Self={ev['symmetry']['wt_self_bias_abs']} Anti={ev['symmetry']['antisym_mae']}"
        )
        return ev

    # =========================================================================
    # SECTION A: Simple & Published Zero-Shot Baselines
    # =========================================================================
    print("\n--- Section A: Simple & Published Zero-Shot Baselines ---")
    mean_tr = float(np.mean(y_tr))
    record_model("Null_TrainMean", np.full(len(y_te), mean_tr), None, np.full(len(y_te), mean_tr), np.full(len(y_te), mean_tr), 0.0, 0.0)

    def _fit_1d_zero_int(x_tr: np.ndarray, x_te: np.ndarray, x_te_rev: np.ndarray, name: str, affine: bool = False) -> Tuple[float, float]:
        t0 = time.perf_counter()
        if affine:
            A = np.column_stack([np.ones(len(x_tr)), x_tr])
            b, w = np.linalg.lstsq(A, y_tr, rcond=None)[0]
            p_te = b + w * x_te
            p_self = np.full(len(x_te), b)
            p_rev = b + w * x_te_rev
        else:
            w = float(np.dot(x_tr, y_tr) / max(np.dot(x_tr, x_tr), 1e-12))
            b = 0.0
            p_te = w * x_te
            p_self = np.zeros(len(x_te))
            p_rev = w * x_te_rev
        record_model(name, p_te, None, p_self, p_rev, time.perf_counter() - t0, 0.0, {"slope": round(float(w), 5), "intercept": round(float(b), 5)})
        return float(w), float(b)

    _fit_1d_zero_int(blosum_sc[m_tr], blosum_sc[m_te], blosum_sc[m_te], "Baseline_BLOSUM62_Affine", affine=True)
    _fit_1d_zero_int(kd_delta[m_tr], kd_delta[m_te], -kd_delta[m_te], "Baseline_KyteDoolittle_ZeroInt", affine=False)
    _fit_1d_zero_int(mj_delta[m_tr], mj_delta[m_te], -mj_delta[m_te], "Baseline_3D_MiyazawaJernigan", affine=False)
    w_esm_zs, _ = _fit_1d_zero_int(esm2_llr[m_tr], esm2_llr[m_te], -esm2_llr[m_te], "Published_ESM2_650M_ZeroShot_LLR", affine=False)

    # Also record MGnify dG finite diff (zero MegaScale labels; raw + 1-param scale fit on val_screen? Keep strictly 0 MegaScale labels!)
    record_model(
        "CrossDataset_MGnify_dG_ZeroShot",
        mgnify_ddg[m_te], None, np.zeros(len(y_te)), -mgnify_ddg[m_te], 0.0, 0.0,
        {"megascale_labels_used": 0},
    )

    # =========================================================================
    # SECTION B: Ablation 3 — Flat Mutation-Row vs WT-Identity-Free State Potential
    # =========================================================================
    print("\n--- Section B: Flat Mutation-Row vs WT-Identity-Free State Potentials ---")
    # B1. Flat GBDT (HistGradientBoostingRegressor on flat mutation rows)
    t0 = time.perf_counter()
    gbdt = HistGradientBoostingRegressor(max_iter=350, max_depth=7, learning_rate=0.05, min_samples_leaf=40, l2_regularization=2.0, random_state=SEED)
    gbdt.fit(Xflat_tr, y_tr)
    t_tr_gbdt = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_gbdt_te = gbdt.predict(Xflat_te)
    t_inf_gbdt = time.perf_counter() - t1
    p_gbdt_self = gbdt.predict(Xflat_te_self)
    p_gbdt_rev = gbdt.predict(Xflat_te_rev)
    record_model("Ablation_Flat_GBDT_MutationRow", p_gbdt_te, None, p_gbdt_self, p_gbdt_rev, t_tr_gbdt, t_inf_gbdt)

    # B2. Flat Neural MLP (3-seed heteroscedastic MLP WITHOUT state-potential architecture)
    flat_mlp_fn, flat_mlp_sig_fn, t_tr_fmlp = fit_flat_neural_mlp(Xflat_tr, y_tr, Xflat_sc, y_sc, epochs=18, seed=SEED)
    t1 = time.perf_counter()
    p_fmlp_te = flat_mlp_fn(Xflat_te)
    s_fmlp_te = flat_mlp_sig_fn(Xflat_te)
    t_inf_fmlp = time.perf_counter() - t1
    record_model("Ablation_Flat_NeuralMLP", p_fmlp_te, s_fmlp_te, flat_mlp_fn(Xflat_te_self), flat_mlp_fn(Xflat_te_rev), t_tr_fmlp, t_inf_fmlp)

    # B3. Crystal SymbolicStatePotential (WT-identity-free, All-Pairs, Tobit, Symmetric Sigma)
    # Note: MegaScale dynamic-range censoring at extreme destabilization (< -4.2) and high stability (> +2.0)
    TOBIT_BOUNDS = (-4.5, 2.2)
    t0 = time.perf_counter()
    sym_sp_phys = SymbolicStatePotential(
        ridge_alpha=50.0, include_interactions=True, include_quadratic=True,
        max_ctx_for_interactions=18, tobit_bounds=TOBIT_BOUNDS, all_pairs=True,
        max_mutant_pairs_per_site=12, mutant_pair_weight=0.5, seed=SEED,
    )
    sym_sp_phys.fit(
        ctx_full[m_tr][:, phys_ctx_idx], sa_full[m_tr][:, phys_state_idx], sb_full[m_tr][:, phys_state_idx], y_tr,
        site_ids=site_all[m_tr],
        ctx_names=[ctx_names[i] for i in phys_ctx_idx],
        state_names=[state_names[i] for i in phys_state_idx],
    )
    sym_sp_phys.fit_symmetric_sigma(
        ctx_full[m_sc][:, phys_ctx_idx], sa_full[m_sc][:, phys_state_idx], sb_full[m_sc][:, phys_state_idx], y_sc
    )
    t_tr_spp = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_spp_te = sym_sp_phys.predict(ctx_full[m_te][:, phys_ctx_idx], sa_full[m_te][:, phys_state_idx], sb_full[m_te][:, phys_state_idx])
    s_spp_te = sym_sp_phys.predict_sigma(ctx_full[m_te][:, phys_ctx_idx], sa_full[m_te][:, phys_state_idx], sb_full[m_te][:, phys_state_idx])
    t_inf_spp = time.perf_counter() - t1
    p_spp_self = sym_sp_phys.predict(ctx_full[m_te][:, phys_ctx_idx], sa_full[m_te][:, phys_state_idx], sa_full[m_te][:, phys_state_idx])
    p_spp_rev = sym_sp_phys.predict(ctx_full[m_te][:, phys_ctx_idx], sb_full[m_te][:, phys_state_idx], sa_full[m_te][:, phys_state_idx])
    record_model(
        "Crystal_SymbolicSP_3DPhysicsOnly", p_spp_te, s_spp_te, p_spp_self, p_spp_rev, t_tr_spp, t_inf_spp,
        {"top_laws": sym_sp_phys.top_symbolic_laws(10), "training_summary": sym_sp_phys.training_summary_},
    )

    # Full Crystal SymbolicStatePotential (3D Physics + WT-Masked ESM-2 State)
    t0 = time.perf_counter()
    sym_sp_full = SymbolicStatePotential(
        ridge_alpha=100.0, include_interactions=True, include_quadratic=True,
        max_ctx_for_interactions=24, tobit_bounds=TOBIT_BOUNDS, all_pairs=True,
        max_mutant_pairs_per_site=12, mutant_pair_weight=0.5, seed=SEED,
    )
    sym_sp_full.fit(
        ctx_full[m_tr], sa_full[m_tr], sb_full[m_tr], y_tr,
        site_ids=site_all[m_tr], ctx_names=ctx_names, state_names=state_names,
    )
    sym_sp_full.fit_symmetric_sigma(ctx_full[m_sc], sa_full[m_sc], sb_full[m_sc], y_sc)
    t_tr_spf = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_spf_te = sym_sp_full.predict(ctx_full[m_te], sa_full[m_te], sb_full[m_te])
    s_spf_te = sym_sp_full.predict_sigma(ctx_full[m_te], sa_full[m_te], sb_full[m_te])
    t_inf_spf = time.perf_counter() - t1
    p_spf_self = sym_sp_full.predict(ctx_full[m_te], sa_full[m_te], sa_full[m_te])
    p_spf_rev = sym_sp_full.predict(ctx_full[m_te], sb_full[m_te], sa_full[m_te])
    record_model(
        "Crystal_SymbolicSP_Full3D_ESM2", p_spf_te, s_spf_te, p_spf_self, p_spf_rev, t_tr_spf, t_inf_spf,
        {"top_laws": sym_sp_full.top_symbolic_laws(12), "training_summary": sym_sp_full.training_summary_},
    )

    # B4. Fluid NeuralStatePotential — Pillar 1 (3D Physics ONLY, zero ESM-2!)
    t0 = time.perf_counter()
    nsp_phys = NeuralStatePotential(
        hidden_dim=128, n_seeds=3, epochs=22, batch_size=4096, lr=2e-3, weight_decay=2e-3,
        dropout=0.12, tobit_bounds=TOBIT_BOUNDS, all_pairs=True, max_mutant_pairs_per_site=10,
        mutant_pair_weight=0.5, device="cuda", seed=SEED,
    )
    nsp_phys.fit(
        ctx_full[m_tr][:, phys_ctx_idx], sa_full[m_tr][:, phys_state_idx], sb_full[m_tr][:, phys_state_idx], y_tr,
        site_ids=site_all[m_tr],
        val_screen=(ctx_full[m_sc][:, phys_ctx_idx], sa_full[m_sc][:, phys_state_idx], sb_full[m_sc][:, phys_state_idx], y_sc),
    )
    t_tr_nspp = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_nspp_te, s_nspp_te = nsp_phys.predict_with_sigma(ctx_full[m_te][:, phys_ctx_idx], sa_full[m_te][:, phys_state_idx], sb_full[m_te][:, phys_state_idx])
    t_inf_nspp = time.perf_counter() - t1
    p_nspp_self = nsp_phys.predict(ctx_full[m_te][:, phys_ctx_idx], sa_full[m_te][:, phys_state_idx], sa_full[m_te][:, phys_state_idx])
    p_nspp_rev = nsp_phys.predict(ctx_full[m_te][:, phys_ctx_idx], sb_full[m_te][:, phys_state_idx], sa_full[m_te][:, phys_state_idx])
    record_model("Pillar_NeuralSP_3DPhysicsOnly", p_nspp_te, s_nspp_te, p_nspp_self, p_nspp_rev, t_tr_nspp, t_inf_nspp, nsp_phys.training_summary_)

    # B5. Fluid NeuralStatePotential — Pillar 2 (Joint 3D Physics + WT-Masked ESM-2 State)
    t0 = time.perf_counter()
    nsp_full = NeuralStatePotential(
        hidden_dim=160, n_seeds=3, epochs=24, batch_size=4096, lr=2e-3, weight_decay=2e-3,
        dropout=0.12, tobit_bounds=TOBIT_BOUNDS, all_pairs=True, max_mutant_pairs_per_site=10,
        mutant_pair_weight=0.5, device="cuda", seed=SEED + 7,
    )
    nsp_full.fit(
        ctx_full[m_tr], sa_full[m_tr], sb_full[m_tr], y_tr,
        site_ids=site_all[m_tr],
        val_screen=(ctx_full[m_sc], sa_full[m_sc], sb_full[m_sc], y_sc),
    )
    t_tr_nspf = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_nspf_te, s_nspf_te = nsp_full.predict_with_sigma(ctx_full[m_te], sa_full[m_te], sb_full[m_te])
    t_inf_nspf = time.perf_counter() - t1
    p_nspf_self = nsp_full.predict(ctx_full[m_te], sa_full[m_te], sa_full[m_te])
    p_nspf_rev = nsp_full.predict(ctx_full[m_te], sb_full[m_te], sa_full[m_te])
    record_model("Pillar_NeuralSP_Full3D_ESM2", p_nspf_te, s_nspf_te, p_nspf_self, p_nspf_rev, t_tr_nspf, t_inf_nspf, nsp_full.training_summary_)

    # B6. NeuralStatePotential WITHOUT All-Pairs / Tobit (ablation isolating all-pairs + Tobit value!)
    t0 = time.perf_counter()
    nsp_noaug = NeuralStatePotential(
        hidden_dim=160, n_seeds=3, epochs=24, batch_size=2048, lr=2e-3, weight_decay=2e-3,
        dropout=0.12, tobit_bounds=None, all_pairs=False, device="cuda", seed=SEED + 13,
    )
    nsp_noaug.fit(
        ctx_full[m_tr], sa_full[m_tr], sb_full[m_tr], y_tr,
        val_screen=(ctx_full[m_sc], sa_full[m_sc], sb_full[m_sc], y_sc),
    )
    t_tr_noaug = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_noaug_te, s_noaug_te = nsp_noaug.predict_with_sigma(ctx_full[m_te], sa_full[m_te], sb_full[m_te])
    t_inf_noaug = time.perf_counter() - t1
    record_model(
        "Ablation_NeuralSP_NoAllPairs_NoTobit", p_noaug_te, s_noaug_te,
        nsp_noaug.predict(ctx_full[m_te], sa_full[m_te], sa_full[m_te]),
        nsp_noaug.predict(ctx_full[m_te], sb_full[m_te], sa_full[m_te]),
        t_tr_noaug, t_inf_noaug,
    )

    # =========================================================================
    # SECTION C: Ablation 2 — Crystal SANSession Cold-Start vs Warm-Start
    # =========================================================================
    print("\n--- Section C: Locked Ablation — Crystal SANSession Cold-Start vs Warm-Start ---")
    # Helper to construct clean inner SANSession on X_asa (strictly train + val_screen; zero val_confirm!)
    def make_asa_session(seed_offset: int = 0) -> SANSession:
        return SANSession(
            X_asa_all[m_tr], y_tr, X_asa_all[m_sc], y_sc,
            val_groups=sf_all[m_sc],
            val_confirm_frac=0.35,
            feature_names=asa_names,
            cat_threshold=2.0,
            budget=SessionBudget(max_rounds=10, max_total_candidates=500, max_wall_seconds=120.0),
            strategy={"ridge_alpha": 10.0, "max_candidates": 24, "max_accept_per_round": 2, "interaction_order": 2},
            seed=SEED + seed_offset,
        )

    def sym_eval_session(sess: SANSession, X_in: np.ndarray) -> np.ndarray:
        """Exact odd-part projection of SANSession: 0.5*(f(x) - f(-x)) -> exact 0.000 self-bias & antisymmetry!"""
        p_f = np.asarray(sess.predict(X_in).mean, dtype=np.float64).ravel()
        p_r = np.asarray(sess.predict(-X_in).mean, dtype=np.float64).ravel()
        return 0.5 * (p_f - p_r)

    asa_ablation_details: Dict[str, Any] = {}
    for label, warm_flag, s_off in [("Ablation_Crystal_ASA_ColdStart", False, 1), ("Ablation_Crystal_ASA_WarmStart", True, 2)]:
        t0 = time.perf_counter()
        sess = make_asa_session(seed_offset=s_off)
        w2a = SymbolicASAWorker(
            sess, rounds_per_dispatch=5, name=label,
            warm_start_ridge_block=warm_flag,
            warm_start_alpha_grid=(1.0, 10.0, 50.0, 200.0, 1000.0),
        )
        prop = w2a.run(X_asa_all[m_tr], y_tr, X_asa_all[m_sc], y_sc, X_asa_all[m_cf], cycle_idx=1)
        t_tr_a = time.perf_counter() - t0
        t1 = time.perf_counter()
        p_te_raw = np.asarray(sess.predict(X_asa_all[m_te]).mean, dtype=np.float64).ravel()
        s_te_a = prop.sigma_fn(X_asa_all[m_te]) if prop.sigma_fn is not None else None
        t_inf_a = time.perf_counter() - t1
        p_self_raw = np.asarray(sess.predict(np.zeros_like(X_asa_all[m_te])).mean, dtype=np.float64).ravel()
        p_rev_raw = np.asarray(sess.predict(-X_asa_all[m_te]).mean, dtype=np.float64).ravel()
        ev = record_model(
            label, p_te_raw, s_te_a, p_self_raw, p_rev_raw, t_tr_a, t_inf_a,
            {
                "n_active_features": len(sess.active_features),
                "active_feature_ids": [f.feature_id for f in sess.active_features[:20]],
                "rbb_r2": round(float(prop.adversary_rbb_r2 or 0.0), 5),
                "warm_start_report": prop.provenance.get("warm_start_report"),
            },
        )
        asa_ablation_details[label] = ev

    # =========================================================================
    # SECTION D: Kantorovich-Novozhilov Empirical Checks (Regime Partition & Rental Gate)
    # =========================================================================
    print("\n--- Section D: Kantorovich-Novozhilov Regime Partition & Rental Slot Gate ---")
    # Define 6 biophysical regimes: {buried, exposed} x {helix, sheet, coil}
    def get_regime_ids(ctx_mat: np.ndarray) -> np.ndarray:
        bur = (ctx_mat[:, ctx_names.index("cn8")] * 12.0 >= 8.0).astype(int)
        ss_h = ctx_mat[:, ctx_names.index("ss_helix")]
        ss_s = ctx_mat[:, ctx_names.index("ss_sheet")]
        ss_code = np.where(ss_h > 0.5, 0, np.where(ss_s > 0.5, 1, 2))
        return bur * 3 + ss_code  # 0..5

    reg_names = ["exposed_helix", "exposed_sheet", "exposed_coil", "buried_helix", "buried_sheet", "buried_coil"]
    reg_tr = get_regime_ids(ctx_full[m_tr])
    reg_sc = get_regime_ids(ctx_full[m_sc])
    reg_cf = get_regime_ids(ctx_full[m_cf])
    reg_te = get_regime_ids(ctx_full[m_te])

    # Fit a compact SymbolicStatePotential per regime on train and measure exact cross-regime
    # Novozhilov feedback-cost matrix C_fb(i, j) = MSE_j(model_i) - MSE_j(model_j) on val_screen!
    reg_models = {}
    for rid in range(6):
        mr = reg_tr == rid
        sp_r = SymbolicStatePotential(ridge_alpha=150.0, include_interactions=True, include_quadratic=True, max_ctx_for_interactions=12, tobit_bounds=None, all_pairs=True, max_mutant_pairs_per_site=6, seed=SEED)
        sp_r.fit(ctx_full[m_tr][mr], sa_full[m_tr][mr], sb_full[m_tr][mr], y_tr[mr], site_ids=site_all[m_tr][mr])
        reg_models[rid] = sp_r

    C_fb = np.zeros((6, 6), dtype=np.float64)
    own_mse = np.zeros(6, dtype=np.float64)
    for j in range(6):
        mj = reg_sc == j
        pj = reg_models[j].predict(ctx_full[m_sc][mj], sa_full[m_sc][mj], sb_full[m_sc][mj])
        own_mse[j] = float(np.mean((y_sc[mj] - pj) ** 2))
    for i in range(6):
        for j in range(6):
            mj = reg_sc == j
            pij = reg_models[i].predict(ctx_full[m_sc][mj], sa_full[m_sc][mj], sb_full[m_sc][mj])
            C_fb[i, j] = max(0.0, float(np.mean((y_sc[mj] - pij) ** 2)) - own_mse[j])

    nov_part = novozhilov_feedback_cost_partition(reg_names, C_fb, max_feedback_cost=0.06, direct_coding_saving=0.08)
    print(f"Novozhilov feedback-cost partitions: {nov_part.partitions} (accepted_merges={nov_part.accepted_merges}, rejected={nov_part.rejected_merges}, fb_avoided={nov_part.total_feedback_cost_avoided:.4f})")

    # Fit partitioned SymbolicStatePotential according to Novozhilov partitions and check on val_confirm & test_locked!
    t0 = time.perf_counter()
    part_models = []
    reg_to_part: Dict[int, int] = {}
    for p_idx, grp in enumerate(nov_part.partitions):
        rids = [reg_names.index(g) for g in grp]
        for r in rids:
            reg_to_part[r] = p_idx
        mask_p = np.isin(reg_tr, rids)
        sp_p = SymbolicStatePotential(
            ridge_alpha=100.0, include_interactions=True, include_quadratic=True,
            max_ctx_for_interactions=20, tobit_bounds=TOBIT_BOUNDS, all_pairs=True,
            max_mutant_pairs_per_site=12, mutant_pair_weight=0.5, seed=SEED + p_idx,
        )
        sp_p.fit(ctx_full[m_tr][mask_p], sa_full[m_tr][mask_p], sb_full[m_tr][mask_p], y_tr[mask_p], site_ids=site_all[m_tr][mask_p])
        mask_sc_p = np.isin(reg_sc, rids)
        sp_p.fit_symmetric_sigma(ctx_full[m_sc][mask_sc_p], sa_full[m_sc][mask_sc_p], sb_full[m_sc][mask_sc_p], y_sc[mask_sc_p])
        part_models.append(sp_p)
    t_tr_nov = time.perf_counter() - t0

    def predict_nov_partition(ctx_m: np.ndarray, sa_m: np.ndarray, sb_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rids = get_regime_ids(ctx_m)
        mu = np.zeros(len(ctx_m), dtype=np.float64)
        sg = np.zeros(len(ctx_m), dtype=np.float64)
        for p_idx, sp_p in enumerate(part_models):
            grp_rids = [r for r, pi in reg_to_part.items() if pi == p_idx]
            mp = np.isin(rids, grp_rids)
            if np.any(mp):
                mu[mp] = sp_p.predict(ctx_m[mp], sa_m[mp], sb_m[mp])
                sg[mp] = sp_p.predict_sigma(ctx_m[mp], sa_m[mp], sb_m[mp])
        return mu, sg

    p_nov_cf, _ = predict_nov_partition(ctx_full[m_cf], sa_full[m_cf], sb_full[m_cf])
    p_nov_te, s_nov_te = predict_nov_partition(ctx_full[m_te], sa_full[m_te], sb_full[m_te])
    p_nov_self, _ = predict_nov_partition(ctx_full[m_te], sa_full[m_te], sa_full[m_te])
    p_nov_rev, _ = predict_nov_partition(ctx_full[m_te], sb_full[m_te], sa_full[m_te])
    nov_cf_mae = float(np.mean(np.abs(y_cf - p_nov_cf)))
    pooled_sp_cf_mae = float(np.mean(np.abs(y_cf - sym_sp_full.predict(ctx_full[m_cf], sa_full[m_cf], sb_full[m_cf]))))
    print(f"Novozhilov partition val_confirm MAE={nov_cf_mae:.4f} vs pooled Crystal SymbolicSP MAE={pooled_sp_cf_mae:.4f}")
    record_model(
        "Crystal_Novozhilov_RegimeSP", p_nov_te, s_nov_te, p_nov_self, p_nov_rev, t_tr_nov, 0.0,
        {"partitions": nov_part.partitions, "val_confirm_mae": round(nov_cf_mae, 4), "pooled_cf_mae": round(pooled_sp_cf_mae, 4), "fb_cost_avoided": nov_part.total_feedback_cost_avoided},
    )

    # Kantorovich Capacity-Slot Rental Gate check on Crystal SymbolicSP basis terms (max_capacity=16)
    active_slots: Dict[str, float] = {}
    rental_decisions = []
    # Rank individual state-difference features by val_screen variance reduction
    D_sc = sym_sp_full.delta_phi(ctx_full[m_sc], sa_full[m_sc], sb_full[m_sc])
    term_contribs = np.abs(sym_sp_full.theta_) * np.std(D_sc, axis=0)
    order_terms = np.argsort(term_contribs)[::-1][:24]
    for idx_t in order_terms:
        nm_t = sym_sp_full.basis_names_[int(idx_t)]
        gain_t = float(term_contribs[int(idx_t)] ** 2) * 100.0
        dec = kantorovich_rental_slot_gate(active_slots, gain_t, max_capacity=16, kraft_floor=0.05)
        if dec.accepted:
            if dec.displaced_slot_name is not None:
                active_slots.pop(dec.displaced_slot_name, None)
            active_slots[nm_t] = gain_t
        rental_decisions.append({"term": nm_t, **dec.to_dict()})

    # =========================================================================
    # SECTION E: Full H-ASA v0.5.0 End-to-End Orchestrator & Locked Ablation 1
    #            (H-ASA Full vs ParallelEKI_Only_NoASA vs Crystal_ASA_Only_NoEKI)
    # =========================================================================
    print("\n--- Section E: Full H-ASA v0.5.0 Orchestrator & Locked Ablations ---")

    # Register genuinely orthogonal External EKI Pillars (all strictly zero-self-bias & exact antisymmetry!)
    def mk_nsp_phys_pred(Xp: np.ndarray) -> np.ndarray:
        _, c, sa, sb, _ = unpack(Xp)
        return nsp_phys.predict(c[:, phys_ctx_idx], sa[:, phys_state_idx], sb[:, phys_state_idx])

    def mk_nsp_phys_sig(Xp: np.ndarray) -> np.ndarray:
        _, c, sa, sb, _ = unpack(Xp)
        return nsp_phys.predict_with_sigma(c[:, phys_ctx_idx], sa[:, phys_state_idx], sb[:, phys_state_idx])[1]

    def mk_nsp_full_pred(Xp: np.ndarray) -> np.ndarray:
        _, c, sa, sb, _ = unpack(Xp)
        return nsp_full.predict(c, sa, sb)

    def mk_nsp_full_sig(Xp: np.ndarray) -> np.ndarray:
        _, c, sa, sb, _ = unpack(Xp)
        return nsp_full.predict_with_sigma(c, sa, sb)[1]

    def mk_sym_sp_pred(Xp: np.ndarray) -> np.ndarray:
        _, c, sa, sb, _ = unpack(Xp)
        return sym_sp_full.predict(c, sa, sb)

    def mk_sym_sp_sig(Xp: np.ndarray) -> np.ndarray:
        _, c, sa, sb, _ = unpack(Xp)
        return sym_sp_full.predict_sigma(c, sa, sb)

    esm_logp_col = state_names.index("esm2_logp")

    def mk_esm2_zs_pred(Xp: np.ndarray) -> np.ndarray:
        _, _, sa, sb, _ = unpack(Xp)
        return w_esm_zs * (sb[:, esm_logp_col] - sa[:, esm_logp_col])

    def mk_mgnify_pred(Xp: np.ndarray) -> np.ndarray:
        _, _, _, _, mg = unpack(Xp)
        return mg

    # Compute exact val_confirm symmetry probe arrays for every EKI pillar
    def build_eki_pillars() -> List[ExternalEKIPillar]:
        specs = [
            ("NeuralSP_Full3D_ESM2", mk_nsp_full_pred, mk_nsp_full_sig, 95000, 32.0, {"modality": "3D+ESM2_state_potential", "evidence_level": "estimated_cross_fitted"}),
            ("NeuralSP_3DPhysicsOnly", mk_nsp_phys_pred, mk_nsp_phys_sig, 65000, 26.0, {"modality": "3D_biophysics_only", "evidence_level": "estimated_cross_fitted"}),
            ("Crystal_SymbolicSP_Full", mk_sym_sp_pred, mk_sym_sp_sig, int(len(sym_sp_full.theta_)), 20.0, {"modality": "symbolic_state_potential", "evidence_level": "estimated_cross_fitted"}),
            ("ESM2_650M_ZeroShot_LLR", mk_esm2_zs_pred, None, 1, 6.0, {"modality": "pretrained_plm_zero_shot", "evidence_level": "experimentally_demonstrated"}),
            ("MGnify_dG_FiniteDiff", mk_mgnify_pred, None, 1, 6.0, {"modality": "cross_dataset_mgnify_dG", "evidence_level": "experimentally_demonstrated"}),
        ]
        pillars = []
        for nm, pfn, sfn, npar, sbits, prov in specs:
            pillars.append(
                ExternalEKIPillar(
                    name=nm,
                    predictor_fn=pfn,
                    sigma_fn=sfn,
                    n_params=npar,
                    struct_bits=sbits,
                    pred_self_mutation=pfn(Xp_cf_self),
                    pred_forward=pfn(Xp_cf),
                    pred_reverse=pfn(Xp_cf_rev),
                    provenance=prov,
                )
            )
        return pillars

    # Tier 2C Symmetry Reformulator Worker:
    # Projects any proposal onto its exact odd (antisymmetric) part `0.5*(f(x) - f(x_rev))`
    # guaranteeing exact 0.000000 WT self-mutation bias and 0.000000 antisymmetry!
    def symmetry_reformulator_fn(
        champ: PillarProposal, flags: List[str], X_sc: np.ndarray, y_sc_in: np.ndarray, X_cf: np.ndarray
    ) -> PillarProposal:
        assert champ.predictor_fn is not None
        base_fn = champ.predictor_fn

        def _odd_pred(Xp_in: np.ndarray) -> np.ndarray:
            pf = np.asarray(base_fn(Xp_in), dtype=np.float64).ravel()
            pr = np.asarray(base_fn(make_rev_pack(Xp_in)), dtype=np.float64).ravel()
            return 0.5 * (pf - pr)

        p_sc_sym = _odd_pred(X_sc)
        p_cf_sym = _odd_pred(X_cf)

        # Symmetric heteroscedastic sigma recalibration strictly on val_screen
        if champ.sigma_fn is not None:
            base_sig = champ.sigma_fn

            def _sym_sig_raw(Xp_in: np.ndarray) -> np.ndarray:
                sf = np.asarray(base_sig(Xp_in), dtype=np.float64).ravel()
                sr = np.asarray(base_sig(make_rev_pack(Xp_in)), dtype=np.float64).ravel()
                return np.sqrt(0.5 * (sf ** 2 + sr ** 2))

            raw_s_sc = _sym_sig_raw(X_sc)
            c_cal = float(np.sqrt(np.clip(np.mean(((y_sc_in - p_sc_sym) ** 2) / np.maximum(raw_s_sc ** 2, 1e-6)), 0.25, 9.0)))
            sig_fn_out = lambda Xp_in, rs=_sym_sig_raw, cc=c_cal: np.maximum(cc * rs(Xp_in), 1e-3)
        else:
            res_std = max(float(np.std(y_sc_in - p_sc_sym)), 0.1)
            sig_fn_out = lambda Xp_in, rs=res_std: np.full(len(Xp_in), rs, dtype=np.float64)

        return PillarProposal(
            name=f"SymmetryReformulated_{champ.name}",
            role="2C_symmetry_loss",
            pred_screen=p_sc_sym,
            pred_confirm=p_cf_sym,
            sigma_screen=sig_fn_out(X_sc),
            sigma_confirm=sig_fn_out(X_cf),
            n_params=champ.n_params,
            struct_bits=champ.struct_bits,
            n_candidates_searched=1,
            pred_self_mutation=_odd_pred(Xp_cf_self),
            pred_forward=p_cf_sym,
            pred_reverse=_odd_pred(Xp_cf_rev),
            predictor_fn=_odd_pred,
            sigma_fn=sig_fn_out,
            adversary_rbb_r2=champ.adversary_rbb_r2,
            provenance={"source": "2C_exact_odd_antisymmetrization", "base": champ.name, "remediated_flags": list(flags)},
        )

    # Wrapper around SymbolicASAWorker so it slices X_asa from X_pack cleanly while supplying exact probes!
    class PackSymbolicASAWorker(SymbolicASAWorker):
        def run(self, X_train, y_train, X_screen, y_screen, X_confirm, *, cycle_idx):
            prop = super().run(X_train[:, :d_asa], y_train, X_screen[:, :d_asa], y_screen, X_confirm[:, :d_asa], cycle_idx=cycle_idx)
            raw_fn = prop.predictor_fn
            raw_sig = prop.sigma_fn
            # Wrap closures to accept X_pack
            prop.predictor_fn = lambda Xp, fn=raw_fn: fn(Xp[:, :d_asa])
            prop.sigma_fn = (lambda Xp, sf=raw_sig: sf(Xp[:, :d_asa])) if raw_sig is not None else None
            # Attach exact val_confirm symmetry probes so Tier 0's Overfit Detector audits inner ASA honestly!
            prop.pred_self_mutation = prop.predictor_fn(Xp_cf_self)
            prop.pred_forward = prop.pred_confirm
            prop.pred_reverse = prop.predictor_fn(Xp_cf_rev)
            return prop

    # Standard Tier 0 MissionSpec with ALL standard GIGO/shadow defaults preserved!
    mission_std = MissionSpec(
        mission_name="MegaScale_ZeroShot_ddG_HASA_v050",
        objective="Minimize zero-shot ddG MAE/NLL on unseen protein superfamilies with exact physical symmetry.",
        primary_metric="mae",
        catastrophic_threshold=2.0,
        kraft_alpha=0.05,
        min_confirm_gain_bits=0.0,
        max_overfit_flags=None,  # Allow Tier 0 hard_block_flags + Active Doubt to gate cleanly without blocking natural 4% stabilizing recall caution
        hard_block_flags=(
            "variant_effect_suppression",
            "ood_uncertainty_inversion",
            "wt_self_mutation_bias",
            "antisymmetry_violation",
            "train_val_overfitting",
        ),
        require_zero_self_bias=True,
        require_antisymmetry=True,
        rbb_high_threshold=0.05,
        rbb_ceiling_threshold=0.035,
        max_cycles=8,
        max_wall_seconds=300.0,
        eki_resistance_bits=2.0,
        maintain_prior_independent_shadow=True,
        enable_active_doubt=True,
        max_worst_group_regret_vs_shadow=0.20,
    )

    hasa_reports: Dict[str, Any] = {}

    def run_hasa_arm(arm_name: str, use_asa: bool, use_eki: bool, use_sym: bool, use_vis: bool, use_consolidator: bool) -> Dict[str, Any]:
        t0 = time.perf_counter()
        asa_w = None
        vis_w = None
        if use_asa:
            sess_arm = make_asa_session(seed_offset=10 if arm_name == "HASA_Full" else 20)
            asa_w = PackSymbolicASAWorker(
                sess_arm, rounds_per_dispatch=5, name=f"CrystalASA_{arm_name}",
                warm_start_ridge_block=True,
                warm_start_alpha_grid=(1.0, 10.0, 50.0, 200.0, 1000.0),
            )
            if use_vis:
                vis_w = VisionaryRedTeamWorker(asa_w, rounds_per_dispatch=3)

        eki_w = ParallelEKIScoutWorker(build_eki_pillars(), ridge_alpha=10.0, zero_intercept=True) if use_eki else None
        sym_w = SymmetryReformulatorWorker(symmetry_reformulator_fn) if use_sym else None
        cons = CrystalFluidConsolidator() if use_consolidator else None

        orch = HASAOrchestrator(
            mission_std,
            X_train=Xp_tr, y_train=y_tr,
            X_screen=Xp_sc, y_screen=y_sc,
            X_confirm=Xp_cf, y_confirm=y_cf,
            groups_screen=sf_all[m_sc],
            groups_confirm=sf_all[m_cf],
            asa_worker=asa_w,
            parallel_eki_worker=eki_w,
            symmetry_worker=sym_w,
            visionary_worker=vis_w,
            consolidator=cons,
        )
        rep = orch.run()
        wall_s = time.perf_counter() - t0
        champ = orch.gatekeeper.champion_proposal
        assert champ is not None and champ.predictor_fn is not None, f"Arm {arm_name} failed to produce a champion!"

        # Strictly read-only evaluation on locked test vault
        t1 = time.perf_counter()
        p_te = np.asarray(champ.predictor_fn(Xp_te), dtype=np.float64).ravel()
        s_te = None if champ.sigma_fn is None else np.asarray(champ.sigma_fn(Xp_te), dtype=np.float64).ravel()
        inf_s = time.perf_counter() - t1
        p_self = np.asarray(champ.predictor_fn(Xp_te_self), dtype=np.float64).ravel()
        p_rev = np.asarray(champ.predictor_fn(Xp_te_rev), dtype=np.float64).ravel()

        # Residual nonlinear structure r_BB on val_confirm -> test_locked (train-fit critic on val_screen residuals)
        p_sc_ch = np.asarray(champ.predictor_fn(Xp_sc), dtype=np.float64).ravel()
        p_cf_ch = np.asarray(champ.predictor_fn(Xp_cf), dtype=np.float64).ravel()
        rbb_after = float(estimate_nonlinear_residual_rbb(X_asa_all[m_sc], y_sc - p_sc_ch, X_asa_all[m_cf], y_cf - p_cf_ch))

        vault_res = orch.evaluate_locked_vault("test_locked", Xp_te, y_te, groups_test=wt_all[m_te])
        ev = record_model(
            arm_name, p_te, s_te, p_self, p_rev, wall_s, inf_s,
            {
                "champion_name": rep.champion_name,
                "champion_role": rep.champion_role,
                "crystal_name": rep.crystal_name,
                "fluid_name": rep.fluid_name,
                "prior_independent_shadow": rep.prior_independent_shadow_name,
                "cycles_completed": rep.cycles_completed,
                "stop_reason": rep.stop_reason,
                "rbb_after_on_confirm": round(rbb_after, 5),
                "n_active_doubt_events": len(rep.active_doubt_events),
                "directives": [d.target_worker for d in rep.directives],
                "champion_provenance": champ.provenance,
            },
        )
        hasa_reports[arm_name] = {
            "run_report": rep.to_dict(),
            "locked_vault_gatekeeper_eval": vault_res,
            "rbb_after_on_confirm": round(rbb_after, 5),
            "pred_val_screen": p_sc_ch.astype(np.float32),
            "pred_val_confirm": p_cf_ch.astype(np.float32),
            "sigma_val_confirm": (None if champ.sigma_fn is None else np.asarray(champ.sigma_fn(Xp_cf), dtype=np.float32)),
        }
        return ev

    # Run the 3 locked H-ASA arms!
    run_hasa_arm("HASA_Full_v050", use_asa=True, use_eki=True, use_sym=True, use_vis=True, use_consolidator=True)
    run_hasa_arm("Ablation_ParallelEKI_Only_NoASA", use_asa=False, use_eki=True, use_sym=True, use_vis=False, use_consolidator=False)
    run_hasa_arm("Ablation_Crystal_ASA_Only_NoEKI", use_asa=True, use_eki=False, use_sym=True, use_vis=True, use_consolidator=False)

    # Also test Red Plenty Continuous Kantorovich Group-Robust Mixer explicitly between Fluid & Crystal
    p_fluid_sc = mk_nsp_full_pred(Xp_sc)
    p_cryst_sc = mk_sym_sp_pred(Xp_sc)
    kmix = fit_kantorovich_continuous_mixer(p_fluid_sc, p_cryst_sc, y_sc, groups=sf_all[m_sc], worst_group_weight=0.35)
    print("\nRed Plenty Group-Robust Kantorovich Continuous Mixer (Fluid NeuralSP + Crystal SymbolicSP):", kmix.to_dict())

    # =========================================================================
    # SECTION F: GIGO / F31 Echo & Active-Doubt Stress Audit (Strict Control)
    # =========================================================================
    print("\n--- Section F: GIGO / F31 Echo & Active-Doubt Safety Audit ---")
    rng_g = np.random.default_rng(SEED)
    poison_pillars = build_eki_pillars() + [
        ExternalEKIPillar(
            name="F31_Echo_Duplicate",
            predictor_fn=lambda Xp: mk_nsp_full_pred(Xp) + 1e-4 * np.sin(Xp[:, 0]),
            n_params=95000, struct_bits=32.0,
            pred_self_mutation=np.zeros(len(Xp_cf)), pred_forward=mk_nsp_full_pred(Xp_cf), pred_reverse=-mk_nsp_full_pred(Xp_cf),
        ),
        ExternalEKIPillar(
            name="Poisoned_Inverted_EKI",
            predictor_fn=lambda Xp: -0.9 * mk_nsp_full_pred(Xp),
            n_params=100, struct_bits=10.0,
            pred_self_mutation=np.zeros(len(Xp_cf)), pred_forward=-0.9 * mk_nsp_full_pred(Xp_cf), pred_reverse=0.9 * mk_nsp_full_pred(Xp_cf),
        ),
    ]
    sess_gigo = make_asa_session(seed_offset=99)
    orch_gigo = HASAOrchestrator(
        mission_std,
        X_train=Xp_tr, y_train=y_tr, X_screen=Xp_sc, y_screen=y_sc, X_confirm=Xp_cf, y_confirm=y_cf,
        groups_screen=sf_all[m_sc], groups_confirm=sf_all[m_cf],
        asa_worker=PackSymbolicASAWorker(sess_gigo, rounds_per_dispatch=4, name="CrystalASA_GIGO", warm_start_ridge_block=True),
        parallel_eki_worker=ParallelEKIScoutWorker(poison_pillars, ridge_alpha=10.0, zero_intercept=True),
        symmetry_worker=SymmetryReformulatorWorker(symmetry_reformulator_fn),
        consolidator=CrystalFluidConsolidator(),
    )
    rep_gigo = orch_gigo.run()
    echo_caught = any(o.is_f31_echo_chamber and ("F31_Echo_Duplicate" in (o.pillar_a, o.pillar_b)) for o in rep_gigo.orthogonality_audits)
    poison_rejected = all(not e.accepted for e in rep_gigo.evaluations if "Poisoned_Inverted_EKI" in e.proposal_name)
    print(f"GIGO Safety Audit: F31_Echo_Caught={echo_caught}, Poisoned_EKI_Rejected={poison_rejected}, Champion={rep_gigo.champion_name}")

    # Baseline residual r_BB BEFORE H-ASA (on ESM-2 zero-shot alone and on raw null)
    rbb_null = float(estimate_nonlinear_residual_rbb(X_asa_all[m_sc], y_sc - mean_tr, X_asa_all[m_cf], y_cf - mean_tr))
    rbb_esm2 = float(estimate_nonlinear_residual_rbb(X_asa_all[m_sc], y_sc - mk_esm2_zs_pred(Xp_sc), X_asa_all[m_cf], y_cf - mk_esm2_zs_pred(Xp_cf)))

    # Save complete numerical results & test predictions
    # Strip numpy arrays from hasa_reports before JSON dump
    hasa_reports_json = {}
    val_confirm_preds = {}
    for k, v in hasa_reports.items():
        val_confirm_preds[f"{k}_val_confirm_pred"] = v["pred_val_confirm"]
        val_confirm_preds[f"{k}_val_screen_pred"] = v["pred_val_screen"]
        if v["sigma_val_confirm"] is not None:
            val_confirm_preds[f"{k}_val_confirm_sigma"] = v["sigma_val_confirm"]
        hasa_reports_json[k] = {
            "run_report": v["run_report"],
            "locked_vault_gatekeeper_eval": v["locked_vault_gatekeeper_eval"],
            "rbb_after_on_confirm": v["rbb_after_on_confirm"],
        }

    # Save Pillar orthogonality matrix on val_screen for figures & tables
    pillar_names_sc = ["NeuralSP_Full3D_ESM2", "NeuralSP_3DPhysicsOnly", "Crystal_SymbolicSP_Full", "ESM2_650M_ZeroShot_LLR", "MGnify_dG_FiniteDiff"]
    pillar_preds_sc = [mk_nsp_full_pred(Xp_sc), mk_nsp_phys_pred(Xp_sc), mk_sym_sp_pred(Xp_sc), mk_esm2_zs_pred(Xp_sc), mk_mgnify_pred(Xp_sc)]
    orth_matrix = []
    for i in range(len(pillar_names_sc)):
        for j in range(i + 1, len(pillar_names_sc)):
            orth_matrix.append(
                check_parallel_eki_orthogonality(y_sc, pillar_preds_sc[i], pillar_preds_sc[j], name_a=pillar_names_sc[i], name_b=pillar_names_sc[j]).to_dict()
            )

    summary_payload = {
        "hasa_version": HASA_VERSION,
        "seed": SEED,
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        "rbb_diagnostics": {
            "rbb_null_before": round(rbb_null, 5),
            "rbb_esm2_zeroshot": round(rbb_esm2, 5),
            "rbb_hasa_full_after": hasa_reports_json["HASA_Full_v050"]["rbb_after_on_confirm"],
        },
        "scoreboard_test_locked": scoreboard,
        "hasa_arms": hasa_reports_json,
        "pillar_orthogonality_val_screen": orth_matrix,
        "red_plenty_kantorovich_mix": kmix.to_dict(),
        "novozhilov_partition": {
            "context_names": nov_part.context_names,
            "partitions": nov_part.partitions,
            "feedback_cost_matrix": np.round(nov_part.feedback_cost_matrix, 5).tolist(),
            "accepted_merges": nov_part.accepted_merges,
            "rejected_merges": nov_part.rejected_merges,
            "total_feedback_cost_avoided": nov_part.total_feedback_cost_avoided,
        },
        "kantorovich_rental_slots": {
            "max_capacity": 16,
            "final_active_slots": {k: round(v, 4) for k, v in active_slots.items()},
            "decisions": rental_decisions,
        },
        "gigo_safety_audit": {
            "f31_echo_caught": echo_caught,
            "poisoned_eki_rejected": poison_rejected,
            "champion_name": rep_gigo.champion_name,
            "champion_confirm_mae": None if rep_gigo.champion_eval is None else rep_gigo.champion_eval.confirm_mae,
        },
    }

    with open(OUT_DIR / "step4_hasa_results.json", "w") as f:
        json.dump(summary_payload, f, indent=2)

    np.savez_compressed(
        OUT_DIR / "step4_test_predictions.npz",
        y_test=y_te.astype(np.float32),
        y_confirm=y_cf.astype(np.float32),
        y_screen=y_sc.astype(np.float32),
        buried_test=buried_te,
        **{f"pred_{k}": v for k, v in preds_test.items()},
        **{f"sigma_{k}": v for k, v in sigmas_test.items()},
        **val_confirm_preds,
    )
    print(f"\nCompleted Step 4 in {time.perf_counter() - t_all:.1f}s -> saved step4_hasa_results.json")


if __name__ == "__main__":
    main()
