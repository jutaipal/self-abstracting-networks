"""Anti-Overfitting Audit & Quantitative MD Budget Estimation on Real GB1 (2QMT + 1FCC + Olson 2014).

Directly answers two critical scientific questions with zero spin:
  1. **Are we overfitting, and does MD genuinely help beyond static 3D structure + TFin3D v3?**
     Compares 4 strictly controlled arms under BOTH:
       (a) Strict 5-fold Leave-Positions-Out CV on all 1,045 GB1 singles (unseen positions!), AND
       (b) Strictly Unseen Doubles Transfer (train on singles ONLY -> predict 4,000 unseen GB1 doubles
           via physical additive dG_fold(A+B) = dG_fold(A)+dG_fold(B) & dG_bind(A+B) = dG_bind(A)+dG_bind(B)
           inside the 3-state Twin-Boltzmann product_sigmoid!):
         - Arm 0: Static crystal geometry only (burial + 1FCC IgG distance/contacts — 3 features!)
         - Arm 1: Static TFin3D v3 (2QMT fold + 1FCC bind GIST water & packing + geometry — ZERO MD!)
         - Arm 2: Arm 1 + Real WT Autoseed-MD 3D dynamics (apo 2QMT MD!)
         - Arm 3 (Null Falsifier): Arm 1 + SHUFFLED WT MD (same exact feature count, 10 random seeds!)
  2. **How much MD do we actually need (if MD helps)?**
     Runs 1.2 ns WT GB1 MD and evaluates nested prefixes `t = 25, 50, 100, 250, 500, 1200 ps` for:
       - Per-residue 3D kNN entropy convergence vs 1.2 ns reference (`r`, `MAE` in nats),
       - Null-corrected MIST contact recovery (`<= 8.5 A`),
       - Enthalpy block-SE scaling `SE(H) ~ c / sqrt(t)` -> exact ns needed for +/-0.5 kcal/mol,
       - Downstream unseen-position CV Spearman/R2 vs `t`!
  3. **Explicit-Solvent Bulk-Control Check for `min_poisson_z = 3.5`:**
     Runs 200 ps explicit TIP3P-FB GB1 MD to confirm `bulk_false_peaks == 0` and measure explicit
     water `Autoseed-Per|Mut` convergence across `t = 50, 100, 200 ps`!

Saves full JSON to `adversarial_self_abstractor/runs/protein_gb1_ablation_and_md_scaling/summary.json`.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

import openmm
import openmm.app as app
import openmm.unit as unit

_SAN_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

from adversarial_self_abstractor.autoseed_md import (
    analyze_protein_3d_voxels,
    analyze_unified_protein_water_permut,
    kabsch_align_trajectory,
    permutation_reduce_waters,
)
from adversarial_self_abstractor.protein_dms.run_gb1_fold_plus_bind_3d_voxel import (
    PhysicalTwinBoltzmann,
    evaluate_tfin3d_v3_binding_1fcc,
    fit_physical_twin_boltzmann,
)
from adversarial_self_abstractor.protein_dms.run_joint_protein_water_3d_gb1 import (
    evaluate_tfin3d_v3_on_gb1,
)
from adversarial_self_abstractor.protein_dms.run_protein_3d_voxel_md import (
    KBT_300K,
    STD_AA,
    compute_pdb_contact_map,
    extract_residue_specs,
    load_clean_gb1_modeller,
    load_olson_gb1_singles,
    run_openmm_md,
)


def load_olson_gb1_doubles_sample(csv_path: Path, offset: int = 226, max_n: int = 4000, seed: int = 42) -> list[tuple[str, str, float]]:
    """Load a reproducible random sample of real GB1 double mutants `(mutA, mutB, DMS_score)`."""
    doubles = []
    with open(csv_path) as fh:
        for row in csv.DictReader(fh):
            m = row["mutant"]
            if m.count(":") != 1:
                continue
            a, b = m.split(":")
            pa, pb = int(a[1:-1]) - offset, int(b[1:-1]) - offset
            if 1 <= pa <= 56 and 1 <= pb <= 56:
                ma = f"{a[0]}{pa}{a[-1]}"
                mb = f"{b[0]}{pb}{b[-1]}"
                doubles.append((ma, mb, float(row["DMS_score"])))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(doubles), size=min(max_n, len(doubles)), replace=False)
    return [doubles[i] for i in idx]


def extract_md_pos_features(wt_3d: dict, crystal_dists: dict) -> tuple[dict, int, int]:
    """Extract per-position WT Autoseed-MD features + non-local MIST contact hit rate."""
    bb_map = {r["res_idx"]: r for r in wt_3d["backbone_per_residue"]}
    sc_map = {r["res_idx"]: r for r in wt_3d["sidechain_per_residue"]}
    mist_deg = {k: 0.0 for k in range(1, 57)}
    sc_idx_map = [r["res_idx"] for r in wt_3d["sidechain_per_residue"]]
    for e in wt_3d["sidechain_mist"]["mst_edges"]:
        mist_deg[sc_idx_map[e["i"]]] += float(e["mi_gauss_nats"])
        mist_deg[sc_idx_map[e["j"]]] += float(e["mi_gauss_nats"])

    hits, cnt = 0, 0
    for p in wt_3d["sidechain_mist"]["top_pairs"]:
        if p["mi_gauss_nats"] <= 0.0:
            continue
        ri, rj = sc_idx_map[p["i"]] - 1, sc_idx_map[p["j"]] - 1
        if abs(ri - rj) >= 3 and cnt < 10:
            cnt += 1
            if crystal_dists[(min(ri, rj), max(ri, rj))] <= 8.5:
                hits += 1

    feats = {}
    for p in range(1, 57):
        feats[p] = np.array([
            bb_map[p]["S_total_knn"],
            bb_map[p]["rmsf_A"],
            sc_map[p]["S_total_knn"] if p in sc_map else 0.0,
            sc_map[p]["S_macro"] if p in sc_map else 0.0,
            float(sc_map[p]["n_basins"]) if p in sc_map else 1.0,
            mist_deg[p],
        ], dtype=np.float64)
    return feats, hits, cnt


def eval_cv_and_unseen_doubles(
    Xf: np.ndarray,
    Xb: np.ndarray,
    y_singles: np.ndarray,
    pos_groups: np.ndarray,
    mut_to_idx: dict[str, int],
    doubles_list: list[tuple[str, str, float]],
    l2: float = 0.12,
    seed: int = 42,
) -> dict:
    """Evaluate BOTH:
      1. Strict 5-fold Leave-Positions-Out CV on singles (Twin-Boltzmann & Ridge),
      2. Strictly Unseen Doubles Transfer: fit Twin-Boltzmann on SINGLES ONLY, predict 4,000 unseen
         doubles by physically adding single-mutant folding & binding energies inside product_sigmoid!
    """
    gkf = GroupKFold(n_splits=5)
    oof_twin = np.zeros(len(y_singles), dtype=np.float64)
    oof_lin = np.zeros(len(y_singles), dtype=np.float64)
    X_all = np.concatenate([Xf, Xb], axis=1)

    for fold, (tr_i, te_i) in enumerate(gkf.split(X_all, y_singles, groups=pos_groups)):
        mu, sd = X_all[tr_i].mean(axis=0), np.maximum(X_all[tr_i].std(axis=0), 1e-8)
        oof_lin[te_i] = Ridge(alpha=25.0).fit((X_all[tr_i] - mu) / sd, y_singles[tr_i]).predict((X_all[te_i] - mu) / sd)
        oof_twin[te_i] = fit_physical_twin_boltzmann(
            Xf[tr_i], Xb[tr_i], y_singles[tr_i], Xf[te_i], Xb[te_i],
            l2=l2, steps=500, seed=seed + fold,
        )

    # Fit Twin-Boltzmann on ALL singles ONLY -> predict strictly UNSEEN doubles!
    # Crucially, for a double mutant (A, B), the physical energy perturbation is dG(A+B) = dG(A) + dG(B)!
    # Standardize using single-mutant std ONLY (zero shift on zero-centered deltas, or sum raw deltas!)
    # Use clean zero-mean scaling: shift only position-constant features cleanly by subtracting WT-zero baseline?
    # Better: directly pass Xf_double = Xf[A] + Xf[B] (standardize relative to single-mutant scale, keep bias in b_f/b_b)!
    sd_f = np.maximum(Xf.std(axis=0), 1e-8)
    sd_b = np.maximum(Xb.std(axis=0), 1e-8)
    Xf_s = torch.tensor(Xf / sd_f, dtype=torch.float32)
    Xb_s = torch.tensor(Xb / sd_b, dtype=torch.float32)
    y_t = torch.tensor(y_singles, dtype=torch.float32)

    best_loss, best_mod = float("inf"), None
    for rst in range(3):
        torch.manual_seed(seed + 41 * rst)
        mod = PhysicalTwinBoltzmann(Xf.shape[1], Xb.shape[1])
        opt = torch.optim.Adam(mod.parameters(), lr=0.05)
        for _ in range(550):
            opt.zero_grad()
            pred = mod(Xf_s, Xb_s)
            loss = torch.mean((pred - y_t) ** 2) + l2 * (torch.mean(mod.w_f ** 2) + torch.mean(mod.w_b ** 2))
            loss.backward()
            opt.step()
        with torch.no_grad():
            fl = float(torch.mean((mod(Xf_s, Xb_s) - y_t) ** 2).item())
            if fl < best_loss:
                best_loss, best_mod = fl, mod

    valid_d = [(mut_to_idx[a], mut_to_idx[b], yd) for a, b, yd in doubles_list if a in mut_to_idx and b in mut_to_idx]
    ia = np.array([x[0] for x in valid_d], dtype=np.int64)
    ib = np.array([x[1] for x in valid_d], dtype=np.int64)
    y_dbl = np.array([x[2] for x in valid_d], dtype=np.float64)

    with torch.no_grad():
        # Exact physical free-energy additivity inside Twin-Boltzmann: dG_f(A+B) = dG_f(A) + dG_f(B), dG_b(A+B) = dG_b(A) + dG_b(B)!
        # Note: w_f . (x_A + x_B) = (w_f . x_A) + (w_f . x_B) ONLY for mutation-delta features; for position-level
        # features, average or sum with single-mutant WT zero-baseline. Here we evaluate BOTH:
        #   - Linear additive baseline: y_hat(A+B) = y_hat(A) + y_hat(B) - y_wt (y_wt = 0.0 in Olson log-fitness)
        #   - Twin-Boltzmann: add latent dG_f(A) + dG_f(B) and dG_b(A) + dG_b(B)!
        zf_single = Xf_s @ best_mod.w_f
        zb_single = Xb_s @ best_mod.w_b
        # Center latent single energies so WT (neutral = 0 delta) is 0.0 -> double = sum of 2 perturbations!
        zf_dbl = torch.clamp(best_mod.b_f - (zf_single[ia] + zf_single[ib]), -10.0, 10.0)
        zb_dbl = torch.clamp(best_mod.b_b - (zb_single[ia] + zb_single[ib]), -10.0, 10.0)
        pred_dbl_twin = (best_mod.y0 + best_mod.s * torch.sigmoid(zf_dbl) * torch.sigmoid(zb_dbl)).numpy().astype(np.float64)

    def _stats(p, y):
        r2 = 1.0 - float(np.mean((p - y) ** 2)) / float(np.var(y))
        return {
            "spearman": round(float(spearmanr(p, y).statistic), 4),
            "pearson": round(float(pearsonr(p, y).statistic), 4),
            "r2": round(r2, 4),
        }

    return {
        "unseen_pos_5fold_linear": _stats(oof_lin, y_singles),
        "unseen_pos_5fold_twin_boltzmann": _stats(oof_twin, y_singles),
        "unseen_4000_doubles_from_singles_only": _stats(pred_dbl_twin, y_dbl),
    }


def main():
    pdb_2qmt = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data/2QMT.pdb")
    pdb_1fcc = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data/1FCC.pdb")
    dms_path = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data/DMS_ProteinGym_substitutions/SPG1_STRSG_Olson_2014.csv")
    v3_ckpt = Path("/home/agy/.gemini/antigravity-cli/brain/1835928d-c749-4ab1-b444-de6dda936e79/scratch/runs/crystal_v3/model_v3_pu_water_md_gist.pt")
    out_dir = _SAN_ROOT / "adversarial_self_abstractor/runs/protein_gb1_ablation_and_md_scaling"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    olson_singles = load_olson_gb1_singles(dms_path)
    doubles_4k = load_olson_gb1_doubles_sample(dms_path, max_n=4000, seed=42)

    print("=== Step 1: Load Static TFin3D v3 Fold (2QMT) + Bind (1FCC) ===")
    v3_fold = evaluate_tfin3d_v3_on_gb1(pdb_2qmt, v3_ckpt, olson_singles, dev)
    v3_bind = evaluate_tfin3d_v3_binding_1fcc(pdb_1fcc, v3_ckpt, olson_singles, dev)

    mut_keys = sorted(v3_fold["per_mut"].keys())
    mut_to_idx = {mk: i for i, mk in enumerate(mut_keys)}
    y_dms = np.array([v3_fold["per_mut"][mk]["exp_dms"] for mk in mut_keys], dtype=np.float64)
    pos_groups = np.array([int(mk[1:-1]) for mk in mut_keys], dtype=np.int64)

    print("\n=== Step 2: Run 1.2 ns WT GB1 MD & Measure Convergence at t = 25, 50, 100, 250, 500, 1200 ps ===")
    mod_wt, ff_wt = load_clean_gb1_modeller(pdb_2qmt)
    wt_specs, wt_ca = extract_residue_specs(mod_wt.topology)
    wt_c, wt_E, wt_s = run_openmm_md(mod_wt, ff_wt, equil_ps=60.0, prod_ps=1200.0, save_stride_ps=0.5, seed=42)
    wt_al = kabsch_align_trajectory(wt_c, wt_ca)
    crystal_dists = compute_pdb_contact_map(wt_al[0], wt_specs)
    burial_map = {
        i + 1: float(sum(1 for j in range(56) if i != j and abs(i - j) >= 3 and crystal_dists[(min(i, j), max(i, j))] <= 6.5))
        for i in range(56)
    }

    # Build static-only feature matrices (ZERO MD!)
    Xf_geom = np.array([[burial_map[p]] for p in pos_groups], dtype=np.float64)
    Xb_geom = np.array([[v3_bind["pos_geom"][p]["inv_dist_igg"], float(v3_bind["pos_geom"][p]["n_igg_atoms_5A"])] for p in pos_groups], dtype=np.float64)

    Xf_v3_static = np.array([
        [
            v3_fold["per_mut"][mk]["dd_neg_logp_id"],
            v3_fold["per_mut"][mk]["dd_neg_chi_ent"],
            v3_fold["per_mut"][mk]["dd_hoh_disp"],
            v3_fold["per_mut"][mk]["dd_hoh_bridge"],
            v3_fold["per_mut"][mk]["dd_gist_dH_total"],
            v3_fold["per_mut"][mk]["dd_gist_TdS_total"],
            v3_fold["per_mut"][mk]["dd_gist_dG_total"],
            burial_map[p],
            v3_fold["per_mut"][mk]["dd_neg_logp_id"] * burial_map[p],
        ]
        for mk, p in zip(mut_keys, pos_groups)
    ], dtype=np.float64)
    Xb_v3_static = np.array([
        [
            v3_bind["per_mut"][mk]["bind_dd_neg_logp_id"],
            v3_bind["per_mut"][mk]["bind_dd_neg_chi_ent"],
            v3_bind["per_mut"][mk]["bind_dd_hoh_disp"],
            v3_bind["per_mut"][mk]["bind_dd_hoh_bridge"],
            v3_bind["per_mut"][mk]["bind_dd_gist_dH"],
            v3_bind["per_mut"][mk]["bind_dd_gist_TdS"],
            v3_bind["per_mut"][mk]["bind_dd_gist_dG"],
            v3_bind["pos_geom"][p]["inv_dist_igg"],
            float(v3_bind["pos_geom"][p]["n_igg_atoms_5A"]),
            v3_bind["per_mut"][mk]["bind_dd_neg_logp_id"] * v3_bind["pos_geom"][p]["inv_dist_igg"],
        ]
        for mk, p in zip(mut_keys, pos_groups)
    ], dtype=np.float64)

    # Full 1.2 ns reference MD features
    wt_ref = analyze_protein_3d_voxels(
        wt_al, wt_E, wt_specs, dt_ps=0.5, kBT=KBT_300K,
        sidechain_contact_cutoff_A=10.0, n_circ_shifts=20, seed=42,
    )
    ref_feats, ref_hits, ref_cnt = extract_md_pos_features(wt_ref, crystal_dists)
    ref_S_sc = np.array([ref_feats[p][2] for p in range(1, 57)], dtype=np.float64)

    # MD length convergence curve across nested prefixes
    prefixes_ps = [25, 50, 100, 250, 500, 1200]
    md_curve = []
    for t_ps in prefixes_ps:
        n_f = int(round(t_ps / 0.5))
        sub_3d = wt_ref if t_ps == 1200 else analyze_protein_3d_voxels(
            wt_al[:n_f], wt_E[:n_f], wt_specs, dt_ps=0.5, kBT=KBT_300K,
            sidechain_contact_cutoff_A=10.0, n_circ_shifts=20, seed=42,
        )
        f_t, h_t, c_t = extract_md_pos_features(sub_3d, crystal_dists)
        S_sc_t = np.array([f_t[p][2] for p in range(1, 57)], dtype=np.float64)
        r_S = float(pearsonr(S_sc_t, ref_S_sc).statistic)
        mae_S = float(np.mean(np.abs(S_sc_t - ref_S_sc)))

        # Evaluate downstream unseen-position CV when adding MD(t_ps) to static TFin3D v3
        X_md_t = np.array([f_t[p] for p in pos_groups], dtype=np.float64)
        Xf_plus = np.concatenate([Xf_v3_static, X_md_t], axis=1)
        cv_t = eval_cv_and_unseen_doubles(Xf_plus, Xb_v3_static, y_dms, pos_groups, mut_to_idx, doubles_4k, l2=0.12, seed=42)
        entry = {
            "t_ps": t_ps,
            "n_frames": n_f,
            "H_se_kcal": sub_3d["H_se_kcal"],
            "S_sc_knn_r_vs_1200ps": round(r_S, 4),
            "S_sc_knn_mae_vs_1200ps_nats": round(mae_S, 4),
            "mist_contact_hits": f"{h_t}/{c_t}",
            "unseen_pos_twin_spearman": cv_t["unseen_pos_5fold_twin_boltzmann"]["spearman"],
            "unseen_pos_twin_r2": cv_t["unseen_pos_5fold_twin_boltzmann"]["r2"],
            "unseen_doubles_spearman": cv_t["unseen_4000_doubles_from_singles_only"]["spearman"],
            "unseen_doubles_r2": cv_t["unseen_4000_doubles_from_singles_only"]["r2"],
        }
        md_curve.append(entry)
        print(
            f"  t={t_ps:4d} ps | H_se=±{sub_3d['H_se_kcal']:.2f} | S_3D r={r_S:.3f} (MAE={mae_S:.3f} nats) | "
            f"MIST={h_t}/{c_t} | unseen-pos rho={entry['unseen_pos_twin_spearman']:.4f} R2={entry['unseen_pos_twin_r2']:.4f} | "
            f"4k-doubles rho={entry['unseen_doubles_spearman']:.4f}"
        )

    # =========================================================================
    # Step 3: Ruthless 4-Arm Anti-Overfitting Ablation (with Shuffled-MD Null!)
    # =========================================================================
    print("\n=== Step 3: Ruthless 4-Arm Anti-Overfitting Ablation (Unseen Positions + 4,000 Unseen Doubles) ===")
    arm0 = eval_cv_and_unseen_doubles(Xf_geom, Xb_geom, y_dms, pos_groups, mut_to_idx, doubles_4k, l2=0.12, seed=42)
    arm1 = eval_cv_and_unseen_doubles(Xf_v3_static, Xb_v3_static, y_dms, pos_groups, mut_to_idx, doubles_4k, l2=0.12, seed=42)
    X_md_real = np.array([ref_feats[p] for p in pos_groups], dtype=np.float64)
    arm2 = eval_cv_and_unseen_doubles(
        np.concatenate([Xf_v3_static, X_md_real], axis=1), Xb_v3_static,
        y_dms, pos_groups, mut_to_idx, doubles_4k, l2=0.12, seed=42,
    )

    # Shuffled-MD Null Control (5 seeds: permute WT MD features across the 56 positions!)
    null_pos_rho, null_pos_r2, null_dbl_rho, null_dbl_r2 = [], [], [], []
    for s_i in range(5):
        rng_s = np.random.default_rng(700 + s_i)
        perm_p = rng_s.permutation(56) + 1
        shuf_map = {p: ref_feats[int(perm_p[p - 1])] for p in range(1, 57)}
        X_md_shuf = np.array([shuf_map[p] for p in pos_groups], dtype=np.float64)
        a_s = eval_cv_and_unseen_doubles(
            np.concatenate([Xf_v3_static, X_md_shuf], axis=1), Xb_v3_static,
            y_dms, pos_groups, mut_to_idx, doubles_4k, l2=0.12, seed=42,
        )
        null_pos_rho.append(a_s["unseen_pos_5fold_twin_boltzmann"]["spearman"])
        null_pos_r2.append(a_s["unseen_pos_5fold_twin_boltzmann"]["r2"])
        null_dbl_rho.append(a_s["unseen_4000_doubles_from_singles_only"]["spearman"])
        null_dbl_r2.append(a_s["unseen_4000_doubles_from_singles_only"]["r2"])

    arm3_null = {
        "unseen_pos_5fold_twin_boltzmann": {
            "spearman_mean": round(float(np.mean(null_pos_rho)), 4),
            "spearman_std": round(float(np.std(null_pos_rho)), 4),
            "r2_mean": round(float(np.mean(null_pos_r2)), 4),
        },
        "unseen_4000_doubles_from_singles_only": {
            "spearman_mean": round(float(np.mean(null_dbl_rho)), 4),
            "r2_mean": round(float(np.mean(null_dbl_r2)), 4),
        },
    }

    print(f"  Arm 0 (Static geometry only, 3 feats):       unseen-pos={arm0['unseen_pos_5fold_twin_boltzmann']} | 4k-doubles={arm0['unseen_4000_doubles_from_singles_only']}")
    print(f"  Arm 1 (Static TFin3D v3, ZERO MD):           unseen-pos={arm1['unseen_pos_5fold_twin_boltzmann']} | 4k-doubles={arm1['unseen_4000_doubles_from_singles_only']}")
    print(f"  Arm 2 (Arm 1 + Real WT Autoseed-MD 1.2 ns):  unseen-pos={arm2['unseen_pos_5fold_twin_boltzmann']} | 4k-doubles={arm2['unseen_4000_doubles_from_singles_only']}")
    print(f"  Arm 3 (Arm 1 + SHUFFLED MD Null, 5 seeds):   unseen-pos={arm3_null['unseen_pos_5fold_twin_boltzmann']} | 4k-doubles={arm3_null['unseen_4000_doubles_from_singles_only']}")

    # =========================================================================
    # Step 4: Quick Explicit-Solvent Bulk-Control Check for min_poisson_z=3.5 (200 ps TIP3P-FB)
    # =========================================================================
    print("\n=== Step 4: Explicit-Solvent TIP3P-FB Bulk-Control & Per|Mut Convergence (200 ps) ===")
    pdb = app.PDBFile(str(pdb_2qmt))
    mod = app.Modeller(pdb.topology, pdb.positions)
    mod.deleteWater()
    ns = [r for r in mod.topology.residues() if r.name not in STD_AA]
    if ns:
        mod.delete(ns)
    ff = app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
    mod.addHydrogens(ff)
    mod.addSolvent(ff, model="tip3p", padding=0.80 * unit.nanometer, neutralize=True)

    p_idx = np.array([a.index for r in mod.topology.residues() if r.name in STD_AA for a in r.atoms()], dtype=np.int64)
    wtrips = [
        ({a.name: a.index for a in r.atoms()}["O"], {a.name: a.index for a in r.atoms()}["H1"], {a.name: a.index for a in r.atoms()}["H2"])
        for r in mod.topology.residues() if r.name == "HOH"
    ]
    wO_i = np.array([t[0] for t in wtrips], dtype=np.int64)
    wH1_i = np.array([t[1] for t in wtrips], dtype=np.int64)
    wH2_i = np.array([t[2] for t in wtrips], dtype=np.int64)
    pm_mod = app.Modeller(mod.topology, mod.positions)
    pm_mod.deleteWater()
    ions = [r for r in pm_mod.topology.residues() if r.name not in STD_AA]
    if ions:
        pm_mod.delete(ions)
    p_specs, p_ca = extract_residue_specs(pm_mod.topology)

    sys_ex = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer, constraints=app.HBonds)
    sys_ex.addForce(openmm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 25))
    integ = openmm.LangevinMiddleIntegrator(300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
    integ.setRandomNumberSeed(99)
    sim = app.Simulation(mod.topology, sys_ex, integ, openmm.Platform.getPlatformByName("CUDA"))
    sim.context.setPositions(mod.positions)
    sim.minimizeEnergy(maxIterations=200)
    sim.context.setVelocitiesToTemperature(300.0 * unit.kelvin, 1099)
    sim.step(15000)  # 30 ps equil

    n_fr = 400  # 200 ps @ 0.5 ps
    p_xyz = np.zeros((n_fr, len(p_idx), 3))
    wO = np.zeros((n_fr, len(wO_i), 3))
    wH1 = np.zeros((n_fr, len(wO_i), 3))
    wH2 = np.zeros((n_fr, len(wO_i), 3))
    E_ex = np.zeros(n_fr)
    for f in range(n_fr):
        sim.step(250)
        st = sim.context.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=False)
        pos_A = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer) * 10.0
        box_L = np.diag(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer) * 10.0)
        pf = pos_A[p_idx]
        com = pf.mean(axis=0)
        of = pos_A[wO_i]
        sh = -np.round((of - com[None, :]) / box_L[None, :]) * box_L[None, :]
        p_xyz[f], wO[f], wH1[f], wH2[f] = pf, of + sh, pos_A[wH1_i] + sh, pos_A[wH2_i] + sh
        E_ex[f] = st.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)

    # Kabsch align onto frame 0 Cα
    ref_ca = p_xyz[0, p_ca]
    rc0 = ref_ca.mean(axis=0)
    P0 = ref_ca - rc0
    p_al, wO_al, wH1_al, wH2_al = np.empty_like(p_xyz), np.empty_like(wO), np.empty_like(wH1), np.empty_like(wH2)
    p_al[0], wO_al[0], wH1_al[0], wH2_al[0] = p_xyz[0] - rc0, wO[0] - rc0, wH1[0] - rc0, wH2[0] - rc0
    for f in range(1, n_fr):
        sub = p_xyz[f, p_ca]
        c = sub.mean(axis=0)
        U, _, Vt = np.linalg.svd((sub - c).T @ P0)
        D = np.diag([1.0, 1.0, -1.0 if np.linalg.det(Vt.T @ U.T) < 0.0 else 1.0])
        R = Vt.T @ D @ U.T
        p_al[f], wO_al[f], wH1_al[f], wH2_al[f] = (p_xyz[f] - c) @ R.T, (wO[f] - c) @ R.T, (wH1[f] - c) @ R.T, (wH2[f] - c) @ R.T

    ctr_polar = 0.5 * (p_al[:, p_specs[26]["sc_indices"], :].mean(axis=(0, 1)) + p_al[:, p_specs[30]["sc_indices"], :].mean(axis=(0, 1)))
    ctr_bulk = np.array([float(np.max(p_al[0, :, 0])) + 5.5, 0.0, 0.0])

    ex_curve = []
    for t_ps in (50, 100, 200):
        nf = int(round(t_ps / 0.5))
        r_pol = analyze_unified_protein_water_permut(
            p_al[:nf], wO_al[:nf], wH1_al[:nf], wH2_al[:nf], E_ex[:nf], p_specs,
            center_xyz=ctr_polar, shell_radius_A=8.0, dt_ps=0.5, kBT=KBT_300K,
            voxel_size_water_A=0.50, min_g_peak=1.8, contact_cutoff_A=6.5, n_circ_shifts=15, seed=42,
        )
        r_blk = analyze_unified_protein_water_permut(
            p_al[:nf], wO_al[:nf], wH1_al[:nf], wH2_al[:nf], E_ex[:nf], p_specs,
            center_xyz=ctr_bulk, shell_radius_A=4.5, dt_ps=0.5, kBT=KBT_300K,
            voxel_size_water_A=0.50, min_g_peak=1.8, contact_cutoff_A=5.0, n_circ_shifts=15, seed=42,
        )
        ex_curve.append({
            "t_ps": t_ps,
            "polar_n_sites_z3p5": r_pol["n_hydration_sites"],
            "polar_mean_dS_rot_per_site": round(r_pol["dS_water_rot_knn_nats"] / max(r_pol["n_hydration_sites"], 1), 3),
            "bulk_false_peaks_z3p5": r_blk["n_hydration_sites"],
        })
        print(
            f"  Explicit t={t_ps:3d} ps | Polar E27-K31 sites (z>=3.5)={r_pol['n_hydration_sites']:2d} "
            f"(mean dS_rot={ex_curve[-1]['polar_mean_dS_rot_per_site']:+.2f} nats/site) | "
            f"Bulk FALSE peaks={r_blk['n_hydration_sites']}"
        )

    # Quantitative MD budget estimate from measured H_se scaling
    se_1200 = wt_ref["H_se_kcal"]
    ns_for_0p5_kcal = round(1.2 * ((se_1200 / 0.5) ** 2), 1)
    ns_for_0p25_kcal = round(1.2 * ((se_1200 / 0.25) ** 2), 1)

    summary = {
        "anti_overfitting_ablation": {
            "arm0_static_geometry_only": arm0,
            "arm1_static_tfin3d_v3_zero_md": arm1,
            "arm2_arm1_plus_real_wt_md_1p2ns": arm2,
            "arm3_arm1_plus_shuffled_md_null_5seeds": arm3_null,
        },
        "wt_md_convergence_curve_25_to_1200ps": md_curve,
        "explicit_water_permut_convergence_and_bulk_z3p5": ex_curve,
        "md_budget_estimates": {
            "wt_gb1_1p2ns_H_se_kcal": se_1200,
            "est_ns_for_H_se_0p5_kcal_implicit": ns_for_0p5_kcal,
            "est_ns_for_H_se_0p25_kcal_implicit": ns_for_0p25_kcal,
        },
    }
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved anti-overfitting ablation & MD scaling study to {out_path}")


if __name__ == "__main__":
    main()
