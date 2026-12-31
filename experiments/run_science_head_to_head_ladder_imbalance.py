#!/usr/bin/env python3
"""Head-to-Head Real Science Benchmark: Staged Neural-Residue Ladder & Crystal Imbalance.

Compares 5 matched-budget arms across 4 real scientific domains (strictly leakage-free splits,
3 seeds per dataset, running on CUDA RTX 3060 when available):
  1. Crystal_Only               : Pure symbolic SANSession baseline (zero neural residue).
  2. Flat_Bidirectional         : Current flat-pool BidirectionalResidualAbstractor.
  3. Staged_Ladder              : New L0->L1->L2->L3 progressive ladder + adaptive GPU width.
  4. Staged_Imbalanced_During   : Heavy Crystal Ridge (100.0) DURING extraction (Lean Thm 11 test).
  5. Staged_FinalReadout_Damped : Low-bias extraction + post-extraction damped Crystal readout (Thm 12).

Datasets (all real scientific measurements on disk):
  - Astrophysics : Real SPARC 153 spinning galaxies (galaxy-disjoint ID + faintest-30% LSB Dwarf OOD)
  - Cosmology    : Real Pantheon+ Type Ia supernovae (z <= 0.7 ID + z > 0.7 High-z OOD)
  - Chemistry    : Real Delaney ESOL 1,128 molecules (MW <= Q75 ID + Heavy-MW OOD)
  - Biophysics   : Real Rocklin MegaScale protein ddG (protein-cluster-disjoint + rare 4.2% stabilizing tail)
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from san.hasa import (
    BidirectionalConfig,
    BidirectionalResidualAbstractor,
    assess_gpu_headroom,
    fit_kantorovich_fluid_alpha,
)
from san.session import SANSession, SessionBudget

DATA_BASE = Path("/home/agy/.gemini/antigravity-cli/scratch/san-primitives-lens-compose/data")
PROT_PARQUET = Path("/home/agy/.gemini/antigravity-cli/scratch/protein_stability_data/mission2_all_models_with_thermostack.parquet")

AA_CHARGE = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1}
AA_AROM = {"F": 1.0, "W": 1.0, "Y": 1.0}


def _rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(math.sqrt(float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))))


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    yt = np.asarray(y, dtype=np.float64)
    yp = np.asarray(p, dtype=np.float64)
    return float(1.0 - float(np.sum((yt - yp) ** 2)) / max(float(np.sum((yt - np.mean(yt)) ** 2)), 1e-12))


def load_sparc_dataset(seed: int) -> Dict[str, Any]:
    """Real SPARC 153 galaxies — galaxy-disjoint ID + faintest-30% LSB dwarf OOD."""
    gal_path = DATA_BASE / "gravity_galaxies" / "SPARC_Galaxies.mrt"
    mm_path = DATA_BASE / "gravity_galaxies" / "SPARC_MassModels.mrt"

    gal_lines = gal_path.read_text(encoding="utf-8", errors="replace").splitlines()
    last_sep = max(i for i, ln in enumerate(gal_lines) if ln.startswith("----"))
    gal_rows = []
    for ln in gal_lines[last_sep + 1 :]:
        parts = ln.split()
        if len(parts) < 18:
            continue
        try:
            gal_rows.append({
                "galaxy": parts[0].strip(),
                "Hubble_T": float(parts[1]),
                "Inc_deg": float(parts[5]),
                "L36_1e9": float(parts[7]),
                "Reff_kpc": float(parts[9]),
                "SBeff": float(parts[10]),
                "Q": int(parts[17]),
            })
        except ValueError:
            continue
    df_gal = pd.DataFrame(gal_rows)

    mm_lines = mm_path.read_text(encoding="utf-8", errors="replace").splitlines()
    last_sep_mm = max(i for i, ln in enumerate(mm_lines) if ln.startswith("----"))
    mm_rows = []
    for ln in mm_lines[last_sep_mm + 1 :]:
        parts = ln.split()
        if len(parts) < 10:
            continue
        try:
            mm_rows.append({
                "galaxy": parts[0].strip(),
                "R_kpc": float(parts[2]),
                "Vobs": float(parts[3]),
                "e_Vobs": float(parts[4]),
                "Vgas": float(parts[5]),
                "Vdisk": float(parts[6]),
                "Vbul": float(parts[7]),
            })
        except ValueError:
            continue
    df = pd.DataFrame(mm_rows).merge(df_gal, on="galaxy", how="inner")
    df = df[(df["Q"] <= 2) & (df["Inc_deg"] >= 30.0) & (df["Vobs"] > 0.0) & (df["R_kpc"] > 0.0)].copy()
    df = df[(df["e_Vobs"] / np.maximum(df["Vobs"], 1e-3)) < 0.25].copy()

    # Exact McGaugh+2016 acceleration in m/s^2 (1 (km/s)^2 / kpc = 3.24078e-14 m/s^2)
    conv = 3.24078e-14
    vgas_sq = np.abs(df["Vgas"].values) * df["Vgas"].values
    vdisk_sq = 0.5 * np.abs(df["Vdisk"].values) * df["Vdisk"].values
    vbul_sq = 0.7 * np.abs(df["Vbul"].values) * df["Vbul"].values
    vbar_sq = vgas_sq + vdisk_sq + vbul_sq
    df = df[vbar_sq > 1.0].copy()
    vgas_sq = np.abs(df["Vgas"].values) * df["Vgas"].values
    vdisk_sq = 0.5 * np.abs(df["Vdisk"].values) * df["Vdisk"].values
    vbul_sq = 0.7 * np.abs(df["Vbul"].values) * df["Vbul"].values
    vbar_sq = vgas_sq + vdisk_sq + vbul_sq

    gobs = (df["Vobs"].values ** 2) / df["R_kpc"].values * conv
    gbar = vbar_sq / df["R_kpc"].values * conv
    X = np.column_stack([
        np.log10(np.maximum(gbar, 1e-16)),
        np.log10(np.maximum(df["R_kpc"].values, 1e-3)),
        np.log10(np.maximum(df["L36_1e9"].values, 1e-4)),
        np.log10(np.maximum(df["SBeff"].values, 1e-2)),
        np.clip(vgas_sq / np.maximum(vbar_sq, 1.0), -1.0, 2.0),
        np.clip(vbul_sq / np.maximum(vbar_sq, 1.0), 0.0, 2.0),
        df["Hubble_T"].values,
    ])
    y = np.log10(np.maximum(gobs, 1e-16))
    names = ["log10_gbar", "log10_R", "log10_L36", "log10_SBeff", "f_gas", "f_bul", "Hubble_T"]

    # Faintest 30% galaxies by SBeff = OOD LSB dwarfs; remaining 70% split galaxy-disjoint!
    gal_sb = df.groupby("galaxy")["SBeff"].first()
    sb_cut = float(np.quantile(gal_sb.values, 0.30))
    ood_gals = set(gal_sb[gal_sb <= sb_cut].index)
    id_gals = sorted(set(gal_sb[gal_sb > sb_cut].index))
    rng = np.random.default_rng(seed)
    rng.shuffle(id_gals)
    n_g = len(id_gals)
    g_tr = set(id_gals[: int(0.50 * n_g)])
    g_sc = set(id_gals[int(0.50 * n_g) : int(0.68 * n_g)])
    g_cf = set(id_gals[int(0.68 * n_g) : int(0.84 * n_g)])
    g_te = set(id_gals[int(0.84 * n_g) :])

    gals = df["galaxy"].values
    m_tr = np.isin(gals, list(g_tr))
    m_sc = np.isin(gals, list(g_sc))
    m_cf = np.isin(gals, list(g_cf))
    m_te = np.isin(gals, list(g_te))
    m_ood = np.isin(gals, list(ood_gals))
    return {
        "name": "SPARC_Galaxies_RAR",
        "feature_names": names,
        "X_tr": X[m_tr], "y_tr": y[m_tr],
        "X_sc": X[m_sc], "y_sc": y[m_sc],
        "X_cf": X[m_cf], "y_cf": y[m_cf],
        "X_te_id": X[m_te], "y_te_id": y[m_te],
        "X_te_ood": X[m_ood], "y_te_ood": y[m_ood],
        "ood_label": "LSB_Dwarfs_OOD",
    }


def load_pantheon_dataset(seed: int) -> Dict[str, Any]:
    """Real Pantheon+ Type Ia Supernovae — z <= 0.7 ID + High-z (>0.7) OOD."""
    path = DATA_BASE / "galileo_cosmology" / "pantheon_plus.dat"
    df = pd.read_csv(path, sep=r"\s+")
    df = df[(df["zHD"] > 0.005) & (df["MU_SH0ES"] > 20.0) & (df["HOST_LOGMASS"] > 0.0)].copy()
    X = np.column_stack([
        df["zHD"].values,
        np.log10(df["zHD"].values),
        df["c"].values,
        df["x1"].values,
        df["HOST_LOGMASS"].values,
        df["MWEBV"].values,
    ]).astype(np.float64)
    y = df["MU_SH0ES"].values.astype(np.float64)
    names = ["zHD", "log10_zHD", "color_c", "stretch_x1", "host_logmass", "mwebv"]

    ood_m = df["zHD"].values > 0.70
    id_idx = np.where(~ood_m)[0]
    rng = np.random.default_rng(seed)
    rng.shuffle(id_idx)
    n = len(id_idx)
    i_tr = id_idx[: int(0.50 * n)]
    i_sc = id_idx[int(0.50 * n) : int(0.68 * n)]
    i_cf = id_idx[int(0.68 * n) : int(0.84 * n)]
    i_te = id_idx[int(0.84 * n) :]
    return {
        "name": "PantheonPlus_SNeIa",
        "feature_names": names,
        "X_tr": X[i_tr], "y_tr": y[i_tr],
        "X_sc": X[i_sc], "y_sc": y[i_sc],
        "X_cf": X[i_cf], "y_cf": y[i_cf],
        "X_te_id": X[i_te], "y_te_id": y[i_te],
        "X_te_ood": X[ood_m], "y_te_ood": y[ood_m],
        "ood_label": "High_z_OOD",
    }


def load_esol_dataset(seed: int) -> Dict[str, Any]:
    """Real Delaney ESOL 1,128 molecules — MW <= Q75 ID + Heavy-MW OOD."""
    path = DATA_BASE / "wave2_domains" / "esol_delaney.csv"
    df = pd.read_csv(path)
    cols = [
        "Minimum Degree",
        "Molecular Weight",
        "Number of H-Bond Donors",
        "Number of Rings",
        "Number of Rotatable Bonds",
        "Polar Surface Area",
    ]
    X = df[cols].values.astype(np.float64)
    y = df["measured log solubility in mols per litre"].values.astype(np.float64)
    names = ["MinDeg", "MW", "HBD", "Rings", "RotBonds", "PSA"]

    mw_cut = float(np.quantile(X[:, 1], 0.75))
    ood_m = X[:, 1] > mw_cut
    id_idx = np.where(~ood_m)[0]
    rng = np.random.default_rng(seed)
    rng.shuffle(id_idx)
    n = len(id_idx)
    i_tr = id_idx[: int(0.50 * n)]
    i_sc = id_idx[int(0.50 * n) : int(0.68 * n)]
    i_cf = id_idx[int(0.68 * n) : int(0.84 * n)]
    i_te = id_idx[int(0.84 * n) :]
    return {
        "name": "Delaney_ESOL_Chem",
        "feature_names": names,
        "X_tr": X[i_tr], "y_tr": y[i_tr],
        "X_sc": X[i_sc], "y_sc": y[i_sc],
        "X_cf": X[i_cf], "y_cf": y[i_cf],
        "X_te_id": X[i_te], "y_te_id": y[i_te],
        "X_te_ood": X[ood_m], "y_te_ood": y[ood_m],
        "ood_label": "Heavy_MW_OOD",
    }


def load_megascale_dataset(seed: int) -> Dict[str, Any]:
    """Real Rocklin MegaScale protein folding ddG — strictly protein-cluster-disjoint + rare stabilizing tail."""
    df = pd.read_parquet(PROT_PARQUET)
    wt_aa = df["mut_type"].astype(str).str[0]
    mt_aa = df["mut_type"].astype(str).str[-1]
    d_charge = mt_aa.map(AA_CHARGE).fillna(0.0).values - wt_aa.map(AA_CHARGE).fillna(0.0).values
    d_arom = mt_aa.map(AA_AROM).fillna(0.0).values - wt_aa.map(AA_AROM).fillna(0.0).values
    X = np.column_stack([
        df["cn_8A"].values,
        df["d_volume"].values,
        df["d_hydropathy"].values,
        df["plddt"].values,
        d_charge,
        (wt_aa == "P").astype(np.float64).values,
        (mt_aa == "P").astype(np.float64).values,
        (wt_aa == "G").astype(np.float64).values,
        (mt_aa == "G").astype(np.float64).values,
        d_arom,
    ]).astype(np.float64)
    y = df["y_true"].values.astype(np.float64)
    names = ["cn_8A", "d_vol", "d_hydro", "plddt", "d_chg", "wt_P", "mt_P", "wt_G", "mt_G", "d_arom"]

    clusters = sorted(df["WT_cluster"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(clusters)
    n_c = len(clusters)
    c_tr = set(clusters[: int(0.47 * n_c)])
    c_sc = set(clusters[int(0.47 * n_c) : int(0.65 * n_c)])
    c_cf = set(clusters[int(0.65 * n_c) : int(0.82 * n_c)])
    c_te = set(clusters[int(0.82 * n_c) :])

    def _sub(mask: np.ndarray, cap: int) -> Tuple[np.ndarray, np.ndarray]:
        idx = np.where(mask)[0]
        if len(idx) > cap:
            idx = rng.choice(idx, size=cap, replace=False)
        return X[idx], y[idx]

    cl = df["WT_cluster"].values
    X_tr, y_tr = _sub(np.isin(cl, list(c_tr)), 2800)
    X_sc, y_sc = _sub(np.isin(cl, list(c_sc)), 1000)
    X_cf, y_cf = _sub(np.isin(cl, list(c_cf)), 1000)
    m_te = np.isin(cl, list(c_te))
    X_te, y_te = X[m_te], y[m_te]
    # Rare stabilizing tail (ddG > +0.5 kcal/mol) as minority OOD/tail slice!
    m_stab = y_te > 0.5
    return {
        "name": "MegaScale_Protein_ddG",
        "feature_names": names,
        "X_tr": X_tr, "y_tr": y_tr,
        "X_sc": X_sc, "y_sc": y_sc,
        "X_cf": X_cf, "y_cf": y_cf,
        "X_te_id": X_te, "y_te_id": y_te,
        "X_te_ood": X_te[m_stab], "y_te_ood": y_te[m_stab],
        "ood_label": "Rare_Stabilizing_Tail",
    }


def run_arm(arm: str, ds: Dict[str, Any], seed: int, device: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    X_tr, y_tr = ds["X_tr"], ds["y_tr"]
    X_sc, y_sc = ds["X_sc"], ds["y_sc"]
    X_cf, y_cf = ds["X_cf"], ds["y_cf"]
    X_id, y_id = ds["X_te_id"], ds["y_te_id"]
    X_ood, y_ood = ds["X_te_ood"], ds["y_te_ood"]
    names = ds["feature_names"]

    if arm == "Crystal_Only":
        X_va = np.vstack([X_sc, X_cf])
        y_va = np.concatenate([y_sc, y_cf])
        sess = SANSession(
            X_tr, y_tr, X_va, y_va,
            feature_names=names,
            strategy={"rich_primitives": True, "enable_prune_replace": True},
            budget=SessionBudget(max_rounds=8, max_wall_seconds=30.0),
            seed=seed,
        )
        sess.run(max_rounds=8)
        p_id = sess.predict(X_id).mean
        p_ood = sess.predict(X_ood).mean
        return {
            "id_rmse": _rmse(y_id, p_id),
            "id_r2": _r2(y_id, p_id),
            "ood_rmse": _rmse(y_ood, p_ood),
            "crystal_id_rmse": _rmse(y_id, p_id),
            "crystal_ood_rmse": _rmse(y_ood, p_ood),
            "n_crystal": len(sess.active_features),
            "fluid_alpha": 0.0,
            "final_width": 0,
            "wall_s": time.perf_counter() - t0,
        }

    cfg_kw: Dict[str, Any] = dict(
        max_rounds=4,
        fluid_epochs_per_round=75,
        fluid_hidden_dim=64,
        rich_primitives=True,
        device=device,
        seed=seed,
    )
    if arm == "Flat_Bidirectional":
        cfg_kw.update(progressive_primitive_ladder=False, adaptive_fluid_width=False, crystal_ridge_alpha=1e-2)
    elif arm == "Staged_Ladder":
        cfg_kw.update(progressive_primitive_ladder=True, adaptive_fluid_width=True, crystal_ridge_alpha=1e-2)
    elif arm == "Staged_Imbalanced_During":
        cfg_kw.update(progressive_primitive_ladder=True, adaptive_fluid_width=True, crystal_ridge_alpha=100.0)
    elif arm == "Staged_Adaptive_Ridge":
        cfg_kw.update(
            progressive_primitive_ladder=True,
            adaptive_fluid_width=True,
            crystal_ridge_alpha=1e-2,
            adaptive_crystal_ridge=True,
        )
    elif arm == "Staged_FinalReadout_Damped":
        cfg_kw.update(progressive_primitive_ladder=True, adaptive_fluid_width=True, crystal_ridge_alpha=1e-2)
    else:
        raise ValueError(arm)

    br = BidirectionalResidualAbstractor(
        X_tr, y_tr, X_sc, y_sc, X_cf, y_cf,
        feature_names=names,
        config=BidirectionalConfig(**cfg_kw),
    )
    rep = br.fit()
    p_id, pc_id, pf_id = br.predict_components(X_id)
    p_ood, pc_ood, pf_ood = br.predict_components(X_ood)
    alpha_out = float(rep.final_fluid_alpha)

    if arm == "Staged_FinalReadout_Damped":
        # Post-extraction only: tune Crystal shrinkage gamma in [0.75, 1.0] + alpha on val_screen,
        # keep ONLY if it strictly improves untouched val_confirm MSE (zero leakage)!
        c_mean = float(np.mean(y_tr))
        _, pc_sc, _ = br.predict_components(X_sc)
        _, pc_cf, _ = br.predict_components(X_cf)
        gf_sc = br._fluid.predict_raw(X_sc, br._eval_specs_matrix) if br._fluid.retained else np.zeros_like(pc_sc)
        gf_cf = br._fluid.predict_raw(X_cf, br._eval_specs_matrix) if br._fluid.retained else np.zeros_like(pc_cf)
        gf_id = br._fluid.predict_raw(X_id, br._eval_specs_matrix) if br._fluid.retained else np.zeros_like(pc_id)
        gf_ood = br._fluid.predict_raw(X_ood, br._eval_specs_matrix) if br._fluid.retained else np.zeros_like(pc_ood)

        best_sc = float("inf")
        best_ga = (1.0, alpha_out)
        for gam in (0.75, 0.85, 0.92, 0.96, 1.0):
            fc_g_sc = c_mean + gam * (pc_sc - c_mean)
            a_g = fit_kantorovich_fluid_alpha(y_sc, fc_g_sc, gf_sc) if br._fluid.retained else 0.0
            mse_sc = float(np.mean((y_sc - (fc_g_sc + a_g * gf_sc)) ** 2))
            if mse_sc < best_sc:
                best_sc = mse_sc
                best_ga = (gam, a_g)
        gam_star, a_star = best_ga
        base_cf_mse = float(np.mean((y_cf - (pc_cf + alpha_out * gf_cf)) ** 2))
        new_cf_mse = float(np.mean((y_cf - (c_mean + gam_star * (pc_cf - c_mean) + a_star * gf_cf)) ** 2))
        if new_cf_mse < base_cf_mse - 1e-6:
            p_id = c_mean + gam_star * (pc_id - c_mean) + a_star * gf_id
            p_ood = c_mean + gam_star * (pc_ood - c_mean) + a_star * gf_ood
            alpha_out = float(a_star)

    final_w = rep.rounds[-1].fluid_hidden_dim_used if rep.rounds else 0
    return {
        "id_rmse": _rmse(y_id, p_id),
        "id_r2": _r2(y_id, p_id),
        "ood_rmse": _rmse(y_ood, p_ood),
        "crystal_id_rmse": _rmse(y_id, pc_id),
        "crystal_ood_rmse": _rmse(y_ood, pc_ood),
        "n_crystal": len(br.active_features),
        "fluid_alpha": alpha_out,
        "final_width": int(final_w),
        "wall_s": time.perf_counter() - t0,
    }


def main() -> int:
    gpu = assess_gpu_headroom(neural_residue_mode="auto", emit_warning=False)
    device = gpu.device if gpu.should_enable_neural_residue else "cpu"
    print(f"=== Real Science Head-to-Head Benchmark (device={device}, gpu={gpu.gpu_name}) ===", flush=True)

    loaders = [load_sparc_dataset, load_pantheon_dataset, load_esol_dataset, load_megascale_dataset]
    arms = [
        "Crystal_Only",
        "Flat_Bidirectional",
        "Staged_Ladder",
        "Staged_Adaptive_Ridge",
        "Staged_Imbalanced_During",
        "Staged_FinalReadout_Damped",
    ]
    seeds = [42, 43, 44]
    summary: Dict[str, Any] = {"device": device, "gpu_name": gpu.gpu_name, "seeds": seeds, "datasets": {}}

    for loader in loaders:
        ds0 = loader(seeds[0])
        ds_name = ds0["name"]
        ood_lbl = ds0["ood_label"]
        print(f"\n--- {ds_name} (n_tr={len(ds0['y_tr'])}, n_id={len(ds0['y_te_id'])}, n_ood[{ood_lbl}]={len(ds0['y_te_ood'])}) ---", flush=True)
        summary["datasets"][ds_name] = {"ood_label": ood_lbl, "arms": {}}
        for arm in arms:
            runs = []
            for sd in seeds:
                ds = loader(sd)
                runs.append(run_arm(arm, ds, sd, device))
            agg = {
                k: round(float(np.mean([r[k] for r in runs])), 4)
                for k in ("id_rmse", "id_r2", "ood_rmse", "crystal_id_rmse", "crystal_ood_rmse", "n_crystal", "fluid_alpha", "final_width", "wall_s")
            }
            summary["datasets"][ds_name]["arms"][arm] = agg
            print(
                f"  {arm:27s} | ID RMSE={agg['id_rmse']:.4f} (R2={agg['id_r2']:.4f}) | "
                f"{ood_lbl}={agg['ood_rmse']:.4f} | Crystal_OOD={agg['crystal_ood_rmse']:.4f} | "
                f"k={agg['n_crystal']:.1f} | a*={agg['fluid_alpha']:.2f} | w={agg['final_width']:.0f} | {agg['wall_s']:.2f}s",
                flush=True,
            )

    out_path = REPO_ROOT / "results" / "science_head_to_head_ladder_imbalance.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full JSON -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
