#!/usr/bin/env python3
"""
Cross-Scale Physics-to-Biology Generating-System Bridge Benchmark.

Directly validates:
  1. Astra's "Next Discriminating Test" (origin/rsgl-replicated-graph-injection
     @ 12f4c3a8, Gemini.md):
       Fix ONE single discrete unitary tight-binding lattice (t=1, a=1).
       Estimate hopping t_hat ONLY from 3 low-k 1D wavepacket group velocities.
       Freeze t_hat with ZERO refitting and predict TWO unseen observables:
         (a) Steep-barrier tunneling transmission across widths w=2..6 and
             heights V=2,4,6 (lattice dispersion vs. continuum Schrodinger).
         (b) 2D off-axis angular group-velocity anisotropy along
             theta = 0, 22.5, 45 deg at high momentum k=1.8.

  2. F58 Real-Biology Multi-Level Mechanistic Closure & Minimal Seam Split
     on REAL Tsuboyama et al. (2023) MegaScale Protein Folding Stability
     (51,545 measured variants across 51 domains, with strict held-out-domain
     split + real 3D PDB 8-Angstrom C-alpha contact number as ONE minimal seam
     variable + dual-protease trypsin/chymotrypsin sign-flip audit).

  3. F57 Real-Biology Kaleidoscope Reflection vs. Mirage Audit on REAL
     E. coli K-12 genome (4.64 Mbp):
       Native 1-body base balance vs. Dual Fourier Period-3 codon reflection
       and ~10.5 bp AA/TT B-DNA helical reflection, audited against matched
       base-shuffled nulls and a 3x mirrored kaleidoscope mirage control.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats


# =============================================================================
# TEST 1: ASTRA'S SINGLE-WORLD ZERO-REFIT CROSS-OBSERVABLE LOCK
# =============================================================================

def run_unified_lattice_zero_refit_test() -> Dict:
    """
    Single unified tight-binding lattice:
      H_1D: H_{j,j} = 2*t_true + V_j, H_{j,j+1} = -t_true
      Exact dispersion: E(k) = 2*t_true*(1 - cos(k)), v_g(k) = 2*t_true*sin(k).
    """
    t_true = 1.0

    # --- Step A: Calibrate t_hat ONLY from 3 low-k free 1D wavepackets ---
    L1 = 160
    H1 = np.zeros((L1, L1), dtype=np.float64)
    for j in range(L1):
        H1[j, j] = 2.0 * t_true
        if j + 1 < L1:
            H1[j, j + 1] = -t_true
            H1[j + 1, j] = -t_true
    evals1, evecs1 = np.linalg.eigh(H1)
    xs = np.arange(L1, dtype=np.float64)

    cal_ks = [0.25, 0.50, 0.75]
    cal_vgs = []
    T_cal = 12.0
    for k0 in cal_ks:
        psi0 = np.exp(-0.5 * ((xs - 40.0) / 8.0) ** 2) * np.exp(1j * k0 * xs)
        psi0 /= np.linalg.norm(psi0)
        c0 = evecs1.T @ psi0
        psiT = evecs1 @ (np.exp(-1j * evals1 * T_cal) * c0)
        x0 = float(np.sum(xs * np.abs(psi0) ** 2))
        xT = float(np.sum(xs * np.abs(psiT) ** 2))
        vg_obs = (xT - x0) / T_cal
        cal_vgs.append(vg_obs)

    # Fit single scalar t_hat via least squares: v_g(k) = 2 * t_hat * sin(k)
    sins = np.sin(cal_ks)
    t_hat = float(np.dot(cal_vgs, 2.0 * sins) / np.dot(2.0 * sins, 2.0 * sins))
    # Continuum effective mass match at low k: E(k) ≈ t_hat * k^2 => v_g(k) = 2 * t_hat * k

    # --- Step B1: ZERO-REFIT Prediction of Steep-Barrier Tunneling ---
    # Exact stationary scattering transmission T(w, V) on the SAME tight-binding lattice
    # via exact 2x2 transfer matrix at E = 2*t_true*(1 - cos(k_in)), k_in = 0.8
    k_in = 0.8
    E_in = 2.0 * t_true * (1.0 - math.cos(k_in))

    def exact_lattice_transmission(V: float, w: int) -> float:
        # Transfer matrix across w barrier sites of potential V at energy E_in:
        # -t*(psi_{j+1} + psi_{j-1}) + (2t + V)*psi_j = E*psi_j
        # => psi_{j+1} = ((2t + V - E)/t) * psi_j - psi_{j-1}
        alpha = (2.0 * t_true + V - E_in) / t_true
        M = np.array([[alpha, -1.0], [1.0, 0.0]], dtype=np.complex128)
        Mw = np.linalg.matrix_power(M, w)
        # Match left: psi_0 = 1 + r, psi_{-1} = e^{-ik} + r e^{ik}
        # Match right: psi_{w+1} = t_amp e^{ik(w+1)}, psi_w = t_amp e^{ikw}
        # [psi_{w}, psi_{w-1}]^T = Mw [psi_0, psi_{-1}]^T -> shift by 1:
        # psi_1 = alpha psi_0 - psi_{-1}; after w steps we map [psi_1, psi_0] -> [psi_{w+1}, psi_w]
        # Equivalently: [psi_{w+1}, psi_w] = Mw @ [psi_1, psi_0] where barrier sits at j=1..w!
        # Free site j=0: psi_0 = 1 + r; free site j=-1: psi_{-1} = e^{-ik} + r e^{ik}
        # Site j=0 equation (free): psi_1 = (2 - E/t)*psi_0 - psi_{-1} = 2 cos(k) psi_0 - psi_{-1}
        # => psi_1 = e^{ik} + r e^{-ik}!
        # So [psi_{w+1}, psi_w] = Mw @ [e^{ik} + r e^{-ik}, 1 + r]
        # Right outgoing wave: psi_{w+1} = e^{ik} psi_w => (Mw[0] - e^{ik} Mw[1]) @ [e^{ik} + r e^{-ik}, 1 + r] = 0
        e_p = np.exp(1j * k_in)
        e_m = np.exp(-1j * k_in)
        v_in = Mw @ np.array([e_p, 1.0])
        v_ref = Mw @ np.array([e_m, 1.0])
        # Outgoing condition: (v_in[0] + r*v_ref[0]) = e_p * (v_in[1] + r*v_ref[1])
        r = -(v_in[0] - e_p * v_in[1]) / (v_ref[0] - e_p * v_ref[1])
        return float(1.0 - abs(r) ** 2)

    tunnel_rows = []
    lat_errs = []
    cont_errs = []
    for V in (2.0, 4.0, 6.0):
        # Measure exact decay slope kappa_obs from log(T(w)) over w=2..6
        ws = np.array([2, 3, 4, 5, 6], dtype=float)
        Ts = np.array([exact_lattice_transmission(V, int(w)) for w in ws])
        # Slope of -0.5 * ln(T) vs w (asymptotic WKB/evanescent decay rate kappa)
        kappa_obs = float(-0.5 * np.polyfit(ws, np.log(Ts), 1)[0])
        # ZERO-REFIT lattice prediction using ONLY frozen t_hat:
        E_hat = 2.0 * t_hat * (1.0 - math.cos(k_in))
        kappa_pred_lat = float(math.acosh(1.0 + (V - E_hat) / (2.0 * t_hat)))
        # ZERO-REFIT continuum Schrodinger prediction using ONLY frozen t_hat:
        kappa_pred_cont = float(math.sqrt((V - E_hat) / t_hat))
        lat_errs.append(abs(kappa_pred_lat - kappa_obs))
        cont_errs.append(abs(kappa_pred_cont - kappa_obs))
        tunnel_rows.append({
            "V": V,
            "T_w2": round(float(Ts[0]), 6),
            "T_w6": float(Ts[-1]),
            "kappa_obs_exact": round(kappa_obs, 5),
            "kappa_pred_lattice_zero_refit": round(kappa_pred_lat, 5),
            "kappa_pred_continuum_zero_refit": round(kappa_pred_cont, 5),
            "abs_err_lattice": round(abs(kappa_pred_lat - kappa_obs), 5),
            "abs_err_continuum": round(abs(kappa_pred_cont - kappa_obs), 5),
        })

    # --- Step B2: ZERO-REFIT Prediction of 2D Off-Axis Angular Dispersion ---
    # Exact 2D separable tight-binding unitary evolution (Nx=Ny=100, exact product of 1D expm!)
    # Because H_2D = H_x ⊗ I + I ⊗ H_y commutes cleanly, exact 2D expm = expm(-i H_x T) ⊗ expm(-i H_y T)!
    L2 = 100
    H2_1d = np.zeros((L2, L2), dtype=np.float64)
    for j in range(L2):
        H2_1d[j, j] = 2.0 * t_true
        if j + 1 < L2:
            H2_1d[j, j + 1] = -t_true
            H2_1d[j + 1, j] = -t_true
    ev2, ec2 = np.linalg.eigh(H2_1d)
    T_2d = 10.0
    U_1d = ec2 @ np.diag(np.exp(-1j * ev2 * T_2d)) @ ec2.T
    g2 = np.arange(L2, dtype=np.float64)

    k_high = 1.8  # high momentum where lattice anisotropy bends away from circle!
    angle_rows = []
    aniso_lat_errs = []
    aniso_iso_errs = []
    for deg in (0.0, 22.5, 45.0):
        th = math.radians(deg)
        kx = k_high * math.cos(th)
        ky = k_high * math.sin(th)
        # Separable 2D Gaussian wavepacket at (30, 30)
        px0 = np.exp(-0.5 * ((g2 - 30.0) / 6.0) ** 2) * np.exp(1j * kx * g2)
        px0 /= np.linalg.norm(px0)
        py0 = np.exp(-0.5 * ((g2 - 30.0) / 6.0) ** 2) * np.exp(1j * ky * g2)
        py0 /= np.linalg.norm(py0)
        pxT = U_1d @ px0
        pyT = U_1d @ py0
        vx_obs = float((np.sum(g2 * np.abs(pxT) ** 2) - np.sum(g2 * np.abs(px0) ** 2)) / T_2d)
        vy_obs = float((np.sum(g2 * np.abs(pyT) ** 2) - np.sum(g2 * np.abs(py0) ** 2)) / T_2d)
        v_obs = math.hypot(vx_obs, vy_obs)
        # ZERO-REFIT lattice prediction using ONLY frozen t_hat:
        v_pred_lat = 2.0 * t_hat * math.hypot(math.sin(kx), math.sin(ky))
        # ZERO-REFIT isotropic continuum prediction (v = 2 * t_hat * k):
        v_pred_iso = 2.0 * t_hat * k_high
        aniso_lat_errs.append(abs(v_pred_lat - v_obs))
        aniso_iso_errs.append(abs(v_pred_iso - v_obs))
        angle_rows.append({
            "angle_deg": deg,
            "v_obs_exact_2d": round(v_obs, 5),
            "v_pred_lattice_zero_refit": round(v_pred_lat, 5),
            "v_pred_isotropic_continuum": round(v_pred_iso, 5),
            "abs_err_lattice": round(abs(v_pred_lat - v_obs), 5),
            "abs_err_continuum": round(abs(v_pred_iso - v_obs), 5),
        })

    return {
        "t_true": t_true,
        "t_hat_from_low_k_only": round(t_hat, 6),
        "t_calibration_rel_err": round(abs(t_hat - t_true) / t_true, 6),
        "tunneling_zero_refit": tunnel_rows,
        "tunneling_mae_lattice": round(float(np.mean(lat_errs)), 5),
        "tunneling_mae_continuum": round(float(np.mean(cont_errs)), 5),
        "anisotropy_2d_k1p8_zero_refit": angle_rows,
        "anisotropy_mae_lattice": round(float(np.mean(aniso_lat_errs)), 5),
        "anisotropy_mae_continuum": round(float(np.mean(aniso_iso_errs)), 5),
    }


# =============================================================================
# TEST 2: REAL BIOLOGY F58 MULTI-LEVEL CLOSURE ON TSUBOYAMA MEGASCALE (51k)
# =============================================================================

def parse_pdb_ca_contacts(pdb_path: Path, cutoff: float = 8.0) -> Dict[int, int]:
    """Parse exact 3D C-alpha neighbor contact count within `cutoff` Angstroms per 1-based residue index."""
    coords = []
    res_indices = []
    seen = set()
    with open(pdb_path, "r") as f:
        for line in f:
            if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
                resseq = int(line[22:26].strip())
                if resseq in seen:
                    continue
                seen.add(resseq)
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                coords.append((x, y, z))
                res_indices.append(resseq)
    if not coords:
        return {}
    arr = np.array(coords, dtype=np.float64)
    dists = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=-1)
    # Count neighbors within cutoff excluding self
    counts = np.sum((dists <= cutoff) & (dists > 0.1), axis=1)
    # Map 1-based sequential position (MegaScale mut_type uses 1-based aa_seq position)
    return {pos + 1: int(cnt) for pos, cnt in enumerate(counts)}


def run_megascale_f58_multilevel_closure() -> Dict:
    """
    Real-biology F58 test on Tsuboyama MegaScale (51,545 measured single mutants
    across 51 domains):
      - Flat Level-1 abstraction: substitution identity `WT_aa -> MUT_aa` alone
      - Minimal 3D Seam Split: `WT_aa -> MUT_aa` + ONE minimal structural seam
        variable (exact 3D C-alpha 8A contact burial from the domain's PDB!)
      - Strict unseen-domain 5-fold cross-validation (ZERO domain leakage!)
      - Dual-protease (trypsin + chymotrypsin) Downward Context Sign-Flip Audit!
    """
    data_dir = Path("/home/agy/.gemini/antigravity-cli/scratch/protein_stability_data")
    df = pd.read_parquet(data_dir / "megascale_test0.parquet")
    pdb_dir = data_dir / "megascale_pdbs"

    # Build lookup of available PDBs
    pdb_files = {}
    if pdb_dir.exists():
        for p in pdb_dir.rglob("*.pdb"):
            pdb_files[p.name] = p
            pdb_files[p.stem] = p

    # Parse substitution (wt_aa, pos, mut_aa) and match 3D C-alpha contacts
    contacts_cache: Dict[str, Dict[int, int]] = {}
    rows = []
    for wt_name, sub in df.groupby("WT_name"):
        pdb_path = pdb_files.get(wt_name) or pdb_files.get(wt_name.replace(".pdb", ""))
        if pdb_path is None:
            continue
        if wt_name not in contacts_cache:
            contacts_cache[wt_name] = parse_pdb_ca_contacts(pdb_path, cutoff=8.0)
        cmap = contacts_cache[wt_name]
        if not cmap:
            continue
        for rec in sub[["mut_type", "ddG_ML", "deltaG_t", "deltaG_c", "WT_name"]].itertuples(index=False):
            m = str(rec.mut_type)
            if len(m) < 3 or ":" in m or not np.isfinite(rec.ddG_ML):
                continue
            wt_aa = m[0]
            mut_aa = m[-1]
            try:
                pos = int(m[1:-1])
            except ValueError:
                continue
            if pos not in cmap:
                continue
            rows.append((
                wt_name,
                f"{wt_aa}->{mut_aa}",
                wt_aa,
                mut_aa,
                cmap[pos],
                float(rec.ddG_ML),
                float(rec.deltaG_t) if np.isfinite(rec.deltaG_t) else np.nan,
                float(rec.deltaG_c) if np.isfinite(rec.deltaG_c) else np.nan,
            ))

    mdf = pd.DataFrame(
        rows,
        columns=["wt_name", "sub_pair", "wt_aa", "mut_aa", "ca_contacts_8a", "ddg", "dg_t", "dg_c"],
    )

    # Strict 5-fold UNSEEN-DOMAIN cross-validation (no domain shared between train & test!)
    domains = sorted(mdf["wt_name"].unique())
    rng = np.random.default_rng(42)
    dom_perm = rng.permutation(domains)
    folds = np.array_split(dom_perm, 5)

    y_true_all = []
    pred_flat_all = []
    pred_seam_linear_all = []
    pred_seam_inter_all = []

    # Hydrophobicity (Kyte-Doolittle) minimal biophysical axis for interaction
    kd = {
        "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
        "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
        "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
    }
    mdf["wt_hydro"] = mdf["wt_aa"].map(kd).fillna(0.0)
    mdf["mut_hydro"] = mdf["mut_aa"].map(kd).fillna(0.0)
    mdf["d_hydro"] = mdf["mut_hydro"] - mdf["wt_hydro"]

    for test_doms in folds:
        test_set = set(test_doms)
        tr = mdf[~mdf["wt_name"].isin(test_set)]
        te = mdf[mdf["wt_name"].isin(test_set)]

        # Model 1 (Flat Level-1): substitution identity `WT_aa -> MUT_aa` mean ONLY
        g_mean = float(tr["ddg"].mean())
        sub_means = tr.groupby("sub_pair")["ddg"].mean().to_dict()
        p_flat = te["sub_pair"].map(sub_means).fillna(g_mean).to_numpy()

        # Model 2 (Minimal Seam Split - Additive 1-var): Flat + 3D C-alpha 8A burial
        tr_flat = tr["sub_pair"].map(sub_means).fillna(g_mean).to_numpy()
        X_tr_lin = np.column_stack([np.ones(len(tr)), tr_flat, tr["ca_contacts_8a"].to_numpy()])
        beta_lin, _, _, _ = np.linalg.lstsq(X_tr_lin, tr["ddg"].to_numpy(), rcond=None)
        X_te_lin = np.column_stack([np.ones(len(te)), p_flat, te["ca_contacts_8a"].to_numpy()])
        p_lin = X_te_lin @ beta_lin

        # Model 3 (Minimal Seam Split - Gated Interaction): Flat x 3D burial + burial x Δhydrophobicity
        c_tr = tr["ca_contacts_8a"].to_numpy()
        c_te = te["ca_contacts_8a"].to_numpy()
        X_tr_int = np.column_stack([
            np.ones(len(tr)),
            tr_flat,
            c_tr,
            tr_flat * c_tr,
            c_tr * tr["wt_hydro"].to_numpy(),
            c_tr * tr["d_hydro"].to_numpy(),
        ])
        beta_int, _, _, _ = np.linalg.lstsq(X_tr_int, tr["ddg"].to_numpy(), rcond=None)
        X_te_int = np.column_stack([
            np.ones(len(te)),
            p_flat,
            c_te,
            p_flat * c_te,
            c_te * te["wt_hydro"].to_numpy(),
            c_te * te["d_hydro"].to_numpy(),
        ])
        p_int = X_te_int @ beta_int

        y_true_all.append(te["ddg"].to_numpy())
        pred_flat_all.append(p_flat)
        pred_seam_linear_all.append(p_lin)
        pred_seam_inter_all.append(p_int)

    y = np.concatenate(y_true_all)
    pf = np.concatenate(pred_flat_all)
    pl = np.concatenate(pred_seam_linear_all)
    pi = np.concatenate(pred_seam_inter_all)

    def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        mse = float(np.mean((y_true - y_pred) ** 2))
        var = float(np.var(y_true))
        r2 = 1.0 - mse / var
        r = float(stats.pearsonr(y_true, y_pred)[0])
        # Gaussian predictive bits per variant relative to marginal variance: 0.5*log2(var/mse)
        bits_saved_per_var = 0.5 * math.log2(max(var / max(mse, 1e-12), 1e-12))
        return {
            "r2_unseen_domain": round(r2, 4),
            "pearson_r": round(r, 4),
            "rmse_kcal_mol": round(math.sqrt(mse), 4),
            "bits_saved_per_variant": round(bits_saved_per_var, 4),
        }

    m_flat = metrics(y, pf)
    m_lin = metrics(y, pl)
    m_int = metrics(y, pi)

    # --- Downward Context Sign-Flip Audit (F58c) ---
    # For each substitution type (WT_aa -> MUT_aa) with >= 30 observations,
    # check if the EXACT same substitution BOTH strongly stabilizes (ddG >= +0.5)
    # AND strongly destabilizes (ddG <= -1.0) depending on 3D structural context!
    n_sub_types_30 = 0
    n_sign_flipping = 0
    burial_flip_examples = []
    for sp, grp in mdf.groupby("sub_pair"):
        if len(grp) < 30:
            continue
        n_sub_types_30 += 1
        hi = grp[grp["ddg"] >= 0.5]
        lo = grp[grp["ddg"] <= -1.0]
        if len(hi) >= 3 and len(lo) >= 3:
            n_sign_flipping += 1
            burial_flip_examples.append({
                "sub_pair": sp,
                "n_total": int(len(grp)),
                "n_stab_ge_0p5": int(len(hi)),
                "n_destab_le_m1p0": int(len(lo)),
                "mean_burial_stab": round(float(hi["ca_contacts_8a"].mean()), 2),
                "mean_burial_destab": round(float(lo["ca_contacts_8a"].mean()), 2),
            })
    burial_flip_examples.sort(key=lambda d: d["n_stab_ge_0p5"] + d["n_destab_le_m1p0"], reverse=True)

    # Check burial separation between stabilizing vs destabilizing instances of the SAME substitution
    stab_burials = [e["mean_burial_stab"] for e in burial_flip_examples]
    destab_burials = [e["mean_burial_destab"] for e in burial_flip_examples]
    t_burial, p_burial = stats.ttest_rel(destab_burials, stab_burials) if len(stab_burials) >= 5 else (0.0, 1.0)

    # Dual-protease agreement check (trypsin vs chymotrypsin on matched subset)
    both = mdf.dropna(subset=["dg_t", "dg_c"])
    r_protease = float(stats.pearsonr(both["dg_t"], both["dg_c"])[0]) if len(both) > 10 else float("nan")

    return {
        "n_domains_matched_with_pdb": int(mdf["wt_name"].nunique()),
        "n_variants_evaluated": int(len(mdf)),
        "trypsin_vs_chymotrypsin_r": round(r_protease, 4),
        "flat_level1_sub_pair_only": m_flat,
        "minimal_seam_plus_3d_burial_linear": m_lin,
        "minimal_seam_plus_3d_burial_gated": m_int,
        "total_mdl_bits_saved_by_1_seam_var": round(
            (m_int["bits_saved_per_variant"] - m_flat["bits_saved_per_variant"]) * len(mdf), 1
        ),
        "downward_context_sign_flip_audit": {
            "sub_types_with_ge_30_obs": n_sub_types_30,
            "sub_types_flipping_sign_ge_0p5_and_le_m1p0": n_sign_flipping,
            "fraction_sign_flipping": round(n_sign_flipping / max(n_sub_types_30, 1), 4),
            "mean_burial_when_stabilizing": round(float(np.mean(stab_burials)), 2) if stab_burials else None,
            "mean_burial_when_destabilizing": round(float(np.mean(destab_burials)), 2) if destab_burials else None,
            "paired_t_burial_diff": round(float(t_burial), 3),
            "paired_p_burial_diff": float(p_burial),
            "top_3_examples": burial_flip_examples[:3],
        },
    }


# =============================================================================
# TEST 3: REAL BIOLOGY F57 KALEIDOSCOPE AUDIT ON E. COLI K-12 GENOME
# =============================================================================

def run_ecoli_f57_kaleidoscope_audit() -> Dict:
    """
    Real-biology F57 Kaleidoscope Reflection vs. Mirage test on E. coli K-12:
      - Native 1-body base frequencies (~25% each — flat in native view!)
      - Dual Fourier Algorithmic Reflection across 200 independent 10-kb windows:
          (a) Exact period-3 codon generating-system reflection (f = 1/3 bp^-1)
          (b) ~10.5 bp AA/TT B-DNA helical supercoiling reflection (10.0-11.5 bp)
      - Matched base-shuffled null (same 1-body base composition, destroys reflections!)
      - Kaleidoscope Mirage control: repeating 3x copies of 1/3 of windows inflates
        naive z-score by sqrt(3) with ZERO new independent biological information!
    """
    fasta_path = Path("/home/agy/.gemini/antigravity-cli/scratch/genomics_data/ecoli_k12.fasta")
    seq_parts = []
    with open(fasta_path, "r") as f:
        for line in f:
            if not line.startswith(">"):
                seq_parts.append(line.strip().upper())
    seq = "".join(seq_parts)
    n_bp = len(seq)

    # Native 1-body base composition
    counts = {b: seq.count(b) for b in "ACGT"}
    total_acgt = sum(counts.values())
    base_freqs = {b: round(counts[b] / total_acgt, 4) for b in "ACGT"}

    # Encode 200 non-overlapping 10,000-bp windows (2.0 Mbp)
    W = 10000
    n_win = min(200, n_bp // W)
    rng = np.random.default_rng(123)

    # Precompute exact FFT indices for period 3.0 bp and helical band 10.0..11.5 bp
    freqs = np.fft.rfftfreq(W, d=1.0)
    idx_p3 = int(np.argmin(np.abs(freqs - 1.0 / 3.0)))
    band_bg_p3 = (freqs > 0.25) & (freqs < 0.42) & (np.abs(freqs - 1.0 / 3.0) > 0.01)
    band_helix = (freqs >= 1.0 / 11.5) & (freqs <= 1.0 / 10.0)
    band_bg_helix = (freqs >= 0.05) & (freqs <= 0.16) & (~band_helix)

    def window_scores(chunk: str) -> Tuple[float, float]:
        arr = np.frombuffer(chunk.encode("ascii"), dtype=np.uint8)
        # Sum power spectra of 4 nucleotide indicator channels (standard Voss FFT!)
        spec_sum = np.zeros(len(freqs), dtype=np.float64)
        for ch in (ord("A"), ord("C"), ord("G"), ord("T")):
            x = (arr == ch).astype(np.float64)
            x -= x.mean()
            spec_sum += np.abs(np.fft.rfft(x)) ** 2
        p3_snr = float(spec_sum[idx_p3] / np.mean(spec_sum[band_bg_p3]))

        # AA/TT dinucleotide indicator for B-DNA helical curvature (~10.5 bp)
        aa_tt = (((arr[:-1] == ord("A")) & (arr[1:] == ord("A"))) |
                 ((arr[:-1] == ord("T")) & (arr[1:] == ord("T")))).astype(np.float64)
        aa_tt -= aa_tt.mean()
        s_aa = np.abs(np.fft.rfft(aa_tt, n=W)) ** 2
        helix_snr = float(np.mean(s_aa[band_helix]) / np.mean(s_aa[band_bg_helix]))
        return p3_snr, helix_snr

    real_p3, real_hx = [], []
    null_p3, null_hx = [], []
    for i in range(n_win):
        chunk = seq[i * W : (i + 1) * W]
        p3, hx = window_scores(chunk)
        real_p3.append(p3)
        real_hx.append(hx)
        # Matched base-shuffled null (EXACT same native 1-body composition!)
        shuf_arr = np.frombuffer(chunk.encode("ascii"), dtype=np.uint8).copy()
        rng.shuffle(shuf_arr)
        np3, nhx = window_scores(shuf_arr.tobytes().decode("ascii"))
        null_p3.append(np3)
        null_hx.append(nhx)

    real_p3 = np.array(real_p3)
    real_hx = np.array(real_hx)
    null_p3 = np.array(null_p3)
    null_hx = np.array(null_hx)

    t_p3, p_p3 = stats.ttest_ind(real_p3, null_p3, equal_var=False)
    t_hx, p_hx = stats.ttest_ind(real_hx, null_hx, equal_var=False)

    # Kaleidoscope Mirage control: take first 66 windows, mirror-repeat 3x -> 198 "windows"
    sub66 = real_hx[:66]
    t_66 = float(stats.ttest_1samp(sub66, 1.0)[0])
    mirage_198 = np.tile(sub66, 3)
    t_mirage = float(stats.ttest_1samp(mirage_198, 1.0)[0])

    return {
        "genome_length_bp": n_bp,
        "native_1body_base_freqs": base_freqs,
        "n_independent_10kb_windows": n_win,
        "period_3_codon_reflection": {
            "real_mean_snr": round(float(real_p3.mean()), 3),
            "shuffled_null_mean_snr": round(float(null_p3.mean()), 3),
            "welch_t": round(float(t_p3), 2),
            "p_value": float(p_p3),
        },
        "helical_10p5bp_aatt_reflection": {
            "real_mean_snr": round(float(real_hx.mean()), 4),
            "shuffled_null_mean_snr": round(float(null_hx.mean()), 4),
            "welch_t": round(float(t_hx), 2),
            "p_value": float(p_hx),
        },
        "kaleidoscope_mirage_3x_echo_control": {
            "true_66_windows_t": round(t_66, 2),
            "mirrored_3x_naive_t": round(t_mirage, 2),
            "inflation_ratio_vs_sqrt3": round(t_mirage / max(t_66, 1e-9), 4),
            "expected_sqrt3": round(math.sqrt(3.0), 4),
        },
    }


def main() -> None:
    print("=== 1. ASTRA'S UNIFIED-WORLD ZERO-REFIT CROSS-OBSERVABLE LOCK ===")
    t1 = run_unified_lattice_zero_refit_test()
    print(f"  Calibrated t_hat (3 low-k velocities only) = {t1['t_hat_from_low_k_only']} (true=1.0, rel_err={t1['t_calibration_rel_err']:.2e})")
    print(f"  Zero-refit Tunneling MAE:  Lattice={t1['tunneling_mae_lattice']} vs Continuum={t1['tunneling_mae_continuum']} ({t1['tunneling_mae_continuum']/max(t1['tunneling_mae_lattice'],1e-9):.1f}x better!)")
    for r in t1["tunneling_zero_refit"]:
        print(f"    V={r['V']}: kappa_obs={r['kappa_obs_exact']}, lat_pred={r['kappa_pred_lattice_zero_refit']} (err={r['abs_err_lattice']}), cont_pred={r['kappa_pred_continuum_zero_refit']} (err={r['abs_err_continuum']})")
    print(f"  Zero-refit 2D Anisotropy MAE (k=1.8): Lattice={t1['anisotropy_mae_lattice']} vs Continuum={t1['anisotropy_mae_continuum']} ({t1['anisotropy_mae_continuum']/max(t1['anisotropy_mae_lattice'],1e-9):.1f}x better!)")
    for r in t1["anisotropy_2d_k1p8_zero_refit"]:
        print(f"    theta={r['angle_deg']:4.1f} deg: v_obs={r['v_obs_exact_2d']}, lat_pred={r['v_pred_lattice_zero_refit']}, iso_pred={r['v_pred_isotropic_continuum']}")

    print("\n=== 2. REAL BIOLOGY F58: MEGASCALE MULTI-LEVEL CLOSURE & SEAM SPLIT ===")
    t2 = run_megascale_f58_multilevel_closure()
    print(f"  Matched {t2['n_variants_evaluated']} variants across {t2['n_domains_matched_with_pdb']} domains (trypsin vs chymotrypsin r={t2['trypsin_vs_chymotrypsin_r']})")
    print(f"  Flat Level-1 (sub_pair only):        unseen-domain R2={t2['flat_level1_sub_pair_only']['r2_unseen_domain']}, RMSE={t2['flat_level1_sub_pair_only']['rmse_kcal_mol']} kcal/mol")
    print(f"  + 1 Minimal Seam (3D burial linear): unseen-domain R2={t2['minimal_seam_plus_3d_burial_linear']['r2_unseen_domain']}, RMSE={t2['minimal_seam_plus_3d_burial_linear']['rmse_kcal_mol']} kcal/mol")
    print(f"  + 1 Minimal Seam (3D burial gated):  unseen-domain R2={t2['minimal_seam_plus_3d_burial_gated']['r2_unseen_domain']}, RMSE={t2['minimal_seam_plus_3d_burial_gated']['rmse_kcal_mol']} kcal/mol (+{t2['total_mdl_bits_saved_by_1_seam_var']} MDL bits!)")
    dc = t2["downward_context_sign_flip_audit"]
    print(f"  Downward Context Sign-Flips: {dc['sub_types_flipping_sign_ge_0p5_and_le_m1p0']}/{dc['sub_types_with_ge_30_obs']} ({dc['fraction_sign_flipping']*100:.1f}%) of substitution types BOTH stabilize (>=+0.5) AND destabilize (<=-1.0)!")
    print(f"  Mean 3D C-alpha contacts: stabilizing={dc['mean_burial_when_stabilizing']} vs destabilizing={dc['mean_burial_when_destabilizing']} (paired t={dc['paired_t_burial_diff']}, p={dc['paired_p_burial_diff']:.3e})")

    print("\n=== 3. REAL BIOLOGY F57: E. COLI K-12 KALEIDOSCOPE REFLECTION VS MIRAGE ===")
    t3 = run_ecoli_f57_kaleidoscope_audit()
    print(f"  Native 1-body base freqs ({t3['genome_length_bp']} bp): {t3['native_1body_base_freqs']}")
    print(f"  Period-3 codon reflection: real SNR={t3['period_3_codon_reflection']['real_mean_snr']} vs null={t3['period_3_codon_reflection']['shuffled_null_mean_snr']} (t={t3['period_3_codon_reflection']['welch_t']}, p={t3['period_3_codon_reflection']['p_value']:.3e})")
    print(f"  10.5 bp helical AA/TT:     real SNR={t3['helical_10p5bp_aatt_reflection']['real_mean_snr']} vs null={t3['helical_10p5bp_aatt_reflection']['shuffled_null_mean_snr']} (t={t3['helical_10p5bp_aatt_reflection']['welch_t']}, p={t3['helical_10p5bp_aatt_reflection']['p_value']:.3e})")
    km = t3["kaleidoscope_mirage_3x_echo_control"]
    print(f"  3x Mirage Control: true t={km['true_66_windows_t']} -> mirrored naive t={km['mirrored_3x_naive_t']} (inflation={km['inflation_ratio_vs_sqrt3']} vs sqrt(3)={km['expected_sqrt3']})")

    out_path = Path(__file__).parent / "multilevel_generating_system_bridge_results.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "astra_unified_lattice_zero_refit": t1,
                "megascale_f58_multilevel_closure": t2,
                "ecoli_f57_kaleidoscope_audit": t3,
            },
            f,
            indent=2,
        )
    print(f"\nSaved JSON -> {out_path}")


if __name__ == "__main__":
    main()
