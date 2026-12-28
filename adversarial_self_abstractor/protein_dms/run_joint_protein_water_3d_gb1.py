"""Joint Total Protein + Water 3D-Voxel Thermodynamics Benchmark on Real Protein G GB1 (2QMT.pdb).

Combines TWO complementary 3D-voxel engines operating in the exact same local `(N, Cα, C)` frame:
  1. **Protein 3D-Voxel Conformational Thermodynamics (`autoseed_md.py`, OpenMM CUDA AMBER14/GBNeck2):**
     - Kabsch SE(3) backbone 3D voxels + det-1 local `(N, Cα, C)` side-chain 3D voxels
     - Autoseed 3D local-maxima rotamer basins (zero arbitrary k), residence lifetimes,
       curved-manifold 3D Kozachenko-Leonenko k-NN entropy (`-T ddS_prot_knn`), AND
       **circular-time-shift null-corrected + spatially-gated MIST (`<= 10 A`)**!
  2. **Explicit-Solvent Water 3D-Voxel Thermodynamics (`TFin3D` `CrystalLatticeVoxelNetV3`, strictly read-only!):**
     - Evaluates the pretrained `model_v3_pu_water_md_gist.pt` on `2QMT.pdb` (mapping tertiary fold
       `|j-i| >= 2` to `inter` and local tripeptide `|j-i| <= 1` to `intra`) to get millisecond
       zero-shot explicit-solvent GIST water burial enthalpy (`dd_gist_dH_total`), water ordering
       entropy (`dd_gist_TdS_total`), total water free energy (`dd_gist_dG_total`), and crystal
       packing (`dd_neg_logp_id`)!

Runs three clean, zero-leakage audits against real experimental Olson 2014 GB1 DMS:
  - **Part A:** Zero-shot `TFin3D v3` water + packing audit across ALL 1,045 GB1 single mutations (<2s).
  - **Part B:** Circular-shift null-corrected & spatially-gated MIST contact audit on WT GB1 (1.2 ns)
                + coupled `(backbone + sidechain)` 3D-voxel self-consistency audit on `G-V-G` (2.0 ns).
  - **Part C:** Full folding cycle across **N = 18 diverse real GB1 X->A mutants** (core, helix,
                beta-sheet, surface) comparing:
                  (1) Protein enthalpy alone (`ddH_prot`),
                  (2) Protein 3D-voxel (`ddH_prot - T ddS_prot_knn`),
                  (3) Water 3D-voxel GIST (`TFin3D v3` water & packing),
                  (4) **Joint Total Protein + Water 3D-voxel** (zero-shot + LOO-CV)!

Saves full JSON to `adversarial_self_abstractor/runs/protein_joint_water_3d_gb1/summary.json`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge

_SAN_ROOT = Path(__file__).resolve().parent.parent.parent
_TFIN3D_S2A = Path("/home/agy/.gemini/antigravity-cli/scratch/TFin3D/seq2affinity")
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))
if str(_TFIN3D_S2A) not in sys.path:
    sys.path.insert(0, str(_TFIN3D_S2A))

from adversarial_self_abstractor.autoseed_md import (
    analyze_protein_3d_voxels,
    autoseed_md_basins,
    compute_basin_lifetimes_and_msm,
    compute_local_residue_frame_3d,
    decompose_within_voxel_thermodynamics,
    kabsch_align_trajectory,
    voxelize_trajectory,
)
from adversarial_self_abstractor.protein_dms.run_protein_3d_voxel_md import (
    KBT_300K,
    compute_pdb_contact_map,
    extract_residue_specs,
    load_clean_gb1_modeller,
    load_olson_gb1_singles,
    run_openmm_md,
)

# Strictly read-only imports from TFin3D v3
import gemmi
from crystal_lattice import AA_TO_IDX, BACKBONE_ATOMS, atom_type_id, backbone_frame
from voxel_lattice_model import voxelize_batch_gpu
from voxel_lattice_v3 import CrystalLatticeVoxelNetV3, compute_thermo_scores_v3

AA1_TO_AA3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}


@torch.no_grad()
def evaluate_tfin3d_v3_on_gb1(pdb_path: Path, ckpt_path: Path, olson_dms: dict[str, float], device: torch.device) -> dict:
    """Zero-shot TFin3D v3 (PU-water + explicit-solvent GIST MD distillation) on ALL 1,045 GB1 single mutations.

    Maps folding burial cleanly onto TFin3D v3's bound-vs-unbound frame:
      - `intra` (flag=0): local backbone tripeptide `|j - i| <= 1`
      - `inter` (flag=1): surrounding folded protein shell `|j - i| >= 2`
      - `target_sc` (flag|=2): masked side-chain atoms of residue i
    """
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = CrystalLatticeVoxelNetV3(base_ch=ck.get("base_ch", 24)).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    st = gemmi.read_structure(str(pdb_path))
    m0 = st[0]
    prot_res = []
    all_atoms = []  # (res_pos1, aname, tid, xyz)
    for ch in m0:
        for res in ch:
            if res.name not in AA_TO_IDX:
                continue
            pos1 = len(prot_res) + 1
            amap = {}
            for a in res:
                if a.altloc not in ("\0", " ", "A"):
                    continue
                if a.name in amap:
                    continue
                amap[a.name] = a
                tid = atom_type_id(res.name, a.name, a.element.name, is_water=False)
                if tid >= 0:
                    all_atoms.append((pos1, a.name, tid, np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)))
            prot_res.append((pos1, res.name, amap))

    atom_pos1 = np.array([x[0] for x in all_atoms], dtype=np.int64)
    atom_name = [x[1] for x in all_atoms]
    atom_tid = np.array([x[2] for x in all_atoms], dtype=np.uint8)
    atom_xyz = np.stack([x[3] for x in all_atoms], axis=0)

    # Precompute 3D local boxes per residue position (1..56)
    pos_env = {}
    for pos1, resname, amap in prot_res:
        n_xyz = np.array([amap["N"].pos.x, amap["N"].pos.y, amap["N"].pos.z], dtype=np.float64)
        ca_xyz = np.array([amap["CA"].pos.x, amap["CA"].pos.y, amap["CA"].pos.z], dtype=np.float64)
        c_xyz = np.array([amap["C"].pos.x, amap["C"].pos.y, amap["C"].pos.z], dtype=np.float64)
        origin_cb, R = backbone_frame(n_xyz, ca_xyz, c_xyz)
        dists = np.linalg.norm(atom_xyz - origin_cb[None, :], axis=1)
        near = np.nonzero(dists <= 14.5)[0]
        loc_all = (atom_xyz[near] - origin_cb[None, :]) @ R.T
        in_box = np.all(np.abs(loc_all) <= 8.0, axis=1)
        sel = near[in_box]
        loc_sel = loc_all[in_box].astype(np.float32)

        c_l, t_l, f_l = [], [], []
        for idx, loc in zip(sel, loc_sel):
            is_self = int(atom_pos1[idx]) == pos1
            is_inter = abs(int(atom_pos1[idx]) - pos1) >= 2
            is_target_sc = is_self and (atom_name[idx] not in BACKBONE_ATOMS)
            fl = (1 if is_inter else 0) | (2 if is_target_sc else 0)
            c_l.append(loc)
            t_l.append(atom_tid[idx])
            f_l.append(fl)
        pos_env[pos1] = (
            resname,
            np.asarray(c_l, dtype=np.float32),
            np.asarray(t_l, dtype=np.uint8),
            np.asarray(f_l, dtype=np.uint8),
        )

    # Batch evaluate all mutations in olson_dms
    mut_keys = sorted(olson_dms.keys())
    per_mut = {}
    bs = 96
    for s in range(0, len(mut_keys), bs):
        sub = mut_keys[s : s + bs]
        c_l, t_l, f_l, wt_ids, mut_ids = [], [], [], [], []
        valid_sub = []
        for mk in sub:
            w1, pos1, m1 = mk[0], int(mk[1:-1]), mk[-1]
            if pos1 not in pos_env:
                continue
            rname, coords, atype, flags = pos_env[pos1]
            if rname != AA1_TO_AA3[w1]:
                continue
            c_l.append(coords)
            t_l.append(atype)
            f_l.append(flags)
            wt_ids.append(AA_TO_IDX[AA1_TO_AA3[w1]])
            mut_ids.append(AA_TO_IDX[AA1_TO_AA3[m1]])
            valid_sub.append(mk)
        if not valid_sub:
            continue
        xb, _, _ = voxelize_batch_gpu(c_l, t_l, f_l, device, drop_inter=False)
        xu, _, _ = voxelize_batch_gpu(c_l, t_l, f_l, device, drop_inter=True)
        wt_t = torch.tensor(wt_ids, dtype=torch.long, device=device)
        mut_t = torch.tensor(mut_ids, dtype=torch.long, device=device)
        tw = compute_thermo_scores_v3(model, xb, xu, wt_t)
        tm = compute_thermo_scores_v3(model, xb, xu, mut_t)

        for k_i, mk in enumerate(valid_sub):
            per_mut[mk] = {
                "exp_dms": round(float(olson_dms[mk]), 4),
                "dd_neg_logp_id": round(float(-(tm["d_logp_id"][k_i] - tw["d_logp_id"][k_i]).item()), 4),
                "dd_neg_chi_ent": round(float(-(tm["d_chi_entropy"][k_i] - tw["d_chi_entropy"][k_i]).item()), 4),
                "dd_hoh_disp": round(float(-(tm["d_hoh_displace"][k_i] - tw["d_hoh_displace"][k_i]).item()), 4),
                "dd_hoh_bridge": round(float(-(tm["d_hoh_bridge"][k_i] - tw["d_hoh_bridge"][k_i]).item()), 4),
                "dd_gist_dH_total": round(float((tm["gist_dH_total"][k_i] - tw["gist_dH_total"][k_i]).item()), 4),
                "dd_gist_TdS_total": round(float((tm["gist_TdS_total"][k_i] - tw["gist_TdS_total"][k_i]).item()), 4),
                "dd_gist_dG_total": round(float((tm["gist_dG_total"][k_i] - tw["gist_dG_total"][k_i]).item()), 4),
                "dd_gist_dH_disp": round(float((tm["gist_dH_disp"][k_i] - tw["gist_dH_disp"][k_i]).item()), 4),
                "dd_gist_TdS_disp": round(float((tm["gist_TdS_disp"][k_i] - tw["gist_TdS_disp"][k_i]).item()), 4),
            }

    # Zero-shot correlations across all 1,045 GB1 single mutations (against destabilization = -DMS)
    destab = np.array([-per_mut[k]["exp_dms"] for k in per_mut], dtype=np.float64)
    feat_names = [
        "dd_neg_logp_id", "dd_neg_chi_ent", "dd_hoh_disp", "dd_hoh_bridge",
        "dd_gist_dH_total", "dd_gist_TdS_total", "dd_gist_dG_total",
    ]
    corrs = {}
    for fn in feat_names:
        v = np.array([per_mut[k][fn] for k in per_mut], dtype=np.float64)
        corrs[fn] = {
            "spearman": round(float(spearmanr(v, destab).statistic), 4),
            "pearson": round(float(pearsonr(v, destab).statistic), 4),
        }
    return {"n_mutations": len(per_mut), "zeroshot_corrs_vs_destab": corrs, "per_mut": per_mut}


def loo_ridge_eval(X: np.ndarray, y: np.ndarray, alpha: float = 2.0) -> dict:
    """Strict Leave-One-Out CV with standardized Ridge (zero leakage on small N=18)."""
    n = len(y)
    preds = np.zeros(n, dtype=np.float64)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        mu = X[mask].mean(axis=0)
        sd = np.maximum(X[mask].std(axis=0), 1e-8)
        Xtr = (X[mask] - mu) / sd
        Xte = (X[i : i + 1] - mu) / sd
        reg = Ridge(alpha=alpha).fit(Xtr, y[mask])
        preds[i] = float(reg.predict(Xte)[0])
    return {
        "spearman": round(float(spearmanr(preds, y).statistic), 4),
        "pearson": round(float(pearsonr(preds, y).statistic), 4),
    }


def main():
    pdb_path = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data/2QMT.pdb")
    dms_path = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data/DMS_ProteinGym_substitutions/SPG1_STRSG_Olson_2014.csv")
    v3_ckpt = Path("/home/agy/.gemini/antigravity-cli/brain/1835928d-c749-4ab1-b444-de6dda936e79/scratch/runs/crystal_v3/model_v3_pu_water_md_gist.pt")
    out_dir = _SAN_ROOT / "adversarial_self_abstractor/runs/protein_joint_water_3d_gb1"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    olson_dms = load_olson_gb1_singles(dms_path)

    # =========================================================================
    # PART A: Full 1,045-Mutation Zero-Shot TFin3D v3 (Water + Packing) on GB1
    # =========================================================================
    print("=== PART A: Zero-Shot TFin3D v3 (PU-Water + Explicit-Solvent GIST) on ALL 1,045 GB1 Singles ===")
    t0 = time.perf_counter()
    v3_res = evaluate_tfin3d_v3_on_gb1(pdb_path, v3_ckpt, olson_dms, dev)
    print(f"  Evaluated {v3_res['n_mutations']} GB1 mutations in {time.perf_counter()-t0:.2f}s (read-only TFin3D v3):")
    for fn, cc in v3_res["zeroshot_corrs_vs_destab"].items():
        print(f"    {fn:20s}: Spearman={cc['spearman']:+.4f} | Pearson={cc['pearson']:+.4f}")

    # =========================================================================
    # PART B: Coupled Backbone+Sidechain G-V-G Audit + Null-Corrected MIST on WT GB1
    # =========================================================================
    print("\n=== PART B1: Coupled (Backbone + Sidechain) 3D-Voxel Self-Consistency on G-V-G (2.0 ns) ===")
    mod_tri, ff_tri = load_clean_gb1_modeller(pdb_path, excise_gxg_pos1=39)
    tri_specs, tri_ca = extract_residue_specs(mod_tri.topology)
    tri_coords, tri_E, tri_s = run_openmm_md(mod_tri, ff_tri, equil_ps=100.0, prod_ps=2000.0, save_stride_ps=0.5, seed=7)
    tri_aligned = kabsch_align_trajectory(tri_coords, tri_ca)
    r_val_3d = compute_local_residue_frame_3d(
        tri_coords, tri_specs[1]["n_idx"], tri_specs[1]["ca_idx"], tri_specs[1]["c_idx"], tri_specs[1]["sc_indices"]
    )
    # Also project flanking Glycine CA atoms into Valine's local (N, CA, C) frame to capture backbone steric coupling!
    r_flank_n = compute_local_residue_frame_3d(
        tri_coords, tri_specs[1]["n_idx"], tri_specs[1]["ca_idx"], tri_specs[1]["c_idx"], [tri_specs[0]["ca_idx"]]
    )
    r_flank_c = compute_local_residue_frame_3d(
        tri_coords, tri_specs[1]["n_idx"], tri_specs[1]["ca_idx"], tri_specs[1]["c_idx"], [tri_specs[2]["ca_idx"]]
    )
    r_coupled = np.concatenate([r_val_3d, r_flank_n, r_flank_c], axis=1)  # (T, 9)
    lo = r_val_3d.min(axis=0) - 0.25
    hi = r_val_3d.max(axis=0) + 0.25
    nb = [max(4, min(32, int(math.ceil((hi[d] - lo[d]) / 0.25)))) for d in range(3)]
    bnds = [(float(lo[d]), float(lo[d] + nb[d] * 0.25)) for d in range(3)]
    vox_t, _, _ = voxelize_trajectory(r_val_3d, bounds=bnds, n_bins=nb, periodic=False)
    bas_t = autoseed_md_basins(vox_t, n_bins=nb, periodic=False, min_peak_count=40, smooth_radius=1, merge_radius=2)
    th_sc_only = decompose_within_voxel_thermodynamics(r_val_3d, tri_E, bas_t["basin_ids"], kBT=KBT_300K, entropy_method="quasi_harmonic")
    th_coupled = decompose_within_voxel_thermodynamics(r_coupled, tri_E, bas_t["basin_ids"], kBT=KBT_300K, entropy_method="quasi_harmonic")
    print(f"  G-V-G n_basins={bas_t['n_basins']} | SC-only max_SC_err={th_sc_only['max_self_consistency_err']:.3f} vs Coupled (SC+flank BB) max_SC_err={th_coupled['max_self_consistency_err']:.3f} kcal/mol!")
    for p1, p2 in zip(th_sc_only["self_consistency_pairs"], th_coupled["self_consistency_pairs"]):
        print(f"    Pair {p1['pair']}: dF_occ={p1['dF_occ']:.3f} | SC-only dF={p1['dF_thermo']:.3f} (err={p1['abs_err']:.3f}) -> Coupled dF={p2['dF_thermo']:.3f} (err={p2['abs_err']:.3f})")

    print("\n=== PART B2: WT GB1 (1.2 ns) with Circular-Shift Null-Corrected & Spatially-Gated MIST ===")
    mod_wt, ff_wt = load_clean_gb1_modeller(pdb_path)
    wt_specs, wt_ca = extract_residue_specs(mod_wt.topology)
    wt_coords, wt_E, wt_s = run_openmm_md(mod_wt, ff_wt, equil_ps=100.0, prod_ps=1200.0, save_stride_ps=0.5, seed=42)
    wt_aligned = kabsch_align_trajectory(wt_coords, wt_ca)
    wt_3d = analyze_protein_3d_voxels(
        wt_aligned, wt_E, wt_specs, dt_ps=0.5, kBT=KBT_300K,
        sidechain_contact_cutoff_A=10.0, n_circ_shifts=20, seed=42,
    )
    crystal_dists = compute_pdb_contact_map(wt_aligned[0], wt_specs)
    sc_idx_map = [r["res_idx"] - 1 for r in wt_3d["sidechain_per_residue"]]
    sc_top_annotated = []
    hits_nonlocal = 0
    cnt_nonlocal = 0
    for p in wt_3d["sidechain_mist"]["top_pairs"]:
        if p["mi_gauss_nats"] <= 0.0:
            continue
        ri, rj = sc_idx_map[p["i"]], sc_idx_map[p["j"]]
        d_cryst = crystal_dists[(min(ri, rj), max(ri, rj))]
        sep = abs(ri - rj)
        entry = {**p, "seq_sep": sep, "crystal_dist_A": round(d_cryst, 2), "is_contact_8.5A": bool(d_cryst <= 8.5)}
        sc_top_annotated.append(entry)
        if sep >= 3 and cnt_nonlocal < 10:
            cnt_nonlocal += 1
            if d_cryst <= 8.5:
                hits_nonlocal += 1
    print(f"  WT GB1 ({wt_s}s) | SC MIST raw={wt_3d['sidechain_mist']['mist_raw_gauss_nats']} -> null+spatial corr={wt_3d['sidechain_mist']['mist_gauss_nats']} nats")
    print(f"  BB MIST raw={wt_3d['backbone_mist']['mist_raw_gauss_nats']} -> null corr={wt_3d['backbone_mist']['mist_gauss_nats']} nats")
    print(f"  Top non-local (|i-j|>=3) null-corrected SC MIST pairs <= 8.5 A: {hits_nonlocal}/{cnt_nonlocal}")
    for e in sc_top_annotated[:8]:
        print(f"    MIST pair {e['label_i']}-{e['label_j']}: MI_corr={e['mi_gauss_nats']} nats, seq_sep={e['seq_sep']}, cryst={e['crystal_dist_A']} A")

    # =========================================================================
    # PART C: N = 18 Diverse Real GB1 Mutants — Joint Protein + Water 3D-Voxels!
    # =========================================================================
    print("\n=== PART C: N = 18 Diverse Real GB1 X->A Mutants (Protein 3D-MD + TFin3D v3 GIST Water) ===")
    mutants_18 = [
        ("W43A", 43, "W"), ("K28A", 28, "K"), ("V39A", 39, "V"), ("F30A", 30, "F"),
        ("F52A", 52, "F"), ("L5A", 5, "L"), ("L7A", 7, "L"), ("L12A", 12, "L"),
        ("Y3A", 3, "Y"), ("T16A", 16, "T"), ("T11A", 11, "T"), ("K31A", 31, "K"),
        ("K10A", 10, "K"), ("V54A", 54, "V"), ("E27A", 27, "E"), ("E19A", 19, "E"),
        ("E42A", 42, "E"), ("D40A", 40, "D"),
    ]

    # Cache shared G-X-G unfolded tripeptides per WT residue type (400 ps each, ~3s each!)
    mod_gag, ff_gag = load_clean_gb1_modeller(pdb_path, mutate_pos1_to_ala=39, excise_gxg_pos1=39)
    gag_specs, gag_ca = extract_residue_specs(mod_gag.topology)
    gag_c, gag_E, _ = run_openmm_md(mod_gag, ff_gag, equil_ps=60.0, prod_ps=400.0, save_stride_ps=0.5, seed=100)
    gag_3d = analyze_protein_3d_voxels(
        kabsch_align_trajectory(gag_c, gag_ca), gag_E, gag_specs, dt_ps=0.5, kBT=KBT_300K,
        sidechain_contact_cutoff_A=10.0, n_circ_shifts=20, seed=100,
    )

    gxg_cache = {}
    for _, pos1, aa1 in mutants_18:
        if aa1 in gxg_cache:
            continue
        mod_g, ff_g = load_clean_gb1_modeller(pdb_path, excise_gxg_pos1=pos1)
        g_specs, g_ca = extract_residue_specs(mod_g.topology)
        g_c, g_E, _ = run_openmm_md(mod_g, ff_g, equil_ps=60.0, prod_ps=400.0, save_stride_ps=0.5, seed=300 + ord(aa1))
        gxg_cache[aa1] = analyze_protein_3d_voxels(
            kabsch_align_trajectory(g_c, g_ca), g_E, g_specs, dt_ps=0.5, kBT=KBT_300K,
            sidechain_contact_cutoff_A=10.0, n_circ_shifts=20, seed=300 + ord(aa1),
        )

    rows = []
    for idx_m, (m_name, pos1, aa1) in enumerate(mutants_18):
        mod_m, ff_m = load_clean_gb1_modeller(pdb_path, mutate_pos1_to_ala=pos1)
        m_specs, m_ca = extract_residue_specs(mod_m.topology)
        m_c, m_E, m_s = run_openmm_md(mod_m, ff_m, equil_ps=60.0, prod_ps=400.0, save_stride_ps=0.5, seed=500 + idx_m)
        m_3d = analyze_protein_3d_voxels(
            kabsch_align_trajectory(m_c, m_ca), m_E, m_specs, dt_ps=0.5, kBT=KBT_300K,
            sidechain_contact_cutoff_A=10.0, n_circ_shifts=20, seed=500 + idx_m,
        )
        gxg_3d = gxg_cache[aa1]

        ddH_prot = (m_3d["H_mean_kcal"] - wt_3d["H_mean_kcal"]) - (gag_3d["H_mean_kcal"] - gxg_3d["H_mean_kcal"])
        ddH_se = math.sqrt(m_3d["H_se_kcal"] ** 2 + wt_3d["H_se_kcal"] ** 2 + gag_3d["H_se_kcal"] ** 2 + gxg_3d["H_se_kcal"] ** 2)
        ddS_qh = (m_3d["S_total_3d_mist_qh_nats"] - wt_3d["S_total_3d_mist_qh_nats"]) - (
            gag_3d["S_total_3d_mist_qh_nats"] - gxg_3d["S_total_3d_mist_qh_nats"]
        )
        ddS_knn = (m_3d["S_total_3d_mist_knn_nats"] - wt_3d["S_total_3d_mist_knn_nats"]) - (
            gag_3d["S_total_3d_mist_knn_nats"] - gxg_3d["S_total_3d_mist_knn_nats"]
        )
        neg_TdS_qh = -KBT_300K * ddS_qh
        neg_TdS_knn = -KBT_300K * ddS_knn
        ddG_prot_qh = ddH_prot + neg_TdS_qh
        ddG_prot_knn = ddH_prot + neg_TdS_knn

        v3m = v3_res["per_mut"][m_name]
        # Total enthalpy = protein MD enthalpy + explicit GIST water enthalpy
        # Total entropy  = protein 3D-kNN+MIST entropy + explicit GIST water entropy
        ddH_total = ddH_prot + v3m["dd_gist_dH_total"]
        neg_TdS_total_knn = neg_TdS_knn + v3m["dd_gist_TdS_total"]
        ddG_total_knn = ddH_total + neg_TdS_total_knn

        rec = {
            "mutant": m_name,
            "exp_dms": round(float(olson_dms[m_name]), 4),
            "ddH_prot": round(ddH_prot, 3),
            "ddH_se": round(ddH_se, 3),
            "neg_TdS_prot_qh": round(neg_TdS_qh, 3),
            "neg_TdS_prot_knn": round(neg_TdS_knn, 3),
            "ddG_prot_qh": round(ddG_prot_qh, 3),
            "ddG_prot_knn": round(ddG_prot_knn, 3),
            "v3_dd_neg_logp_id": v3m["dd_neg_logp_id"],
            "v3_dd_gist_dH": v3m["dd_gist_dH_total"],
            "v3_dd_gist_TdS": v3m["dd_gist_TdS_total"],
            "v3_dd_gist_dG": v3m["dd_gist_dG_total"],
            "ddH_total_prot_water": round(ddH_total, 3),
            "neg_TdS_total_prot_water": round(neg_TdS_total_knn, 3),
            "ddG_total_prot_water_knn": round(ddG_total_knn, 3),
            "elapsed_s": m_s,
        }
        rows.append(rec)
        print(
            f"  {m_name:5s} | DMS={rec['exp_dms']:+6.3f} | ddH_p={ddH_prot:+6.2f} | -TdS_p={neg_TdS_knn:+6.2f} | "
            f"GIST_dG={v3m['dd_gist_dG_total']:+5.2f} | id={v3m['dd_neg_logp_id']:+5.2f} | ddG_tot={ddG_total_knn:+6.2f} ({m_s}s)"
        )

    y_destab = np.array([-r["exp_dms"] for r in rows], dtype=np.float64)

    def _stats(name, vals):
        v = np.asarray(vals, dtype=np.float64)
        return {
            "spearman": round(float(spearmanr(v, y_destab).statistic), 4),
            "pearson": round(float(pearsonr(v, y_destab).statistic), 4),
        }

    zeroshot_table = {
        "1_prot_ddH_only": _stats("ddH_prot", [r["ddH_prot"] for r in rows]),
        "2_prot_neg_TdS_knn_only": _stats("neg_TdS_knn", [r["neg_TdS_prot_knn"] for r in rows]),
        "3_prot_ddG_qh": _stats("ddG_prot_qh", [r["ddG_prot_qh"] for r in rows]),
        "4_prot_ddG_knn": _stats("ddG_prot_knn", [r["ddG_prot_knn"] for r in rows]),
        "5_water_v3_gist_dG_only": _stats("v3_gist_dG", [r["v3_dd_gist_dG"] for r in rows]),
        "6_water_v3_neg_logp_id_only": _stats("v3_id", [r["v3_dd_neg_logp_id"] for r in rows]),
        "7_total_prot_plus_water_ddG_knn": _stats("ddG_tot", [r["ddG_total_prot_water_knn"] for r in rows]),
        "enthalpy_entropy_compensation_r": round(
            float(pearsonr([r["ddH_prot"] for r in rows], [-r["neg_TdS_prot_knn"] for r in rows]).statistic), 4
        ),
    }

    # Strict LOO-CV comparing Protein-only vs Water/v3-only vs Joint Protein + Water!
    X_prot = np.array([[r["ddH_prot"], r["neg_TdS_prot_knn"]] for r in rows], dtype=np.float64)
    X_water = np.array([[r["v3_dd_gist_dH"], r["v3_dd_gist_TdS"], r["v3_dd_neg_logp_id"]] for r in rows], dtype=np.float64)
    X_joint = np.concatenate([X_prot, X_water], axis=1)
    loo_table = {
        "loo_protein_3d_md_only (ddH_p, -TdS_p)": loo_ridge_eval(X_prot, y_destab, alpha=2.0),
        "loo_tfin3d_v3_water_pack_only (gist_dH, gist_TdS, id)": loo_ridge_eval(X_water, y_destab, alpha=2.0),
        "loo_joint_protein_plus_water_3d": loo_ridge_eval(X_joint, y_destab, alpha=2.0),
    }

    print("\n=== N = 18 ZERO-SHOT & LOO-CV BENCHMARK (REAL OLSON 2014 GB1) ===")
    for k, v in zeroshot_table.items():
        print(f"  {k:38s}: {v}")
    for k, v in loo_table.items():
        print(f"  {k:52s}: {v}")

    summary = {
        "partA_tfin3d_v3_all_1045_gb1": {k: v for k, v in v3_res.items() if k != "per_mut"},
        "partB1_coupled_GVG_self_consistency": {
            "n_basins": bas_t["n_basins"],
            "sc_only_max_err": th_sc_only["max_self_consistency_err"],
            "sc_only_pairs": th_sc_only["self_consistency_pairs"],
            "coupled_sc_bb_max_err": th_coupled["max_self_consistency_err"],
            "coupled_sc_bb_pairs": th_coupled["self_consistency_pairs"],
        },
        "partB2_wt_gb1_null_corrected_mist": {
            "elapsed_s": wt_s,
            "sc_mist_raw_nats": wt_3d["sidechain_mist"]["mist_raw_gauss_nats"],
            "sc_mist_null_spatial_nats": wt_3d["sidechain_mist"]["mist_gauss_nats"],
            "bb_mist_raw_nats": wt_3d["backbone_mist"]["mist_raw_gauss_nats"],
            "bb_mist_null_nats": wt_3d["backbone_mist"]["mist_gauss_nats"],
            "nonlocal_contact_hits_top10": f"{hits_nonlocal}/{cnt_nonlocal}",
            "top_sc_mist_pairs": sc_top_annotated[:12],
        },
        "partC_n18_joint_protein_water_gb1": {
            "mutants": rows,
            "zeroshot_summary": zeroshot_table,
            "loo_cv_summary": loo_table,
        },
    }
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved joint Protein + Water 3D-voxel GB1 benchmark to {out_path}")


if __name__ == "__main__":
    main()
