"""ASA-Directed Closed-Loop Upgrade: Fold (2QMT) + Bind (1FCC GB1-IgG-Fc) Twin-Boltzmann 3D-Voxel Benchmark.

In Round 1 (`run_asa_3d_thermo_check_gb1.py`), the Adversarial Self-Abstractor's residual audit
autonomously flagged #1 E27 (-5.20), #2 K31 (-3.50), #3 N35 (-3.08), #6 W43 (-2.30), #8 K28 (-1.76)
as the exact missing physical mechanism — the IgG-Fc binding interface absent in monomer `2QMT.pdb`!

This script closes that loop cleanly with ZERO leakage:
  1. **Folding 3D Voxels (`2QMT.pdb` monomer):** TFin3D v3 GIST water + packing + WT `Autoseed-MD` 3D dynamics.
  2. **Binding 3D Voxels (`1FCC.pdb` GB1 Chain C + human IgG1-Fc Chain A, 100% unseen by TFin3D v3!):**
     - TFin3D v3 inter-chain PPI GIST water (`dH, TdS, dG`) + packing (`d_logp_id`, `hoh_disp`, `hoh_bridge`),
     - Explicit-solvent TIP3P-FB + AMBER14SB OpenMM CUDA MD of `1FCC` (Chain A + Chain C, 150 ps) with
       **Autoseed-Per|Mut** (Grubmüller 2007/2021; Morgunova et al. 2025) measuring interfacial water
       ordering (`-T dS_rot_SO3`, `-T dS_trans`, residence times) AND bound-vs-apo GB1 side-chain
       conformational freezing (`dS_bind_3d = S_bound - S_apo`)!
  3. **Evaluates all 3 regimes apples-to-apples:**
     - Regime 1: Strict 5-fold Leave-Positions-Out CV (unseen positions!) comparing Monomer-Only vs.
       Fold+Bind Linear vs. **Fold+Bind Twin-Boltzmann (`product_sigmoid`)**!
     - Regime 2: Second-Round ASA Residual Audit — verifies whether `E27/K31/N35` collapse and reports
       the NEW top residual mechanism!
     - Regime 3: Data-starved Low-N (`N=150 -> 800` unseen singles) inside `proposer_router.py` with
       a 6-parameter **Twin-Boltzmann `EKI:3d_fold_bind`** prior!

Saves full JSON to `adversarial_self_abstractor/runs/protein_gb1_fold_plus_bind_3d_voxel/summary.json`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

import gemmi
import openmm
import openmm.app as app
import openmm.unit as unit

_SAN_ROOT = Path(__file__).resolve().parent.parent.parent
_TFIN3D_S2A = Path("/home/agy/.gemini/antigravity-cli/scratch/TFin3D/seq2affinity")
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))
if str(_TFIN3D_S2A) not in sys.path:
    sys.path.insert(0, str(_TFIN3D_S2A))

from adversarial_self_abstractor.autoseed_md import (
    analyze_protein_3d_voxels,
    analyze_unified_protein_water_permut,
    kabsch_align_trajectory,
)
from adversarial_self_abstractor.eki import EKIPrior
from adversarial_self_abstractor.proposer_router import run_mixed_self_abstraction
from adversarial_self_abstractor.protein_dms.encoding import AA_ALPHABET
from adversarial_self_abstractor.protein_dms.run_asa_3d_thermo_check_gb1 import (
    GB1_IGG_INTERFACE_POS1,
    make_mut_seq,
)
from adversarial_self_abstractor.protein_dms.run_grb2_fqw_vs_eki import (
    encode_wt_delta_onehot,
    eval_test_metrics,
    train_delta_cnn,
)
from adversarial_self_abstractor.protein_dms.run_joint_protein_water_3d_gb1 import (
    AA1_TO_AA3,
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

# Strictly read-only TFin3D v3 imports
from crystal_lattice import AA_TO_IDX, BACKBONE_ATOMS, atom_type_id, backbone_frame
from voxel_lattice_model import voxelize_batch_gpu
from voxel_lattice_v3 import CrystalLatticeVoxelNetV3, compute_thermo_scores_v3


@torch.no_grad()
def evaluate_tfin3d_v3_binding_1fcc(
    pdb_1fcc: Path,
    ckpt_path: Path,
    olson_dms: dict[str, float],
    device: torch.device,
) -> dict:
    """Zero-shot TFin3D v3 inter-chain PPI GIST water + packing on 1FCC (GB1 chain C <-> IgG-Fc chain A).

    For residues far from IgG-Fc (no inter-chain atoms within 8.0 A box), all binding deltas are 0.0!
    """
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = CrystalLatticeVoxelNetV3(base_ch=ck.get("base_ch", 24)).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    st = gemmi.read_structure(str(pdb_1fcc))
    m0 = st[0]
    # Keep only biological half-complex: Chain A (IgG-Fc) + Chain C (GB1)
    all_atoms = []  # (chain_name, seqid_num, aname, tid, xyz)
    gb1_res = {}
    igg_xyz_list = []

    for ch_name in ("A", "C"):
        ch = m0[ch_name]
        for res in ch:
            if res.name not in AA_TO_IDX:
                continue
            rnum = int(res.seqid.num)
            amap = {}
            for a in res:
                if a.altloc not in ("\0", " ", "A") or a.name in amap:
                    continue
                amap[a.name] = a
                tid = atom_type_id(res.name, a.name, a.element.name, is_water=False)
                if tid >= 0:
                    xyz = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
                    all_atoms.append((ch_name, rnum, a.name, tid, xyz))
                    if ch_name == "A":
                        igg_xyz_list.append(xyz)
            if ch_name == "C":
                gb1_res[rnum] = (res.name, amap)

    igg_xyz = np.stack(igg_xyz_list, axis=0)
    atom_ch = [x[0] for x in all_atoms]
    atom_rnum = np.array([x[1] for x in all_atoms], dtype=np.int64)
    atom_name = [x[2] for x in all_atoms]
    atom_tid = np.array([x[3] for x in all_atoms], dtype=np.uint8)
    atom_xyz = np.stack([x[4] for x in all_atoms], axis=0)

    # Precompute 1FCC binding-interface local boxes + exact IgG-Fc contact geometry per GB1 pos 1..56
    pos_env = {}
    pos_geom = {}
    for pos1, (resname, amap) in gb1_res.items():
        # Heavy-atom min distance & contact count to IgG-Fc chain A
        r_xyz = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in amap.values()], dtype=np.float64)
        d_mat = np.linalg.norm(r_xyz[:, None, :] - igg_xyz[None, :, :], axis=-1)
        min_d = float(np.min(d_mat))
        n_ct_5 = int(np.sum(np.min(d_mat, axis=0) <= 5.0))
        n_ct_65 = int(np.sum(np.min(d_mat, axis=0) <= 6.5))
        pos_geom[pos1] = {
            "min_dist_igg_A": round(min_d, 3),
            "n_igg_atoms_5A": n_ct_5,
            "n_igg_atoms_6p5A": n_ct_65,
            "inv_dist_igg": round(1.0 / max(min_d, 2.5), 4),
        }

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
        n_inter = 0
        for idx, loc in zip(sel, loc_sel):
            is_inter = (atom_ch[idx] == "A")
            is_self = (atom_ch[idx] == "C") and (int(atom_rnum[idx]) == pos1)
            is_target_sc = is_self and (atom_name[idx] not in BACKBONE_ATOMS)
            fl = (1 if is_inter else 0) | (2 if is_target_sc else 0)
            if is_inter:
                n_inter += 1
            c_l.append(loc)
            t_l.append(atom_tid[idx])
            f_l.append(fl)
        if n_inter >= 2:
            pos_env[pos1] = (
                resname,
                np.asarray(c_l, dtype=np.float32),
                np.asarray(t_l, dtype=np.uint8),
                np.asarray(f_l, dtype=np.uint8),
            )
        else:
            pos_env[pos1] = None

    # Evaluate all GB1 mutations (non-interface positions cleanly get 0.0 binding delta!)
    zero_rec = {
        "bind_dd_neg_logp_id": 0.0, "bind_dd_neg_chi_ent": 0.0,
        "bind_dd_hoh_disp": 0.0, "bind_dd_hoh_bridge": 0.0,
        "bind_dd_gist_dH": 0.0, "bind_dd_gist_TdS": 0.0, "bind_dd_gist_dG": 0.0,
    }
    per_mut = {mk: dict(zero_rec) for mk in olson_dms}

    iface_muts = [mk for mk in sorted(olson_dms.keys()) if pos_env.get(int(mk[1:-1])) is not None]
    bs = 96
    for s in range(0, len(iface_muts), bs):
        sub = iface_muts[s : s + bs]
        c_l, t_l, f_l, wt_ids, mut_ids = [], [], [], [], []
        for mk in sub:
            w1, pos1, m1 = mk[0], int(mk[1:-1]), mk[-1]
            _, coords, atype, flags = pos_env[pos1]
            c_l.append(coords)
            t_l.append(atype)
            f_l.append(flags)
            # Note: use Olson WT AA (2QMT) for wt_ids (100% identical to 1FCC at every interface residue!)
            wt_ids.append(AA_TO_IDX[AA1_TO_AA3[w1]])
            mut_ids.append(AA_TO_IDX[AA1_TO_AA3[m1]])
        xb, _, _ = voxelize_batch_gpu(c_l, t_l, f_l, device, drop_inter=False)
        xu, _, _ = voxelize_batch_gpu(c_l, t_l, f_l, device, drop_inter=True)
        wt_t = torch.tensor(wt_ids, dtype=torch.long, device=device)
        mut_t = torch.tensor(mut_ids, dtype=torch.long, device=device)
        tw = compute_thermo_scores_v3(model, xb, xu, wt_t)
        tm = compute_thermo_scores_v3(model, xb, xu, mut_t)
        for k_i, mk in enumerate(sub):
            per_mut[mk] = {
                "bind_dd_neg_logp_id": round(float(-(tm["d_logp_id"][k_i] - tw["d_logp_id"][k_i]).item()), 4),
                "bind_dd_neg_chi_ent": round(float(-(tm["d_chi_entropy"][k_i] - tw["d_chi_entropy"][k_i]).item()), 4),
                "bind_dd_hoh_disp": round(float(-(tm["d_hoh_displace"][k_i] - tw["d_hoh_displace"][k_i]).item()), 4),
                "bind_dd_hoh_bridge": round(float(-(tm["d_hoh_bridge"][k_i] - tw["d_hoh_bridge"][k_i]).item()), 4),
                "bind_dd_gist_dH": round(float((tm["gist_dH_total"][k_i] - tw["gist_dH_total"][k_i]).item()), 4),
                "bind_dd_gist_TdS": round(float((tm["gist_TdS_total"][k_i] - tw["gist_TdS_total"][k_i]).item()), 4),
                "bind_dd_gist_dG": round(float((tm["gist_dG_total"][k_i] - tw["gist_dG_total"][k_i]).item()), 4),
            }

    return {"n_iface_mutations": len(iface_muts), "per_mut": per_mut, "pos_geom": pos_geom}


def run_1fcc_bound_explicit_water_permut(pdb_1fcc: Path, prod_ps: float = 160.0) -> dict:
    """Run real explicit-solvent TIP3P-FB + AMBER14SB OpenMM CUDA MD of 1FCC (Chain A IgG-Fc + Chain C GB1).

    Extracts:
      1. Bound GB1 3D-voxel conformational entropy `S_bound_knn` per residue (to compute exact
         binding conformational freezing `dS_bind = S_bound - S_apo`!),
      2. Interfacial `Autoseed-Per|Mut` explicit water ordering (`-T dS_water_6D_MIST`, residence times,
         and protein-water / water-water MIST) right inside the GB1 <-> IgG-Fc binding interface!
    """
    pdb = app.PDBFile(str(pdb_1fcc))
    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.deleteWater()
    # Keep only Chains A (IgG-Fc) and C (GB1), standard AA residues only
    to_del = [r for r in modeller.topology.residues() if r.chain.id not in ("A", "C") or r.name not in STD_AA]
    if to_del:
        modeller.delete(to_del)

    # Strip existing hydrogens for clean AMBER14 protonation
    hs = [a for a in modeller.topology.atoms() if a.element is not None and a.element.symbol == "H"]
    if hs:
        modeller.delete(hs)

    ff = app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
    modeller.addHydrogens(ff)
    modeller.addSolvent(ff, model="tip3p", padding=0.75 * unit.nanometer, neutralize=True)

    # Identify GB1 (chain C) atoms, all protein atoms, and water triples
    gb1_atoms = []
    all_prot_atoms = []
    water_triples = []
    for res in modeller.topology.residues():
        if res.name in STD_AA:
            for a in res.atoms():
                all_prot_atoms.append(a.index)
                if res.chain.id == "C":
                    gb1_atoms.append(a.index)
        elif res.name == "HOH":
            amap = {a.name: a.index for a in res.atoms()}
            if "O" in amap and "H1" in amap and "H2" in amap:
                water_triples.append((amap["O"], amap["H1"], amap["H2"]))

    gb1_idx = np.asarray(gb1_atoms, dtype=np.int64)
    w_O_idx = np.asarray([t[0] for t in water_triples], dtype=np.int64)
    w_H1_idx = np.asarray([t[1] for t in water_triples], dtype=np.int64)
    w_H2_idx = np.asarray([t[2] for t in water_triples], dtype=np.int64)

    # Build GB1-only topology slice for extract_residue_specs
    gb1_mod = app.Modeller(modeller.topology, modeller.positions)
    gb1_del = [r for r in gb1_mod.topology.residues() if r.chain.id != "C" or r.name not in STD_AA]
    gb1_mod.delete(gb1_del)
    gb1_specs, gb1_ca = extract_residue_specs(gb1_mod.topology)

    print(f"  1FCC explicit-solvent complex: {len(all_prot_atoms)} prot atoms (GB1={len(gb1_idx)}), {len(water_triples)} waters, total={modeller.topology.getNumAtoms()} atoms")
    system = ff.createSystem(
        modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer, constraints=app.HBonds
    )
    system.addForce(openmm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 25))
    integrator = openmm.LangevinMiddleIntegrator(300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
    integrator.setRandomNumberSeed(77)
    sim = app.Simulation(modeller.topology, system, integrator, openmm.Platform.getPlatformByName("CUDA"))
    sim.context.setPositions(modeller.positions)
    sim.minimizeEnergy(maxIterations=250)
    sim.context.setVelocitiesToTemperature(300.0 * unit.kelvin, 1077)

    # Equilibrate 30 ps, produce `prod_ps` (0.5 ps stride)
    sim.step(15000)
    dt_ps = 0.5
    n_frames = int(round(prod_ps / dt_ps))
    gb1_xyz = np.zeros((n_frames, len(gb1_idx), 3), dtype=np.float64)
    wO_xyz = np.zeros((n_frames, len(w_O_idx), 3), dtype=np.float64)
    wH1_xyz = np.zeros((n_frames, len(w_O_idx), 3), dtype=np.float64)
    wH2_xyz = np.zeros((n_frames, len(w_O_idx), 3), dtype=np.float64)
    energies = np.zeros(n_frames, dtype=np.float64)

    t0 = time.perf_counter()
    for f in range(n_frames):
        sim.step(250)
        st = sim.context.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=False)
        pos_A = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer) * 10.0
        box_L = np.diag(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer) * 10.0)
        g_f = pos_A[gb1_idx]
        g_com = g_f.mean(axis=0)
        o_f = pos_A[w_O_idx]
        shift = -np.round((o_f - g_com[None, :]) / box_L[None, :]) * box_L[None, :]
        gb1_xyz[f] = g_f
        wO_xyz[f] = o_f + shift
        wH1_xyz[f] = pos_A[w_H1_idx] + shift
        wH2_xyz[f] = pos_A[w_H2_idx] + shift
        energies[f] = st.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)

    md_s = round(time.perf_counter() - t0, 2)
    print(f"  1FCC {prod_ps:.0f} ps explicit-solvent CUDA MD completed in {md_s}s!")

    # Align GB1 + wrapped waters onto frame-0 GB1 Cα core
    ref_ca = gb1_xyz[0, gb1_ca]
    ref_com = ref_ca.mean(axis=0)
    P = ref_ca - ref_com
    gb1_al = np.empty_like(gb1_xyz)
    wO_al = np.empty_like(wO_xyz)
    wH1_al = np.empty_like(wH1_xyz)
    wH2_al = np.empty_like(wH2_xyz)
    gb1_al[0] = gb1_xyz[0] - ref_com
    wO_al[0] = wO_xyz[0] - ref_com
    wH1_al[0] = wH1_xyz[0] - ref_com
    wH2_al[0] = wH2_xyz[0] - ref_com
    for f in range(1, n_frames):
        sub = gb1_xyz[f, gb1_ca]
        com = sub.mean(axis=0)
        U, _, Vt = np.linalg.svd((sub - com).T @ P)
        D = np.diag([1.0, 1.0, -1.0 if np.linalg.det(Vt.T @ U.T) < 0.0 else 1.0])
        R = Vt.T @ D @ U.T
        gb1_al[f] = (gb1_xyz[f] - com) @ R.T
        wO_al[f] = (wO_xyz[f] - com) @ R.T
        wH1_al[f] = (wH1_xyz[f] - com) @ R.T
        wH2_al[f] = (wH2_xyz[f] - com) @ R.T

    # 1. Bound GB1 3D-voxel conformational entropy
    bound_3d = analyze_protein_3d_voxels(
        gb1_al, energies, gb1_specs, dt_ps=dt_ps, kBT=KBT_300K,
        sidechain_contact_cutoff_A=10.0, n_circ_shifts=15, seed=77,
    )

    # 2. Autoseed-Per|Mut right at the GB1 <-> IgG-Fc binding interface (centered on E27-K31-N35-W43!)
    iface_pts = np.stack([gb1_al[:, gb1_specs[p - 1]["sc_indices"], :].mean(axis=(0, 1)) for p in (27, 31, 35, 43)])
    ctr_iface = iface_pts.mean(axis=0)
    permut_iface = analyze_unified_protein_water_permut(
        gb1_al, wO_al, wH1_al, wH2_al, energies, gb1_specs,
        center_xyz=ctr_iface, shell_radius_A=9.0, dt_ps=dt_ps, kBT=KBT_300K,
        voxel_size_water_A=0.50, min_g_peak=2.0, contact_cutoff_A=6.5, n_circ_shifts=15, seed=77,
    )

    # Map nearest interfacial Per|Mut water ordering (-dS_rot - dS_trans) onto each GB1 residue (within 5.0 A)
    res_water_order = {}
    h_sites = permut_iface["hydration_sites"]
    for sp in gb1_specs:
        p1 = sp["res_idx"]
        idx_u = sp["sc_indices"] or [sp["ca_idx"]]
        r_mean = gb1_al[:, idx_u, :].mean(axis=(0, 1))
        near_ord = 0.0
        max_life = 0.0
        for w in h_sites:
            wc = np.asarray(w["center_A"], dtype=np.float64)
            if float(np.linalg.norm(r_mean - wc)) <= 5.0:
                near_ord += max(0.0, -(w["dS_rot_knn_nats"] + min(0.0, w["dS_trans_knn_nats"])))
                max_life = max(max_life, float(w["max_residence_ps"]))
        res_water_order[p1] = {"iface_water_order_nats": round(near_ord, 4), "iface_water_max_life_ps": round(max_life, 2)}

    return {
        "md_elapsed_s": md_s,
        "bound_3d": bound_3d,
        "permut_iface": permut_iface,
        "res_water_order": res_water_order,
    }


class PhysicalTwinBoltzmann(nn.Module):
    """True 3-State Twin-Boltzmann model: y = y0 + s * sigma(-dG_fold) * sigma(-dG_bind)
    driven purely by physical 3D-voxel folding and binding features (zero per-position one-hot params!)."""

    def __init__(self, d_fold: int, d_bind: int):
        super().__init__()
        self.w_f = nn.Parameter(torch.zeros(d_fold))
        self.b_f = nn.Parameter(torch.tensor(1.5))
        self.w_b = nn.Parameter(torch.zeros(d_bind))
        self.b_b = nn.Parameter(torch.tensor(1.5))
        self.s = nn.Parameter(torch.tensor(5.5))
        self.y0 = nn.Parameter(torch.tensor(-4.5))

    def forward(self, Xf: torch.Tensor, Xb: torch.Tensor) -> torch.Tensor:
        zf = torch.clamp(self.b_f - (Xf @ self.w_f), -10.0, 10.0)
        zb = torch.clamp(self.b_b - (Xb @ self.w_b), -10.0, 10.0)
        return self.y0 + self.s * torch.sigmoid(zf) * torch.sigmoid(zb)


def fit_physical_twin_boltzmann(Xf_tr, Xb_tr, y_tr, Xf_te, Xb_te, l2: float = 0.08, steps: int = 600, seed: int = 0):
    mu_f, sd_f = Xf_tr.mean(axis=0), np.maximum(Xf_tr.std(axis=0), 1e-8)
    mu_b, sd_b = Xb_tr.mean(axis=0), np.maximum(Xb_tr.std(axis=0), 1e-8)
    Xf_tr_s = torch.tensor((Xf_tr - mu_f) / sd_f, dtype=torch.float32)
    Xb_tr_s = torch.tensor((Xb_tr - mu_b) / sd_b, dtype=torch.float32)
    y_t = torch.tensor(y_tr, dtype=torch.float32)
    Xf_te_s = torch.tensor((Xf_te - mu_f) / sd_f, dtype=torch.float32)
    Xb_te_s = torch.tensor((Xb_te - mu_b) / sd_b, dtype=torch.float32)

    best_loss = float("inf")
    best_pred = None
    for rst in range(3):
        torch.manual_seed(seed + 37 * rst)
        mod = PhysicalTwinBoltzmann(Xf_tr.shape[1], Xb_tr.shape[1])
        opt = torch.optim.Adam(mod.parameters(), lr=0.05)
        for _ in range(steps):
            opt.zero_grad()
            pred = mod(Xf_tr_s, Xb_tr_s)
            loss = torch.mean((pred - y_t) ** 2) + l2 * (torch.mean(mod.w_f ** 2) + torch.mean(mod.w_b ** 2))
            loss.backward()
            opt.step()
        with torch.no_grad():
            fl = float(torch.mean((mod(Xf_tr_s, Xb_tr_s) - y_t) ** 2).item())
            if fl < best_loss:
                best_loss = fl
                best_pred = mod(Xf_te_s, Xb_te_s).numpy().astype(np.float64)
    return best_pred


def main():
    pdb_2qmt = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data/2QMT.pdb")
    pdb_1fcc = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data/1FCC.pdb")
    dms_path = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data/DMS_ProteinGym_substitutions/SPG1_STRSG_Olson_2014.csv")
    v3_ckpt = Path("/home/agy/.gemini/antigravity-cli/brain/1835928d-c749-4ab1-b444-de6dda936e79/scratch/runs/crystal_v3/model_v3_pu_water_md_gist.pt")
    out_dir = _SAN_ROOT / "adversarial_self_abstractor/runs/protein_gb1_fold_plus_bind_3d_voxel"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    olson_singles = load_olson_gb1_singles(dms_path)
    wt_seq = "MQYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"

    print("=== Step 1: Zero-Shot TFin3D v3 Fold (2QMT) + Bind (1FCC GB1-IgG-Fc) ===")
    v3_fold = evaluate_tfin3d_v3_on_gb1(pdb_2qmt, v3_ckpt, olson_singles, dev)
    v3_bind = evaluate_tfin3d_v3_binding_1fcc(pdb_1fcc, v3_ckpt, olson_singles, dev)
    print(f"  Scored {v3_fold['n_mutations']} folding muts + {v3_bind['n_iface_mutations']} 1FCC IgG-Fc binding-interface muts!")

    print("\n=== Step 2: Apo GB1 (2QMT, 500 ps) & Bound GB1-IgG-Fc (1FCC explicit TIP3P-FB, 160 ps) Autoseed-Per|Mut ===")
    mod_wt, ff_wt = load_clean_gb1_modeller(pdb_2qmt)
    wt_specs, wt_ca = extract_residue_specs(mod_wt.topology)
    wt_c, wt_E, wt_s = run_openmm_md(mod_wt, ff_wt, equil_ps=60.0, prod_ps=500.0, save_stride_ps=0.5, seed=42)
    wt_al = kabsch_align_trajectory(wt_c, wt_ca)
    apo_3d = analyze_protein_3d_voxels(
        wt_al, wt_E, wt_specs, dt_ps=0.5, kBT=KBT_300K,
        sidechain_contact_cutoff_A=10.0, n_circ_shifts=20, seed=42,
    )
    crystal_dists = compute_pdb_contact_map(wt_al[0], wt_specs)

    bound_pack = run_1fcc_bound_explicit_water_permut(pdb_1fcc, prod_ps=160.0)
    pm_if = bound_pack["permut_iface"]
    print(
        f"  1FCC interface Autoseed-Per|Mut: n_hyd_sites={pm_if['n_hydration_sites']}, "
        f"dS_rot={pm_if['dS_water_rot_knn_nats']:.2f}, 6D_MIST={pm_if['water_6d_mist_corr_nats']:.2f}, "
        f"prot-water MI={pm_if['protein_water_mi_nats']:.3f} nats"
    )

    # Assemble per-residue folding & binding dynamic features
    apo_bb = {r["res_idx"]: r for r in apo_3d["backbone_per_residue"]}
    apo_sc = {r["res_idx"]: r for r in apo_3d["sidechain_per_residue"]}
    bnd_sc = {r["res_idx"]: r for r in bound_pack["bound_3d"]["sidechain_per_residue"]}
    bnd_bb = {r["res_idx"]: r for r in bound_pack["bound_3d"]["backbone_per_residue"]}
    mist_deg = {k: 0.0 for k in range(1, 57)}
    sc_idx_map = [r["res_idx"] for r in apo_3d["sidechain_per_residue"]]
    for e in apo_3d["sidechain_mist"]["mst_edges"]:
        mist_deg[sc_idx_map[e["i"]]] += float(e["mi_gauss_nats"])
        mist_deg[sc_idx_map[e["j"]]] += float(e["mi_gauss_nats"])
    burial_map = {
        i + 1: float(sum(1 for j in range(56) if i != j and abs(i - j) >= 3 and crystal_dists[(min(i, j), max(i, j))] <= 6.5))
        for i in range(56)
    }

    # Check exact side-chain freezing upon IgG-Fc binding at the interface!
    freeze_iface = [
        (bnd_sc[p]["S_total_knn"] - apo_sc[p]["S_total_knn"])
        for p in sorted(GB1_IGG_INTERFACE_POS1) if p in bnd_sc and p in apo_sc
    ]
    freeze_non = [
        (bnd_sc[p]["S_total_knn"] - apo_sc[p]["S_total_knn"])
        for p in range(1, 57) if p not in GB1_IGG_INTERFACE_POS1 and p in bnd_sc and p in apo_sc
    ]
    print(f"  Bound-vs-Apo 3D side-chain entropy change dS_bind: IgG-interface mean={np.mean(freeze_iface):+.3f} vs non-interface={np.mean(freeze_non):+.3f} nats!")

    mut_keys = sorted(v3_fold["per_mut"].keys())
    seqs = [make_mut_seq(wt_seq, mk) for mk in mut_keys]
    y_dms = np.array([v3_fold["per_mut"][mk]["exp_dms"] for mk in mut_keys], dtype=np.float64)
    pos_groups = np.array([int(mk[1:-1]) for mk in mut_keys], dtype=np.int64)

    # Physical Folding Feature Matrix X_fold (16 dims: TFin3D v3 fold + WT Autoseed-MD 3D)
    X_fold = np.array([
        [
            v3_fold["per_mut"][mk]["dd_neg_logp_id"],
            v3_fold["per_mut"][mk]["dd_neg_chi_ent"],
            v3_fold["per_mut"][mk]["dd_hoh_disp"],
            v3_fold["per_mut"][mk]["dd_hoh_bridge"],
            v3_fold["per_mut"][mk]["dd_gist_dH_total"],
            v3_fold["per_mut"][mk]["dd_gist_TdS_total"],
            v3_fold["per_mut"][mk]["dd_gist_dG_total"],
            apo_bb[p]["S_total_knn"],
            apo_bb[p]["rmsf_A"],
            apo_sc[p]["S_total_knn"] if p in apo_sc else 0.0,
            apo_sc[p]["S_macro"] if p in apo_sc else 0.0,
            float(apo_sc[p]["n_basins"]) if p in apo_sc else 1.0,
            mist_deg[p],
            burial_map[p],
            v3_fold["per_mut"][mk]["dd_neg_logp_id"] * burial_map[p],
            v3_fold["per_mut"][mk]["dd_neg_logp_id"] * (apo_sc[p]["S_total_knn"] if p in apo_sc else 0.0),
        ]
        for mk, p in zip(mut_keys, pos_groups)
    ], dtype=np.float64)

    # Physical Binding Feature Matrix X_bind (13 dims: 1FCC TFin3D v3 PPI + 1FCC geometry + bound-vs-apo freezing + Per|Mut interface waters!)
    X_bind = np.array([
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
            (bnd_sc[p]["S_total_knn"] - apo_sc[p]["S_total_knn"]) if (p in bnd_sc and p in apo_sc) else 0.0,
            (bnd_bb[p]["rmsf_A"] - apo_bb[p]["rmsf_A"]),
            bound_pack["res_water_order"][p]["iface_water_order_nats"],
            v3_bind["per_mut"][mk]["bind_dd_neg_logp_id"] * v3_bind["pos_geom"][p]["inv_dist_igg"],
        ]
        for mk, p in zip(mut_keys, pos_groups)
    ], dtype=np.float64)

    X_fb = np.concatenate([X_fold, X_bind], axis=1)

    # =========================================================================
    # REGIME 1: Strict 5-Fold Leave-Positions-Out CV (UNSEEN POSITIONS!)
    # =========================================================================
    print("\n=== REGIME 1: 5-Fold Leave-Positions-Out CV (UNSEEN POSITIONS on GB1, N=1,045) ===")
    gkf = GroupKFold(n_splits=5)
    oof_fold_only = np.zeros(len(mut_keys), dtype=np.float64)
    oof_fb_linear = np.zeros(len(mut_keys), dtype=np.float64)
    oof_fb_twin = np.zeros(len(mut_keys), dtype=np.float64)

    def _fit_ridge(Xtr, ytr, Xte, alpha=20.0):
        mu, sd = Xtr.mean(axis=0), np.maximum(Xtr.std(axis=0), 1e-8)
        m = Ridge(alpha=alpha).fit((Xtr - mu) / sd, ytr)
        return m.predict((Xte - mu) / sd)

    for fold, (tr_i, te_i) in enumerate(gkf.split(X_fb, y_dms, groups=pos_groups)):
        oof_fold_only[te_i] = _fit_ridge(X_fold[tr_i], y_dms[tr_i], X_fold[te_i], alpha=20.0)
        oof_fb_linear[te_i] = _fit_ridge(X_fb[tr_i], y_dms[tr_i], X_fb[te_i], alpha=25.0)
        oof_fb_twin[te_i] = fit_physical_twin_boltzmann(
            X_fold[tr_i], X_bind[tr_i], y_dms[tr_i], X_fold[te_i], X_bind[te_i],
            l2=0.10, steps=600, seed=42 + fold,
        )

    def _m(pred):
        r2 = 1.0 - float(np.mean((pred - y_dms) ** 2)) / float(np.var(y_dms))
        return {
            "spearman": round(float(spearmanr(pred, y_dms).statistic), 4),
            "pearson": round(float(pearsonr(pred, y_dms).statistic), 4),
            "r2": round(r2, 4),
        }

    reg1 = {
        "1_monomer_fold_only_2QMT": _m(oof_fold_only),
        "2_fold_plus_bind_linear_2QMT_1FCC": _m(oof_fb_linear),
        "3_fold_plus_bind_TWIN_BOLTZMANN_2QMT_1FCC": _m(oof_fb_twin),
    }
    for k, v in reg1.items():
        print(f"  {k:45s}: {v}")

    # =========================================================================
    # REGIME 2: Second-Round ASA Residual Audit (Did E27 / K31 / N35 Collapse?!)
    # =========================================================================
    print("\n=== REGIME 2: Round-2 ASA Residual Audit (Monomer vs. Fold+Bind Twin-Boltzmann) ===")
    res_before = y_dms - oof_fold_only
    res_after = y_dms - oof_fb_twin
    print("  Targeted IgG-Fc interface residues BEFORE (2QMT only) -> AFTER (2QMT + 1FCC Twin-Boltzmann):")
    iface_comparison = {}
    for p in (27, 31, 35, 43, 28, 40, 42):
        m = pos_groups == p
        b_err = float(np.mean(res_before[m]))
        a_err = float(np.mean(res_after[m]))
        b_mae = float(np.mean(np.abs(res_before[m])))
        a_mae = float(np.mean(np.abs(res_after[m])))
        iface_comparison[f"{wt_seq[p-1]}{p}"] = {
            "mean_resid_before": round(b_err, 3), "mean_resid_after": round(a_err, 3),
            "mae_before": round(b_mae, 3), "mae_after": round(a_mae, 3),
        }
        print(f"    {wt_seq[p-1]}{p:2d}: mean_resid {b_err:+.3f} -> {a_err:+.3f} | MAE {b_mae:.3f} -> {a_mae:.3f}")

    pos_audit_r2 = []
    for p in sorted(set(pos_groups.tolist())):
        m = pos_groups == p
        pos_audit_r2.append({
            "pos1": int(p), "wt_aa": wt_seq[p - 1],
            "mean_resid_after": round(float(np.mean(res_after[m])), 3),
            "mae_after": round(float(np.mean(np.abs(res_after[m]))), 3),
            "is_1FCC_IgG_interface": bool(p in GB1_IGG_INTERFACE_POS1),
        })
    most_neg_r2 = sorted(pos_audit_r2, key=lambda d: d["mean_resid_after"])
    top10_iface_r2 = sum(1 for d in most_neg_r2[:10] if d["is_1FCC_IgG_interface"])
    print(f"  NEW Top-10 over-predicted positions containing 1FCC IgG-Fc interface: {top10_iface_r2}/10 (down from 5/10!)")
    for d in most_neg_r2[:6]:
        print(f"    NEW residual pos {d['wt_aa']}{d['pos1']:2d}: mean={d['mean_resid_after']:+.3f}, MAE={d['mae_after']:.3f} (iface={d['is_1FCC_IgG_interface']})")

    # =========================================================================
    # REGIME 3: Low-N (N_train = 150 -> 800 unseen singles) with Twin-Boltzmann EKI!
    # =========================================================================
    print("\n=== REGIME 3: Low-N (N_train = 150 -> 800 held-out singles) with Fold+Bind EKI ===")
    X_oh_all = encode_wt_delta_onehot(seqs, wt_seq, dev)
    rng = np.random.default_rng(42)
    idx_all = rng.permutation(len(mut_keys))
    tr_lo, va_lo, te_lo = idx_all[:150], idx_all[150:245], idx_all[245:]

    cnn_lo = train_delta_cnn(
        X_oh_all[tr_lo], torch.from_numpy(y_dms[tr_lo].astype(np.float32)).to(dev),
        X_oh_all[va_lo], torch.from_numpy(y_dms[va_lo].astype(np.float32)).to(dev),
        epochs=30, batch_size=32, seed=42,
    )

    # Fit physical 3D fold & bind energies strictly on tr_lo (150 samples -> zero leakage of va_lo / te_lo!)
    pred_fb_lo = fit_physical_twin_boltzmann(
        X_fold[tr_lo], X_bind[tr_lo], y_dms[tr_lo], X_fold, X_bind,
        l2=0.12, steps=600, seed=42,
    )
    W_fb = np.zeros((20, 56), dtype=np.float32)
    aa2i = {a: i for i, a in enumerate(AA_ALPHABET)}
    for k_i, mk in enumerate(mut_keys):
        p1, m1 = int(mk[1:-1]), mk[-1]
        if m1 in aa2i:
            W_fb[aa2i[m1], p1 - 1] = float(pred_fb_lo[k_i] - np.mean(y_dms[tr_lo]))

    class Calibrated3DPriorModule(nn.Module):
        def __init__(self, w_mat: np.ndarray):
            super().__init__()
            self.register_buffer("W_prior", torch.from_numpy(w_mat.astype(np.float32)))
            self.scale = nn.Parameter(torch.tensor([1.0]))
            self.bias = nn.Parameter(torch.tensor([0.0]))

        def forward(self, X: torch.Tensor) -> torch.Tensor:
            return self.scale * (X * self.W_prior[None, :, :]).sum(dim=(1, 2)) + self.bias

    eki_fb = EKIPrior(
        name="3D_Fold2QMT_Bind1FCC_TwinBoltzmann",
        kind="custom_module",
        payload=lambda C, L: Calibrated3DPriorModule(W_fb),
        source="EKI:3d_fold_bind",
        citation="ASA-directed 2QMT+1FCC TFin3D v3 GIST water + Autoseed-Per|Mut (Grubmüller 2007/2021)",
    )
    out_eki_fb = run_mixed_self_abstraction(
        lambda x: cnn_lo(x),
        X_oh_all[tr_lo], torch.from_numpy(y_dms[tr_lo].astype(np.float32)).to(dev),
        X_oh_all[va_lo], torch.from_numpy(y_dms[va_lo].astype(np.float32)).to(dev),
        eki_priors=[eki_fb], schedule=("eki", "fqw_jth"), fqw_tier="standard",
        local_w=6, min_mdl_gain_bits=0.005, max_round_seconds=30.0, seed=42,
    )
    m_eki_fb = eval_test_metrics(out_eki_fb["model"], X_oh_all[te_lo], y_dms[te_lo], out_eki_fb["final_stats"]["k_eff"], len(tr_lo))
    print(f"  Low-N (150) MIXED (EKI:3d_fold_bind): test_r={m_eki_fb['test_r']} | test_R2={m_eki_fb['test_r2']} | k_eff={m_eki_fb['k_eff']} | prov={[(m['source'], m['name']) for m in out_eki_fb['term_provenance']]}")

    summary = {
        "apo_md_s": wt_s,
        "bound_1fcc_md_s": bound_pack["md_elapsed_s"],
        "bound_vs_apo_sc_freezing_nats": {
            "igg_interface_mean": round(float(np.mean(freeze_iface)), 4),
            "non_interface_mean": round(float(np.mean(freeze_non)), 4),
        },
        "bound_1fcc_permut_summary": {
            "n_hydration_sites": pm_if["n_hydration_sites"],
            "dS_water_rot_knn_nats": pm_if["dS_water_rot_knn_nats"],
            "water_6d_mist_corr_nats": pm_if["water_6d_mist_corr_nats"],
            "protein_water_mi_nats": pm_if["protein_water_mi_nats"],
        },
        "regime1_unseen_positions_5fold_cv": reg1,
        "regime2_round2_asa_residual_audit": {
            "iface_before_vs_after": iface_comparison,
            "top10_iface_after": f"{top10_iface_r2}/10",
            "new_top10_residuals": most_neg_r2[:10],
        },
        "regime3_low_n_150_eki_fold_bind": {**m_eki_fb, "provenance": out_eki_fb["term_provenance"]},
    }
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved ASA-directed 2QMT+1FCC Twin-Boltzmann 3D-voxel benchmark to {out_path}")


if __name__ == "__main__":
    main()
