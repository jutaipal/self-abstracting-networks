"""Real All-Atom GPU Protein 3D-Voxel Autoseed-MD Benchmark (OpenMM 8.6 + AMBER14/GBNeck2).

Pushes Autoseed-MD from 2D analytical landscapes to REAL all-atom 3D protein molecular dynamics
on CUDA using Protein G GB1 (`2QMT.pdb`, 56 residues, 858 atoms) and real experimental DMS
fitness data (`SPG1_STRSG_Olson_2014.csv`):

  1. **Peptide 3D-Voxel Ground-Truth Audit (`G-V-G` / `G-L-G` tripeptide, 2 ns CUDA MD):**
     Tests exact 3D-voxel rotamer basin discovery, residence lifetimes, `S_qh` vs `S_knn`,
     and internal thermodynamic self-consistency (`-kBT ln(P_b/P_a)` vs `dH - T dS`) on a
     real quantum-calibrated molecular mechanics force field (`amber14-all + GBNeck2`).
  2. **Full 56-Residue WT GB1 (`2QMT.pdb`, 1.2 ns CUDA MD):**
     - Runs Kabsch SE(3) backbone alignment + exact det-1 `(N, Cα, C)` local-frame side-chain 3D voxels.
     - Autonomously discovers multi-state 3D rotamer basins & lifetimes across all 56 residues.
     - Measures core vs. surface 3D entropy (`S_qh` AND `S_knn`) and MIST coupling correction.
     - Checks whether top MIST-coupled 3D pairs recover real 3D physical contacts (<= 8.5 Å) in `2QMT.pdb`.
  3. **Exact Thermodynamic Folding Cycle (`WT` vs 6 real GB1 X->A mutants + `G-X-G` unfolded refs):**
     Computes force-field-offset-free `ddH_fold`, `-T ddS_fold (3D-Voxel + MIST)`, and `ddG_fold`
     for 6 real mutants spanning the full Olson 2014 DMS stability spectrum (`W43A`, `K28A`, `V39A`,
     `F30A`, `E19A`, `D40A`) and evaluates enthalpy, entropy, and combined free energy honestly!

Saves full JSON to `adversarial_self_abstractor/runs/protein_3d_voxel_autoseed_md/summary.json`.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
import numpy as np

import openmm
import openmm.app as app
import openmm.unit as unit

_SAN_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

from adversarial_self_abstractor.autoseed_md import (
    analyze_protein_3d_voxels,
    autoseed_md_basins,
    compute_basin_lifetimes_and_msm,
    compute_local_residue_frame_3d,
    decompose_within_voxel_thermodynamics,
    kabsch_align_trajectory,
    voxelize_trajectory,
)

STD_AA = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
BACKBONE_HEAVY = {"N", "CA", "C", "O", "OXT"}
KBT_300K = 0.596161  # kcal/mol at 300 K


def load_clean_gb1_modeller(pdb_path: Path, mutate_pos1_to_ala: int | None = None, excise_gxg_pos1: int | None = None):
    """Build clean OpenMM Modeller for WT GB1, an X->ALA point mutant, or an exact `G-X-G` tripeptide."""
    pdb = app.PDBFile(str(pdb_path))
    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.deleteWater()
    non_std = [r for r in modeller.topology.residues() if r.name not in STD_AA]
    if non_std:
        modeller.delete(non_std)

    residues = list(modeller.topology.residues())

    if excise_gxg_pos1 is not None:
        # Keep only [pos1-2, pos1-1, pos1] (0-indexed) and mutate flanking residues to GLY!
        idx0 = excise_gxg_pos1 - 1
        keep = {idx0 - 1, idx0, idx0 + 1}
        del_res = [r for k, r in enumerate(residues) if k not in keep]
        modeller.delete(del_res)
        tri = list(modeller.topology.residues())
        del_atoms = []
        # Strip flanking residues (0 and 2) to GLY (keep only N, CA, C, O)
        for flank_r in (tri[0], tri[2]):
            flank_r.name = "GLY"
            for a in flank_r.atoms():
                if a.name not in {"N", "CA", "C", "O"}:
                    del_atoms.append(a)
        # Optionally strip central residue (1) to ALA (keep N, CA, C, O, CB)
        if mutate_pos1_to_ala is not None:
            tri[1].name = "ALA"
            for a in tri[1].atoms():
                if a.name not in {"N", "CA", "C", "O", "CB"}:
                    del_atoms.append(a)
        else:
            # Strip existing hydrogens so addHydrogens rebuilds consistently
            for a in tri[1].atoms():
                if a.element is not None and a.element.symbol == "H":
                    del_atoms.append(a)
        if del_atoms:
            modeller.delete(del_atoms)
        # Add C-terminal carboxylate OXT to the excised tripeptide so AMBER14 CGLY template matches cleanly
        tri = list(modeller.topology.residues())
        c_res = tri[-1]
        c_atoms = {a.name: a for a in c_res.atoms()}
        if "OXT" not in c_atoms:
            pos_nm = np.array([[p.x, p.y, p.z] for p in modeller.positions.value_in_unit(unit.nanometer)])
            r_ca = pos_nm[c_atoms["CA"].index]
            r_c = pos_nm[c_atoms["C"].index]
            r_o = pos_nm[c_atoms["O"].index]
            v = (r_c - r_ca) / max(np.linalg.norm(r_c - r_ca), 1e-9) + (r_c - r_o) / max(np.linalg.norm(r_c - r_o), 1e-9)
            r_oxt = r_c + 0.125 * (v / max(np.linalg.norm(v), 1e-9))
            oxt = modeller.topology.addAtom("OXT", app.element.oxygen, c_res)
            modeller.topology.addBond(c_atoms["C"], oxt)
            new_pos = list(modeller.positions.value_in_unit(unit.nanometer))
            new_pos.append(openmm.Vec3(float(r_oxt[0]), float(r_oxt[1]), float(r_oxt[2])))
            modeller.positions = new_pos * unit.nanometer
    else:
        del_atoms = []
        for k, r in enumerate(residues):
            if mutate_pos1_to_ala is not None and (k + 1) == mutate_pos1_to_ala:
                r.name = "ALA"
                for a in r.atoms():
                    if a.name not in {"N", "CA", "C", "O", "CB"}:
                        del_atoms.append(a)
            else:
                for a in r.atoms():
                    if a.element is not None and a.element.symbol == "H":
                        del_atoms.append(a)
        if del_atoms:
            modeller.delete(del_atoms)

    ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    modeller.addHydrogens(ff)
    return modeller, ff


def extract_residue_specs(topology: app.Topology) -> tuple[list[dict], np.ndarray]:
    """Extract per-residue `(N, Cα, C)` and distal side-chain heavy-atom indices for 3D-voxel analysis."""
    specs = []
    ca_indices = []
    for k, res in enumerate(topology.residues()):
        atom_map = {a.name: a.index for a in res.atoms()}
        n_idx = atom_map["N"]
        ca_idx = atom_map["CA"]
        c_idx = atom_map["C"]
        ca_indices.append(ca_idx)

        # Distal side-chain heavy atoms (beyond CB if present, else CB for ALA, empty for GLY)
        heavy_sc = [
            a.index for a in res.atoms()
            if a.element is not None and a.element.symbol != "H" and a.name not in BACKBONE_HEAVY
        ]
        distal_sc = [
            a.index for a in res.atoms()
            if a.element is not None and a.element.symbol != "H" and a.name not in (BACKBONE_HEAVY | {"CB"})
        ]
        sc_use = distal_sc if distal_sc else heavy_sc
        specs.append({
            "res_idx": k + 1,
            "label": f"{AA3_TO_1.get(res.name, 'X')}{k + 1}",
            "resname": res.name,
            "n_idx": n_idx,
            "ca_idx": ca_idx,
            "c_idx": c_idx,
            "sc_indices": sc_use,
        })
    return specs, np.asarray(ca_indices, dtype=np.int64)


def run_openmm_md(
    modeller: app.Modeller,
    ff: app.ForceField,
    equil_ps: float = 50.0,
    prod_ps: float = 500.0,
    save_stride_ps: float = 0.5,
    temp_K: float = 300.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run all-atom Langevin MD on OpenMM CUDA with AMBER14 + GBNeck2 implicit solvent.

    Returns `(coords_A: (T, N_atoms, 3), energies_kcal: (T,), elapsed_s)`.
    """
    t0 = time.perf_counter()
    system = ff.createSystem(modeller.topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds)
    integrator = openmm.LangevinMiddleIntegrator(
        temp_K * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds
    )
    integrator.setRandomNumberSeed(int(seed))
    plat = openmm.Platform.getPlatformByName("CUDA")
    sim = app.Simulation(modeller.topology, system, integrator, plat)
    sim.context.setPositions(modeller.positions)
    sim.minimizeEnergy(maxIterations=300)
    sim.context.setVelocitiesToTemperature(temp_K * unit.kelvin, int(seed) + 1000)

    equil_steps = int(round(equil_ps / 0.002))
    stride_steps = int(round(save_stride_ps / 0.002))
    n_frames = int(round(prod_ps / save_stride_ps))

    sim.step(equil_steps)
    n_atoms = modeller.topology.getNumAtoms()
    coords = np.zeros((n_frames, n_atoms, 3), dtype=np.float64)
    energies = np.zeros(n_frames, dtype=np.float64)

    for f in range(n_frames):
        sim.step(stride_steps)
        st = sim.context.getState(getPositions=True, getEnergy=True)
        pos_nm = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        coords[f] = pos_nm * 10.0  # nm -> Å
        energies[f] = st.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)

    return coords, energies, round(time.perf_counter() - t0, 2)


def compute_pdb_contact_map(coords0: np.ndarray, specs: list[dict], cutoff_A: float = 8.5) -> dict[tuple[int, int], float]:
    """Compute heavy-atom minimum distance between all residue pairs in starting crystal structure."""
    # Use Cα-Cα or side-chain centroid distance; here we use Cα distance + SC centroid min distance
    dists = {}
    n = len(specs)
    for i in range(n):
        idx_i = specs[i]["sc_indices"] or [specs[i]["ca_idx"]]
        pi = coords0[idx_i]
        for j in range(i + 1, n):
            idx_j = specs[j]["sc_indices"] or [specs[j]["ca_idx"]]
            pj = coords0[idx_j]
            d_min = float(np.min(np.linalg.norm(pi[:, None, :] - pj[None, :, :], axis=-1)))
            dists[(i, j)] = d_min
    return dists


def load_olson_gb1_singles(csv_path: Path, offset: int = 226) -> dict[str, float]:
    out = {}
    with open(csv_path) as fh:
        for row in csv.DictReader(fh):
            m = row["mutant"]
            if ":" in m:
                continue
            wt_aa, pos_full, mut_aa = m[0], int(m[1:-1]), m[-1]
            pos1 = pos_full - offset
            if 1 <= pos1 <= 56:
                out[f"{wt_aa}{pos1}{mut_aa}"] = float(row["DMS_score"])
    return out


def main():
    pdb_path = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data/2QMT.pdb")
    dms_path = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data/DMS_ProteinGym_substitutions/SPG1_STRSG_Olson_2014.csv")
    out_dir = _SAN_ROOT / "adversarial_self_abstractor/runs/protein_3d_voxel_autoseed_md"
    out_dir.mkdir(parents=True, exist_ok=True)
    olson_dms = load_olson_gb1_singles(dms_path)

    # =========================================================================
    # EXPERIMENT 1: Real OpenMM Tripeptide G-V-G (2 ns CUDA MD) — 3D-Voxel Audit
    # =========================================================================
    print("=== EXP 1: Real OpenMM AMBER14/GBNeck2 G-V-G Tripeptide (2.0 ns, 4000 frames) ===")
    mod_tri, ff_tri = load_clean_gb1_modeller(pdb_path, excise_gxg_pos1=39)  # V39 -> G-V-G
    tri_specs, tri_ca = extract_residue_specs(mod_tri.topology)
    tri_coords, tri_E, tri_s = run_openmm_md(mod_tri, ff_tri, equil_ps=100.0, prod_ps=2000.0, save_stride_ps=0.5, seed=7)
    r_val_3d = compute_local_residue_frame_3d(
        tri_coords, tri_specs[1]["n_idx"], tri_specs[1]["ca_idx"], tri_specs[1]["c_idx"], tri_specs[1]["sc_indices"]
    )
    lo = r_val_3d.min(axis=0) - 0.25
    hi = r_val_3d.max(axis=0) + 0.25
    vox_A = 0.25
    nb = [max(4, min(32, int(math.ceil((hi[d] - lo[d]) / vox_A)))) for d in range(3)]
    bnds = [(float(lo[d]), float(lo[d] + nb[d] * vox_A)) for d in range(3)]
    vox_t, _, _ = voxelize_trajectory(r_val_3d, bounds=bnds, n_bins=nb, periodic=False)
    bas_t = autoseed_md_basins(vox_t, n_bins=nb, periodic=False, min_peak_count=40, smooth_radius=1, merge_radius=2)
    kin_t = compute_basin_lifetimes_and_msm(bas_t["basin_ids"], dt=0.5, lag=1)
    th_t = decompose_within_voxel_thermodynamics(
        r_val_3d, tri_E, bas_t["basin_ids"], bounds=bnds, periodic=False, kBT=KBT_300K, entropy_method="quasi_harmonic"
    )
    print(f"  G-V-G runtime={tri_s}s | discovered 3D rotamer basins={bas_t['n_basins']} | max_SC_err={th_t['max_self_consistency_err']} kcal/mol")
    for b, k in zip(th_t["per_basin"], kin_t["basin_kinetics"]):
        print(f"    Basin {b['basin']}: pop={b['population']:.3f}, life={k['mean_lifetime']:.1f} ps, H={b['enthalpy_H']:.2f}, S_qh={b['S_within_qh']:.3f}, S_knn={b['S_within_knn']:.3f}, F={b['F_basin']:.2f}")
    for sc_p in th_t["self_consistency_pairs"]:
        print(f"    Self-consistency {sc_p['pair']}: dF_occ={sc_p['dF_occ']:.3f} vs dF_thermo={sc_p['dF_thermo']:.3f} (err={sc_p['abs_err']:.3f} kcal/mol)")

    # =========================================================================
    # EXPERIMENT 2: Real 56-Residue WT GB1 (2QMT.pdb, 1.2 ns CUDA MD)
    # =========================================================================
    print("\n=== EXP 2: Real 56-Residue WT GB1 (2QMT.pdb, 1.2 ns CUDA MD, 2400 frames) ===")
    mod_wt, ff_wt = load_clean_gb1_modeller(pdb_path)
    wt_specs, wt_ca = extract_residue_specs(mod_wt.topology)
    wt_coords, wt_E, wt_s = run_openmm_md(mod_wt, ff_wt, equil_ps=100.0, prod_ps=1200.0, save_stride_ps=0.5, seed=42)
    wt_aligned = kabsch_align_trajectory(wt_coords, wt_ca)
    wt_3d = analyze_protein_3d_voxels(wt_aligned, wt_E, wt_specs, dt_ps=0.5, kBT=KBT_300K, seed=42)

    # Check how many top side-chain MIST pairs are genuine 3D physical contacts (<= 8.5 Å) in crystal 2QMT!
    crystal_dists = compute_pdb_contact_map(wt_aligned[0], wt_specs)
    sc_idx_map = [r["res_idx"] - 1 for r in wt_3d["sidechain_per_residue"]]
    sc_top_annotated = []
    hits_top10_seqsep3 = 0
    count_seqsep3 = 0
    for p in wt_3d["sidechain_mist"]["top_pairs"]:
        ri, rj = sc_idx_map[p["i"]], sc_idx_map[p["j"]]
        pair_k = (min(ri, rj), max(ri, rj))
        d_cryst = crystal_dists[pair_k]
        seq_sep = abs(ri - rj)
        entry = {**p, "seq_sep": seq_sep, "crystal_dist_A": round(d_cryst, 2), "is_contact_8.5A": bool(d_cryst <= 8.5)}
        sc_top_annotated.append(entry)
        if seq_sep >= 3 and count_seqsep3 < 10:
            count_seqsep3 += 1
            if d_cryst <= 8.5:
                hits_top10_seqsep3 += 1

    # Core vs surface 3D side-chain entropy contrast
    # Count heavy-atom neighbors within 6.5 Å in crystal structure as burial metric
    burial = {}
    for i in range(len(wt_specs)):
        nbrs = sum(1 for j in range(len(wt_specs)) if i != j and abs(i - j) >= 3 and crystal_dists[(min(i, j), max(i, j))] <= 6.5)
        burial[wt_specs[i]["label"]] = nbrs
    core_sc = [r for r in wt_3d["sidechain_per_residue"] if burial[r["label"]] >= 5 and r["label"][0] != "A"]
    surf_sc = [r for r in wt_3d["sidechain_per_residue"] if burial[r["label"]] <= 2 and r["label"][0] != "A"]
    mean_core_S = float(np.mean([r["S_total_qh"] for r in core_sc])) if core_sc else 0.0
    mean_surf_S = float(np.mean([r["S_total_qh"] for r in surf_sc])) if surf_sc else 0.0
    mean_core_S_knn = float(np.mean([r["S_total_knn"] for r in core_sc])) if core_sc else 0.0
    mean_surf_S_knn = float(np.mean([r["S_total_knn"] for r in surf_sc])) if surf_sc else 0.0

    print(f"  WT GB1 runtime={wt_s}s | H={wt_3d['H_mean_kcal']} +/- {wt_3d['H_se_kcal']} kcal/mol")
    print(f"  Backbone 3D S: 1st={wt_3d['S_backbone_1st_qh_nats']} - MIST={wt_3d['S_backbone_mist_corr_nats']} => {wt_3d['S_backbone_mist_qh_nats']} nats")
    print(f"  Sidechain 3D S: 1st={wt_3d['S_sidechain_1st_qh_nats']} - MIST={wt_3d['S_sidechain_mist_corr_nats']} => {wt_3d['S_sidechain_mist_qh_nats']} nats")
    print(f"  Total 3D+MIST TS: QH={wt_3d['TS_total_3d_mist_qh_kcal']} kcal/mol | kNN={wt_3d['TS_total_3d_mist_knn_kcal']} kcal/mol")
    print(f"  Multi-state 3D rotamer residues: {wt_3d['n_multistate_sidechains']}/{wt_3d['n_sidechain_sites']}")
    print(f"  Buried core mean S (n={len(core_sc)}): QH={mean_core_S:.3f}, kNN={mean_core_S_knn:.3f} vs Surface (n={len(surf_sc)}): QH={mean_surf_S:.3f}, kNN={mean_surf_S_knn:.3f} nats!")
    print(f"  Top non-local (|i-j|>=3) side-chain MIST contacts <= 8.5 A: {hits_top10_seqsep3}/{count_seqsep3}")
    for e in sc_top_annotated[:8]:
        print(f"    MIST pair {e['label_i']}-{e['label_j']}: MI={e['mi_gauss_nats']} nats, seq_sep={e['seq_sep']}, cryst={e['crystal_dist_A']} A")

    # =========================================================================
    # EXPERIMENT 3: Exact Folding Thermodynamic Cycle vs Real Olson 2014 DMS!
    # =========================================================================
    print("\n=== EXP 3: WT vs 6 Real GB1 Mutants (Exact Folded + G-X-G Cycle vs Olson 2014 DMS) ===")
    mutants = [
        ("W43A", 43),  # Dead core Trp (DMS = -4.605)
        ("K28A", 28),  # Strongly deleterious helix Lys (DMS = -2.447)
        ("V39A", 39),  # Strongly destabilizing core Val (DMS = -2.382)
        ("F30A", 30),  # Destabilizing core Phe (DMS = -0.988)
        ("E19A", 19),  # Benign/stabilizing surface Glu (DMS = +0.926)
        ("D40A", 40),  # Benign/stabilizing surface Asp (DMS = +1.276)
    ]

    # Run G-A-G unfolded reference once (shared by all X->A mutants; use position 39 backbone template)
    mod_gag, ff_gag = load_clean_gb1_modeller(pdb_path, mutate_pos1_to_ala=39, excise_gxg_pos1=39)
    gag_specs, gag_ca = extract_residue_specs(mod_gag.topology)
    gag_coords, gag_E, _ = run_openmm_md(mod_gag, ff_gag, equil_ps=60.0, prod_ps=500.0, save_stride_ps=0.5, seed=100)
    gag_3d = analyze_protein_3d_voxels(kabsch_align_trajectory(gag_coords, gag_ca), gag_E, gag_specs, dt_ps=0.5, kBT=KBT_300K, seed=100)

    mut_results = []
    for m_idx, (m_name, pos1) in enumerate(mutants):
        # 1. Folded mutant GB1 MD (500 ps CUDA, ~45s)
        mod_m, ff_m = load_clean_gb1_modeller(pdb_path, mutate_pos1_to_ala=pos1)
        m_specs, m_ca = extract_residue_specs(mod_m.topology)
        m_coords, m_E, m_s = run_openmm_md(mod_m, ff_m, equil_ps=80.0, prod_ps=500.0, save_stride_ps=0.5, seed=200 + m_idx)
        m_3d = analyze_protein_3d_voxels(kabsch_align_trajectory(m_coords, m_ca), m_E, m_specs, dt_ps=0.5, kBT=KBT_300K, seed=200 + m_idx)

        # 2. Unfolded WT G-X-G tripeptide MD (500 ps CUDA, ~3s)
        mod_gxg, ff_gxg = load_clean_gb1_modeller(pdb_path, excise_gxg_pos1=pos1)
        gxg_specs, gxg_ca = extract_residue_specs(mod_gxg.topology)
        gxg_coords, gxg_E, _ = run_openmm_md(mod_gxg, ff_gxg, equil_ps=60.0, prod_ps=500.0, save_stride_ps=0.5, seed=300 + m_idx)
        gxg_3d = analyze_protein_3d_voxels(kabsch_align_trajectory(gxg_coords, gxg_ca), gxg_E, gxg_specs, dt_ps=0.5, kBT=KBT_300K, seed=300 + m_idx)

        # Exact Thermodynamic Cycle (positive ddG = destabilizing!):
        # ddH = (H_mut_fold - H_wt_fold) - (H_GAG_unf - H_GXG_unf)
        ddH = (m_3d["H_mean_kcal"] - wt_3d["H_mean_kcal"]) - (gag_3d["H_mean_kcal"] - gxg_3d["H_mean_kcal"])
        ddH_se = math.sqrt(m_3d["H_se_kcal"] ** 2 + wt_3d["H_se_kcal"] ** 2 + gag_3d["H_se_kcal"] ** 2 + gxg_3d["H_se_kcal"] ** 2)
        # -T ddS = -kBT * [ (S_mut_fold - S_wt_fold) - (S_GAG_unf - S_GXG_unf) ]
        ddS_qh = (m_3d["S_total_3d_mist_qh_nats"] - wt_3d["S_total_3d_mist_qh_nats"]) - (
            gag_3d["S_total_3d_mist_qh_nats"] - gxg_3d["S_total_3d_mist_qh_nats"]
        )
        ddS_knn = (m_3d["S_total_3d_mist_knn_nats"] - wt_3d["S_total_3d_mist_knn_nats"]) - (
            gag_3d["S_total_3d_mist_knn_nats"] - gxg_3d["S_total_3d_mist_knn_nats"]
        )
        neg_TdS_qh = -KBT_300K * ddS_qh
        neg_TdS_knn = -KBT_300K * ddS_knn
        ddG_qh = ddH + neg_TdS_qh
        ddG_knn = ddH + neg_TdS_knn

        # Also isolate local + surrounding protein 3D entropy change in folded state alone!
        dS_fold_rest_qh = (m_3d["S_total_3d_mist_qh_nats"] - wt_3d["S_total_3d_mist_qh_nats"])
        dms_exp = olson_dms[m_name]
        rec = {
            "mutant": m_name,
            "exp_dms_score": round(dms_exp, 4),
            "ddH_kcal": round(ddH, 3),
            "ddH_se_kcal": round(ddH_se, 3),
            "neg_T_ddS_qh_kcal": round(neg_TdS_qh, 3),
            "neg_T_ddS_knn_kcal": round(neg_TdS_knn, 3),
            "ddG_qh_kcal": round(ddG_qh, 3),
            "ddG_knn_kcal": round(ddG_knn, 3),
            "dS_fold_total_nats": round(dS_fold_rest_qh, 3),
            "elapsed_s": m_s,
        }
        mut_results.append(rec)
        print(
            f"  {m_name:5s} | exp_DMS={dms_exp:+6.3f} | ddH={ddH:+7.2f}±{ddH_se:.2f} | "
            f"-TddS(QH)={neg_TdS_qh:+6.2f} (kNN={neg_TdS_knn:+6.2f}) | ddG(QH)={ddG_qh:+7.2f} (kNN={ddG_knn:+7.2f}) kcal/mol ({m_s}s)"
        )

    # Correlations with real experimental -DMS_score (destabilization!)
    exp_destab = np.array([-r["exp_dms_score"] for r in mut_results], dtype=np.float64)
    ddH_arr = np.array([r["ddH_kcal"] for r in mut_results], dtype=np.float64)
    neg_TdS_arr = np.array([r["neg_T_ddS_qh_kcal"] for r in mut_results], dtype=np.float64)
    ddG_qh_arr = np.array([r["ddG_qh_kcal"] for r in mut_results], dtype=np.float64)
    ddG_knn_arr = np.array([r["ddG_knn_kcal"] for r in mut_results], dtype=np.float64)

    def _corr(a, b):
        return round(float(np.corrcoef(a, b)[0, 1]), 4) if np.std(a) > 1e-8 and np.std(b) > 1e-8 else 0.0

    corrs = {
        "r_ddH_vs_destab": _corr(ddH_arr, exp_destab),
        "r_neg_T_ddS_vs_destab": _corr(neg_TdS_arr, exp_destab),
        "r_ddG_qh_vs_destab": _corr(ddG_qh_arr, exp_destab),
        "r_ddG_knn_vs_destab": _corr(ddG_knn_arr, exp_destab),
        "r_ddH_vs_TdS_compensation": _corr(ddH_arr, -neg_TdS_arr),
    }
    print("\n=== CORRELATIONS WITH REAL OLSON 2014 EXPERIMENTAL DESTABILIZATION (-DMS) ===")
    print(" ", corrs)

    summary = {
        "exp1_tripeptide_GVG_2ns": {
            "elapsed_s": tri_s,
            "n_basins": bas_t["n_basins"],
            "thermo": th_t,
            "kinetics": kin_t["basin_kinetics"],
        },
        "exp2_wt_gb1_1p2ns": {
            "elapsed_s": wt_s,
            "summary": {k: v for k, v in wt_3d.items() if k not in ("backbone_per_residue", "sidechain_per_residue", "backbone_mist", "sidechain_mist")},
            "core_vs_surface_entropy": {
                "n_core": len(core_sc), "core_mean_S_qh": round(mean_core_S, 4), "core_mean_S_knn": round(mean_core_S_knn, 4),
                "n_surface": len(surf_sc), "surf_mean_S_qh": round(mean_surf_S, 4), "surf_mean_S_knn": round(mean_surf_S_knn, 4),
            },
            "top_sidechain_mist_pairs": sc_top_annotated,
            "nonlocal_mist_contact_hits_top10": f"{hits_top10_seqsep3}/{count_seqsep3}",
        },
        "exp3_gb1_mutant_cycle_vs_olson2014": {
            "mutants": mut_results,
            "correlations": corrs,
        },
    }
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved full protein 3D-voxel Autoseed-MD benchmark to {out_path}")


if __name__ == "__main__":
    main()
