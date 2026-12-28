"""Real Explicit-Solvent OpenMM CUDA Validation of Autoseed-Per|Mut on Protein G GB1 (2QMT.pdb).

Validates the unified `(Protein + Explicit Water)` 3D-voxel thermodynamics engine combining:
  - 3D Autoseed local-maxima hydration site discovery (`autoseed_md.py`, zero arbitrary k),
  - Grubmüller Permutation Reduction (`Per|Mut`; Reinhard & Grubmüller 2007; Heinz & Grubmüller
    2020/2021; Morgunova, Nagy, ..., Grubmüller & Taipale 2025) with exact SO(3)/C_2v rotational
    entropy and physical water-molecule residence lifetimes,
  - Unified circular-shift null-corrected MIST over `Protein U Water` recovering protein-protein,
    water-water (cooperative bridging networks), and protein-water coupled motion!

Runs 400 ps of explicit TIP3P-FB + AMBER14SB GPU MD of GB1 (`2QMT.pdb`) and audits:
  1. **Polar salt-bridge pocket (`E27-K31`)** — structured bridging waters, long residence times,
     strong rotational + translational ordering entropy, protein-water & water-water MIST edges.
  2. **Hydrophobic core/surface patch (`W43-V39-F52`)** — contrasting hydrophobic hydration shell.
  3. **Pure Bulk-Water Control** — verifies near-zero excess rotational/translational ordering
     and short bulk exchange lifetimes (falsification control against false frozen waters!).

Saves full JSON to `adversarial_self_abstractor/runs/protein_explicit_water_permut_gb1/summary.json`.
"""
from __future__ import annotations

import json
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
    analyze_unified_protein_water_permut,
    kabsch_align_trajectory,
    permutation_reduce_waters,
)
from adversarial_self_abstractor.protein_dms.run_protein_3d_voxel_md import (
    KBT_300K,
    STD_AA,
    extract_residue_specs,
)


def main():
    pdb_path = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data/2QMT.pdb")
    out_dir = _SAN_ROOT / "adversarial_self_abstractor/runs/protein_explicit_water_permut_gb1"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    pdb = app.PDBFile(str(pdb_path))
    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.deleteWater()
    non_std = [r for r in modeller.topology.residues() if r.name not in STD_AA]
    if non_std:
        modeller.delete(non_std)

    ff = app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
    modeller.addHydrogens(ff)
    modeller.addSolvent(ff, model="tip3p", padding=0.85 * unit.nanometer, neutralize=True)

    # Identify protein atoms and water (O, H1, H2) triples
    prot_atoms = []
    water_triples = []
    for res in modeller.topology.residues():
        if res.name in STD_AA:
            for a in res.atoms():
                prot_atoms.append(a.index)
        elif res.name == "HOH":
            amap = {a.name: a.index for a in res.atoms()}
            if "O" in amap and "H1" in amap and "H2" in amap:
                water_triples.append((amap["O"], amap["H1"], amap["H2"]))

    prot_atoms_arr = np.asarray(prot_atoms, dtype=np.int64)
    w_O_idx = np.asarray([t[0] for t in water_triples], dtype=np.int64)
    w_H1_idx = np.asarray([t[1] for t in water_triples], dtype=np.int64)
    w_H2_idx = np.asarray([t[2] for t in water_triples], dtype=np.int64)
    print(f"Explicit-solvent GB1: {len(prot_atoms_arr)} protein atoms, {len(water_triples)} TIP3P-FB waters, total={modeller.topology.getNumAtoms()} atoms")

    # Build protein-only topology slice for residue_specs
    prot_mod = app.Modeller(modeller.topology, modeller.positions)
    prot_mod.deleteWater()
    ions = [r for r in prot_mod.topology.residues() if r.name not in STD_AA]
    if ions:
        prot_mod.delete(ions)
    specs, ca_idx = extract_residue_specs(prot_mod.topology)

    system = ff.createSystem(
        modeller.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=0.9 * unit.nanometer,
        constraints=app.HBonds,
    )
    system.addForce(openmm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 25))
    integrator = openmm.LangevinMiddleIntegrator(300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
    integrator.setRandomNumberSeed(42)
    plat = openmm.Platform.getPlatformByName("CUDA")
    sim = app.Simulation(modeller.topology, system, integrator, plat)
    sim.context.setPositions(modeller.positions)
    sim.minimizeEnergy(maxIterations=300)
    sim.context.setVelocitiesToTemperature(300.0 * unit.kelvin, 1042)

    # Equilibrate 50 ps (25,000 steps), then produce 400 ps (800 frames @ 0.5 ps stride)
    print("Equilibrating 50 ps NPT...")
    sim.step(25000)
    n_frames = 800
    stride_steps = 250  # 0.5 ps
    dt_ps = 0.5

    prot_xyz = np.zeros((n_frames, len(prot_atoms_arr), 3), dtype=np.float64)
    wO_xyz = np.zeros((n_frames, len(w_O_idx), 3), dtype=np.float64)
    wH1_xyz = np.zeros((n_frames, len(w_O_idx), 3), dtype=np.float64)
    wH2_xyz = np.zeros((n_frames, len(w_O_idx), 3), dtype=np.float64)
    energies = np.zeros(n_frames, dtype=np.float64)

    t_md0 = time.perf_counter()
    print(f"Running 400 ps explicit-solvent production ({n_frames} frames)...")
    for f in range(n_frames):
        sim.step(stride_steps)
        st = sim.context.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=False)
        pos_A = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer) * 10.0
        box_vecs = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer) * 10.0
        box_L = np.diag(box_vecs)  # orthorhombic box side lengths in Å

        p_f = pos_A[prot_atoms_arr]
        p_com = p_f.mean(axis=0)
        # Minimum-image wrap every water molecule's O (and move H1, H2 by the EXACT same integer box shift!)
        o_f = pos_A[w_O_idx]
        shift = -np.round((o_f - p_com[None, :]) / box_L[None, :]) * box_L[None, :]
        prot_xyz[f] = p_f
        wO_xyz[f] = o_f + shift
        wH1_xyz[f] = pos_A[w_H1_idx] + shift
        wH2_xyz[f] = pos_A[w_H2_idx] + shift
        energies[f] = st.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)

    md_s = round(time.perf_counter() - t_md0, 2)
    print(f"400 ps explicit-solvent CUDA MD completed in {md_s}s ({0.4/md_s*86400:.1f} ns/day)!")

    # Joint SE(3) Kabsch alignment of protein + all wrapped explicit waters onto frame 0's GB1 Cα core!
    ref_ca = prot_xyz[0, ca_idx]
    ref_com = ref_ca.mean(axis=0)
    P = ref_ca - ref_com
    prot_al = np.empty_like(prot_xyz)
    wO_al = np.empty_like(wO_xyz)
    wH1_al = np.empty_like(wH1_xyz)
    wH2_al = np.empty_like(wH2_xyz)
    prot_al[0] = prot_xyz[0] - ref_com
    wO_al[0] = wO_xyz[0] - ref_com
    wH1_al[0] = wH1_xyz[0] - ref_com
    wH2_al[0] = wH2_xyz[0] - ref_com

    for f in range(1, n_frames):
        sub = prot_xyz[f, ca_idx]
        com = sub.mean(axis=0)
        Q = sub - com
        U, _, Vt = np.linalg.svd(Q.T @ P)
        D = np.diag([1.0, 1.0, -1.0 if np.linalg.det(Vt.T @ U.T) < 0.0 else 1.0])
        R = Vt.T @ D @ U.T
        prot_al[f] = (prot_xyz[f] - com) @ R.T
        wO_al[f] = (wO_xyz[f] - com) @ R.T
        wH1_al[f] = (wH1_xyz[f] - com) @ R.T
        wH2_al[f] = (wH2_xyz[f] - com) @ R.T

    # 1. Polar salt-bridge hydration pocket: midpoint of E27 and K31 side chains!
    c_e27 = prot_al[:, specs[26]["sc_indices"], :].mean(axis=(0, 1))
    c_k31 = prot_al[:, specs[30]["sc_indices"], :].mean(axis=(0, 1))
    ctr_polar = 0.5 * (c_e27 + c_k31)
    res_polar = analyze_unified_protein_water_permut(
        prot_al, wO_al, wH1_al, wH2_al, energies, specs,
        center_xyz=ctr_polar, shell_radius_A=8.0, dt_ps=dt_ps, kBT=KBT_300K,
        voxel_size_water_A=0.50, min_g_peak=1.8, contact_cutoff_A=6.5, n_circ_shifts=20, seed=42,
    )

    # 2. Hydrophobic core/edge patch: W43 / V39 region!
    c_w43 = prot_al[:, specs[42]["sc_indices"], :].mean(axis=(0, 1))
    c_v39 = prot_al[:, specs[38]["sc_indices"], :].mean(axis=(0, 1))
    ctr_hydro = 0.5 * (c_w43 + c_v39)
    res_hydro = analyze_unified_protein_water_permut(
        prot_al, wO_al, wH1_al, wH2_al, energies, specs,
        center_xyz=ctr_hydro, shell_radius_A=8.0, dt_ps=dt_ps, kBT=KBT_300K,
        voxel_size_water_A=0.50, min_g_peak=1.8, contact_cutoff_A=6.5, n_circ_shifts=20, seed=43,
    )

    # 3. Pure Bulk-Water Control: pick a point 13 A outside the protein surface along +x (inside periodic box)
    #    Check BOTH Autoseed false-peak rate AND Per|Mut excess entropy on 5 fixed bulk grid points!
    max_prot_x = float(np.max(prot_al[0, :, 0]))
    ctr_bulk = np.array([max_prot_x + 6.0, 0.0, 0.0], dtype=np.float64)
    res_bulk_auto = analyze_unified_protein_water_permut(
        prot_al, wO_al, wH1_al, wH2_al, energies, specs,
        center_xyz=ctr_bulk, shell_radius_A=4.5, dt_ps=dt_ps, kBT=KBT_300K,
        voxel_size_water_A=0.50, min_g_peak=1.8, contact_cutoff_A=5.0, n_circ_shifts=20, seed=44,
    )
    # Also evaluate Per|Mut on 4 fixed probe points in bulk water to measure baseline bulk rot/trans entropy & residence!
    bulk_probes = ctr_bulk[None, :] + np.array([[0.0, 0.0, 0.0], [3.1, 0.0, 0.0], [0.0, 3.1, 0.0], [0.0, 0.0, 3.1]])
    pm_bulk = permutation_reduce_waters(wO_al, wH1_al, wH2_al, bulk_probes, dt_ps=dt_ps, seed=45)

    def _print_pocket(name, r):
        print(f"\n=== {name} ===")
        print(f"  Local residues={r['n_local_residues']} | Autoseed hydration sites (g>=1.8)={r['n_hydration_sites']}")
        print(f"  Water excess S (kNN): dS_trans={r['dS_water_trans_knn_nats']:.3f}, dS_rot={r['dS_water_rot_knn_nats']:.3f}, 6D_MIST_corr={r['water_6d_mist_corr_nats']:.3f} nats")
        print(f"  Total hydration entropy penalty (-T dS_water_6D_MIST): {r['neg_TdS_water_mist_6d_kcal']:+.3f} kcal/mol")
        print(f"  Unified MIST: total={r['unified_mist_total_nats']:.3f} nats | prot-water MI={r['protein_water_mi_nats']:.3f} nats")
        if r["hydration_sites"]:
            top_w = sorted(r["hydration_sites"], key=lambda s: -s["max_residence_ps"])[:5]
            for w in top_w:
                print(
                    f"    Water W:{w['site']:2d} | mean_life={w['mean_residence_ps']:5.2f} ps (max={w['max_residence_ps']:5.1f} ps) | "
                    f"dS_tr={w['dS_trans_knn_nats']:+.2f}, dS_rot={w['dS_rot_knn_nats']:+.2f} nats"
                )
        print("  Unified MIST top protein-water edges:", r["unified_mist_breakdown"]["protein_water"][:4])
        print("  Unified MIST top water-water edges:  ", r["unified_mist_breakdown"]["water_water"][:4])

    _print_pocket("POCKET 1: Polar E27-K31 Salt-Bridge Hydration Cleft", res_polar)
    _print_pocket("POCKET 2: Hydrophobic W43-V39 Patch", res_hydro)
    print("\n=== CONTROL 3: Pure Bulk Water ===")
    print(f"  Autoseed false hydration peaks in bulk (g>=1.8): {res_bulk_auto['n_hydration_sites']}")
    for w in pm_bulk["per_site"]:
        print(
            f"    Bulk probe {w['site']}: mean_life={w['mean_residence_ps']:5.2f} ps (max={w['max_residence_ps']:5.1f} ps) | "
            f"dS_tr={w['dS_trans_knn_nats']:+.3f}, dS_rot={w['dS_rot_knn_nats']:+.3f} nats"
        )

    summary = {
        "system": "2QMT.pdb (GB1, 56 aa) + explicit TIP3P-FB + AMBER14SB (400 ps NPT CUDA MD)",
        "n_waters": int(len(water_triples)),
        "md_elapsed_s": md_s,
        "pocket_polar_E27_K31": res_polar,
        "pocket_hydrophobic_W43_V39": res_hydro,
        "bulk_control": {
            "autoseed_false_peaks_g1p8": res_bulk_auto["n_hydration_sites"],
            "bulk_probes_per_site": pm_bulk["per_site"],
            "bulk_mean_dS_rot_knn_nats": round(float(np.mean([w["dS_rot_knn_nats"] for w in pm_bulk["per_site"]])), 4),
            "bulk_mean_residence_ps": round(float(np.mean([w["mean_residence_ps"] for w in pm_bulk["per_site"]])), 3),
        },
    }
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved explicit-solvent Autoseed-Per|Mut GB1 results to {out_path}")


if __name__ == "__main__":
    main()
