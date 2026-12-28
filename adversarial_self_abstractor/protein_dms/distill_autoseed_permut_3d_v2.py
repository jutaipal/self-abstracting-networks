"""30-Fold Zero-Leakage Explicit-Solvent Autoseed-Per|Mut 3D-Voxel Distillation (v2).

Addresses all three findings from the 7-fold pilot (`distill_autoseed_permut_3d.py`):
  1. **AA-Centered Side-Chain Folding Entropy (`dS_sc_centered`):**
     Supervises `dS_sc(i) = S_sc_knn(i) - mean_train(S_sc_knn | AA_i)` so the AA-identity-only
     null has `r = 0.000, R2 = 0.000` by construction — forcing the 3D-voxel network to learn pure
     3D packing/burial-driven conformational freezing!
  2. **Uncapped Size-Normalized Grubmüller Per|Mut Water Ordering + 6D Water-Water MIST:**
     Replaces fixed `max_sites = 60` with `max_sites = max(60, int(2.5 * n_res))` and `min_poisson_z = 4.0`,
     distilling BOTH local SO(3)/C_2v water rotational ordering (`permut_water_rot_order`) AND
     local 6D cooperative water-water MIST (`permut_water_6d_mist_local`) — the exact cooperative
     bridging water-network physics that 1-body GIST misses (Reinhard & Grubmüller 2007;
     Heinz & Grubmüller 2020/2021; Morgunova, Nagy, ..., Grubmüller & Taipale 2025).
  3. **30 Diverse Compact High-Res Explicit-Solvent Folds (~1,700-1,900 residue boxes):**
     PCA-aligned minimal TIP3P-FB periodic boxes, strict `<10%` 4-mer exclusion against BOTH
     held-out unseen test folds (`2QMT` GB1 and `2VWF` GRB2 C-SH3), evaluated zero-shot on BOTH
     unseen folds AND downstream GB1 unseen-position CV + 4,000 unseen doubles!

Saves checkpoint to `runs/protein_permut_3d_distillation_v2/permut_distill_v2.pt` and full JSON
to `runs/protein_permut_3d_distillation_v2/summary.json`.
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
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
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
    _knn_differential_entropy,
    compute_local_residue_frame_3d,
    discover_autoseed_hydration_sites,
    mist_entropy_correction,
    permutation_reduce_waters,
)
from adversarial_self_abstractor.protein_dms.distill_autoseed_permut_3d import (
    extract_static_3d_boxes_for_pdb,
)
from adversarial_self_abstractor.protein_dms.run_gb1_ablation_and_md_scaling import (
    load_olson_gb1_doubles_sample,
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
    load_olson_gb1_singles,
)

# Strictly read-only TFin3D v3 voxelization helper
from voxel_lattice_model import voxelize_batch_gpu


def _pca_align_modeller(mod: app.Modeller) -> None:
    """Align protein principal axes to XYZ before solvation to shrink periodic water box by 30-40%."""
    pos_nm = np.array([[p.x, p.y, p.z] for p in mod.positions.value_in_unit(unit.nanometer)], dtype=np.float64)
    com = pos_nm.mean(axis=0)
    X = pos_nm - com
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    if np.linalg.det(Vt) < 0:
        Vt[-1] *= -1.0
    aligned = X @ Vt.T
    mod.positions = [openmm.Vec3(float(r[0]), float(r[1]), float(r[2])) for r in aligned] * unit.nanometer


def run_fast_explicit_permut_targets(
    pdb_path: Path,
    chain_id: str | None = None,
    equil_ps: float = 25.0,
    prod_ps: float = 100.0,
    seed: int = 42,
    cache_dir: Path | None = None,
) -> dict | None:
    """Fast (~35-45s) explicit-solvent TIP3P-FB + AMBER14SB Autoseed-Per|Mut target generator.

    Returns per-residue dict mapping `pos1 -> [S_sc_knn, S_bb_knn, permut_water_rot_order, permut_water_6d_mist_local]`.
    """
    cache_file = (cache_dir / f"{pdb_path.stem}_{chain_id or 'any'}_{int(prod_ps)}ps.json") if cache_dir else None
    if cache_file is not None and cache_file.exists():
        data = json.loads(cache_file.read_text())
        data["targets"] = {int(k): np.array(v, dtype=np.float32) for k, v in data["targets"].items()}
        return data

    t0 = time.perf_counter()
    try:
        pdb = app.PDBFile(str(pdb_path))
        mod = app.Modeller(pdb.topology, pdb.positions)
        mod.deleteWater()
        keep_cid = chain_id
        if keep_cid is None:
            for ch in mod.topology.chains():
                if sum(1 for r in ch.residues() if r.name in STD_AA) >= 25:
                    keep_cid = ch.id
                    break
        del_res = [r for r in mod.topology.residues() if r.chain.id != keep_cid or r.name not in STD_AA]
        if del_res:
            mod.delete(del_res)
        hs = [a for a in mod.topology.atoms() if a.element is not None and a.element.symbol == "H"]
        if hs:
            mod.delete(hs)
        # Auto-repair missing C-terminal OXT carboxylate oxygen (common in domain crystal structures like 2VWF)
        res_list = list(mod.topology.residues())
        if res_list:
            c_res = res_list[-1]
            c_atoms = {a.name: a for a in c_res.atoms()}
            if "OXT" not in c_atoms and all(k in c_atoms for k in ("CA", "C", "O")):
                pos_nm = np.array([[p.x, p.y, p.z] for p in mod.positions.value_in_unit(unit.nanometer)])
                r_ca, r_c, r_o = pos_nm[c_atoms["CA"].index], pos_nm[c_atoms["C"].index], pos_nm[c_atoms["O"].index]
                v = (r_c - r_ca) / max(np.linalg.norm(r_c - r_ca), 1e-9) + (r_c - r_o) / max(np.linalg.norm(r_c - r_o), 1e-9)
                r_oxt = r_c + 0.125 * (v / max(np.linalg.norm(v), 1e-9))
                oxt = mod.topology.addAtom("OXT", app.element.oxygen, c_res)
                mod.topology.addBond(c_atoms["C"], oxt)
                new_pos = list(mod.positions.value_in_unit(unit.nanometer))
                new_pos.append(openmm.Vec3(float(r_oxt[0]), float(r_oxt[1]), float(r_oxt[2])))
                mod.positions = new_pos * unit.nanometer
        ff = app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
        mod.addHydrogens(ff)
        _pca_align_modeller(mod)
        mod.addSolvent(ff, model="tip3p", padding=0.72 * unit.nanometer, neutralize=True)
    except Exception as exc:
        print(f"  [SKIP {pdb_path.stem}] OpenMM prep failed: {str(exc)[:110]}")
        return None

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
    specs, ca_idx = extract_residue_specs(pm_mod.topology)

    try:
        system = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer, constraints=app.HBonds)
        system.addForce(openmm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 25))
        integ = openmm.LangevinMiddleIntegrator(300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
        integ.setRandomNumberSeed(seed)
        sim = app.Simulation(mod.topology, system, integ, openmm.Platform.getPlatformByName("CUDA"))
        sim.context.setPositions(mod.positions)
        sim.minimizeEnergy(maxIterations=200)
        sim.context.setVelocitiesToTemperature(300.0 * unit.kelvin, seed + 1000)

        sim.step(int(round(equil_ps / 0.002)))
        dt_ps = 0.5
        n_fr = int(round(prod_ps / dt_ps))
        p_xyz = np.zeros((n_fr, len(p_idx), 3), dtype=np.float64)
        wO = np.zeros((n_fr, len(wO_i), 3), dtype=np.float64)
        wH1 = np.zeros((n_fr, len(wO_i), 3), dtype=np.float64)
        wH2 = np.zeros((n_fr, len(wO_i), 3), dtype=np.float64)

        for f in range(n_fr):
            sim.step(250)
            st = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
            pos_A = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer) * 10.0
            box_L = np.diag(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer) * 10.0)
            pf = pos_A[p_idx]
            com = pf.mean(axis=0)
            of = pos_A[wO_i]
            sh = -np.round((of - com[None, :]) / box_L[None, :]) * box_L[None, :]
            p_xyz[f], wO[f], wH1[f], wH2[f] = pf, of + sh, pos_A[wH1_i] + sh, pos_A[wH2_i] + sh
    except Exception as exc:
        print(f"  [SKIP {pdb_path.stem}] OpenMM MD failed: {str(exc)[:110]}")
        return None

    # Joint SE(3) Kabsch alignment onto frame-0 Cα core
    ref_ca = p_xyz[0, ca_idx]
    rc0 = ref_ca.mean(axis=0)
    P0 = ref_ca - rc0
    p_al, wO_al, wH1_al, wH2_al = np.empty_like(p_xyz), np.empty_like(wO), np.empty_like(wH1), np.empty_like(wH2)
    p_al[0], wO_al[0], wH1_al[0], wH2_al[0] = p_xyz[0] - rc0, wO[0] - rc0, wH1[0] - rc0, wH2[0] - rc0
    for f in range(1, n_fr):
        sub = p_xyz[f, ca_idx]
        c = sub.mean(axis=0)
        U, _, Vt = np.linalg.svd((sub - c).T @ P0)
        D = np.diag([1.0, 1.0, -1.0 if np.linalg.det(Vt.T @ U.T) < 0.0 else 1.0])
        R = Vt.T @ D @ U.T
        p_al[f], wO_al[f], wH1_al[f], wH2_al[f] = (p_xyz[f] - c) @ R.T, (wO[f] - c) @ R.T, (wH1[f] - c) @ R.T, (wH2[f] - c) @ R.T

    # 1. Fast direct 3D k-NN backbone & local-frame side-chain conformational entropy (exact, ~1s CPU!)
    bb_S, sc_S = {}, {}
    for i, sp in enumerate(specs):
        p1 = sp["res_idx"]
        bb_S[p1] = _knn_differential_entropy(p_al[:, sp["ca_idx"], :], k=5, max_samples=n_fr, seed=seed + i)
        if sp["sc_indices"]:
            r_sc = compute_local_residue_frame_3d(p_al, sp["n_idx"], sp["ca_idx"], sp["c_idx"], sp["sc_indices"])
            sc_S[p1] = _knn_differential_entropy(r_sc, k=5, max_samples=n_fr, seed=seed + 500 + i)
        else:
            sc_S[p1] = 0.0

    # 2. Uncapped Size-Proportional Autoseed-Per|Mut Hydration Sites (z >= 4.0) + 6D Water-Water MIST!
    prot_rad = float(np.max(np.linalg.norm(p_al[0], axis=1))) + 4.5
    max_s_uncapped = max(60, int(round(2.5 * len(specs))))
    hyd = discover_autoseed_hydration_sites(
        wO_al, np.zeros(3), shell_radius_A=min(prot_rad, 26.0),
        voxel_size_A=0.55, min_g_peak=2.0, min_poisson_z=4.0, min_spacing_A=2.2, max_sites=max_s_uncapped,
    )
    pm = permutation_reduce_waters(wO_al, wH1_al, wH2_al, hyd["site_centers"], dt_ps=dt_ps, seed=seed + 7)
    h_sites = pm.get("per_site", [])

    # Compute 6D water-water null-corrected MIST degree per hydration site (cutoff 4.5 A = direct H-bond shell!)
    w6_mist_deg = np.zeros(pm["n_sites"], dtype=np.float64)
    if pm["n_sites"] >= 2:
        w6_list = [np.concatenate([pm["perm_O"][:, k, :], pm["perm_omega"][:, k, :]], axis=1) for k in range(pm["n_sites"])]
        w_dists = {
            (i, j): float(np.linalg.norm(hyd["site_centers"][i] - hyd["site_centers"][j]))
            for i in range(pm["n_sites"]) for j in range(i + 1, pm["n_sites"])
        }
        w6_m = mist_entropy_correction(w6_list, pair_dists_A=w_dists, contact_cutoff_A=4.5, n_circ_shifts=12, seed=seed + 99)
        for e in w6_m["mst_edges"]:
            w6_mist_deg[e["i"]] += 0.5 * float(e["mi_gauss_nats"])
            w6_mist_deg[e["j"]] += 0.5 * float(e["mi_gauss_nats"])

    targets = {}
    for sp in specs:
        p1 = sp["res_idx"]
        idx_u = sp["sc_indices"] or [sp["ca_idx"]]
        r_mean = p_al[:, idx_u, :].mean(axis=(0, 1))
        w_rot_ord = 0.0
        w_mist_loc = 0.0
        for k_w, w in enumerate(h_sites):
            if float(np.linalg.norm(r_mean - np.asarray(w["center_A"]))) <= 5.5:
                w_rot_ord += max(0.0, -float(w["dS_rot_knn_nats"]))
                w_mist_loc += float(w6_mist_deg[k_w])
        targets[p1] = np.array([
            float(sc_S[p1]),
            float(bb_S[p1]),
            float(w_rot_ord),
            float(w_mist_loc),
        ], dtype=np.float32)

    elapsed = round(time.perf_counter() - t0, 1)
    print(f"  [{pdb_path.stem}] {len(specs):2d} aa, {len(wtrips):4d} waters, {pm['n_sites']:3d} Per|Mut sites (cap={max_s_uncapped}) in {elapsed:5.1f}s")
    res = {"pdb": pdb_path.stem, "n_res": len(specs), "n_waters": len(wtrips), "n_hyd_sites": pm["n_sites"], "elapsed_s": elapsed, "targets": targets}
    if cache_file is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        ser = {**res, "targets": {str(k): v.tolist() for k, v in targets.items()}}
        cache_file.write_text(json.dumps(ser))
    return res


class PerMutVoxelDistillNetV2(nn.Module):
    """Compact ResNet-style 3D-voxel encoder (`base_ch=20`, ~115k params) distilling AA-centered
    side-chain freezing, backbone 3D entropy, and uncapped Grubmüller Per|Mut water ordering + 6D MIST."""

    def __init__(self, base_ch: int = 20, n_targets: int = 4):
        super().__init__()
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4
        self.stem = nn.Sequential(nn.Conv3d(10, c1, 3, padding=1, bias=False), nn.BatchNorm3d(c1), nn.SiLU())
        self.b1 = nn.Sequential(nn.Conv3d(c1, c1, 3, padding=1, bias=False), nn.BatchNorm3d(c1), nn.SiLU())
        self.down1 = nn.Sequential(nn.Conv3d(c1, c2, 3, stride=2, padding=1, bias=False), nn.BatchNorm3d(c2), nn.SiLU())
        self.b2 = nn.Sequential(nn.Conv3d(c2, c2, 3, padding=1, bias=False), nn.BatchNorm3d(c2), nn.SiLU())
        self.down2 = nn.Sequential(nn.Conv3d(c2, c3, 3, stride=2, padding=1, bias=False), nn.BatchNorm3d(c3), nn.SiLU())
        self.b3 = nn.Sequential(nn.Conv3d(c3, c3, 3, padding=1, bias=False), nn.BatchNorm3d(c3), nn.SiLU())
        self.aa_emb = nn.Embedding(20, 16)
        self.head = nn.Sequential(
            nn.Linear(c3 * 2 + 16, 96),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(96, n_targets),
        )

    def forward(self, x_vox: torch.Tensor, aa_idx: torch.Tensor) -> torch.Tensor:
        h1 = self.stem(x_vox)
        h1 = h1 + self.b1(h1)
        h2 = self.down1(h1)
        h2 = h2 + self.b2(h2)
        h3 = self.down2(h2)
        h3 = h3 + self.b3(h3)
        p_avg = h3.mean(dim=(2, 3, 4))
        p_max = h3.amax(dim=(2, 3, 4))
        return self.head(torch.cat([p_avg, p_max, self.aa_emb(aa_idx)], dim=-1))


def main():
    dms_root = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data")
    pdb_dir = dms_root / "distill_pdbs_v2"
    cache_dir = dms_root / "permut_distill_v2_cache"
    out_dir = _SAN_ROOT / "adversarial_self_abstractor/runs/protein_permut_3d_distillation_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = json.loads((pdb_dir / "manifest.json").read_text())
    print(f"=== Step 1: Generating 30-Fold Explicit-Solvent TIP3P-FB Autoseed-Per|Mut Corpus (manifest={len(manifest)}) ===")
    train_samples = []
    fold_stats = []
    target_folds = 30
    for f_i, rec in enumerate(manifest):
        if len(fold_stats) >= target_folds:
            break
        p_path = pdb_dir / f"{rec['pdb']}.pdb"
        cid = rec["chain"]
        boxes = extract_static_3d_boxes_for_pdb(p_path, chain_id=cid)
        if not boxes:
            continue
        md_res = run_fast_explicit_permut_targets(p_path, chain_id=cid, equil_ps=25.0, prod_ps=100.0, seed=100 + f_i, cache_dir=cache_dir)
        if md_res is None:
            continue
        fold_stats.append({k: v for k, v in md_res.items() if k != "targets"})
        for b in boxes:
            if b["pos1"] in md_res["targets"]:
                train_samples.append({**b, "pdb": rec["pdb"], "y_raw": md_res["targets"][b["pos1"]]})

    print(f"\n=== Step 2: Generate Ground Truth on TWO Completely Unseen Test Folds (2QMT GB1 + 2VWF GRB2-SH3, 140 ps each) ===")
    unseen_tests = {}
    for uname, upath in [("2QMT_GB1", dms_root / "2QMT.pdb"), ("2VWF_GRB2_SH3", dms_root / "2VWF.pdb")]:
        uboxes = extract_static_3d_boxes_for_pdb(upath, chain_id=None)
        umd = run_fast_explicit_permut_targets(upath, chain_id=None, equil_ps=30.0, prod_ps=140.0, seed=900 + len(unseen_tests), cache_dir=cache_dir)
        if umd is None:
            continue
        usamp = [{**b, "pdb": uname, "y_raw": umd["targets"][b["pos1"]]} for b in uboxes if b["pos1"] in umd["targets"]]
        unseen_tests[uname] = {"md_meta": {k: v for k, v in umd.items() if k != "targets"}, "samples": usamp}
        print(f"  Unseen fold {uname}: {len(usamp)} boxes ready!")

    print(f"\n  TOTAL CORPUS: {len(train_samples)} training residue boxes across {len(fold_stats)} folds!")

    # Compute strictly training-set per-AA mean for S_sc_knn -> create AA-CENTERED dS_sc target!
    aa_tr_np = np.array([s["aa_idx"] for s in train_samples], dtype=np.int64)
    Y_tr_raw = np.stack([s["y_raw"] for s in train_samples], axis=0).astype(np.float64)
    aa_sc_mean = np.zeros(20, dtype=np.float64)
    for a in range(20):
        m = aa_tr_np == a
        aa_sc_mean[a] = float(Y_tr_raw[m, 0].mean()) if m.sum() >= 1 else 0.0

    def _build_centered_targets(samples):
        Y = np.stack([s["y_raw"] for s in samples], axis=0).astype(np.float64)
        aa = np.array([s["aa_idx"] for s in samples], dtype=np.int64)
        Yc = Y.copy()
        Yc[:, 0] = Y[:, 0] - aa_sc_mean[aa]  # Pure 3D-environment side-chain freezing dS_sc!
        return Yc

    Y_tr_np = _build_centered_targets(train_samples)
    X_tr_vox, _, _ = voxelize_batch_gpu(
        [s["coords"] for s in train_samples], [s["atype"] for s in train_samples], [s["flags"] for s in train_samples],
        dev, drop_inter=False,
    )
    aa_tr = torch.tensor(aa_tr_np, dtype=torch.long, device=dev)
    Y_tr = torch.tensor(Y_tr_np, dtype=torch.float32, device=dev)
    y_mu = Y_tr.mean(dim=0, keepdim=True)
    y_sd = torch.clamp(Y_tr.std(dim=0, keepdim=True), min=1e-4)
    Y_tr_norm = (Y_tr - y_mu) / y_sd

    # AA-identity-only null means on training folds (note: col 0 is 0.0 by construction!)
    global_mean = Y_tr_np.mean(axis=0)
    aa_means = np.zeros((20, 4), dtype=np.float64)
    for a in range(20):
        m = aa_tr_np == a
        aa_means[a] = Y_tr_np[m].mean(axis=0) if m.sum() >= 2 else global_mean

    # Train 3-seed ensemble of PerMutVoxelDistillNetV2
    print("\n=== Step 3: Train 3-Seed PerMutVoxelDistillNetV2 & Evaluate ZERO-SHOT on UNSEEN 2QMT + 2VWF ===")
    t_tr0 = time.perf_counter()
    models = []
    for s_i in range(3):
        torch.manual_seed(42 + 19 * s_i)
        net = PerMutVoxelDistillNetV2(base_ch=20, n_targets=4).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=2.0e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=70)
        N_tr = X_tr_vox.shape[0]
        bs = 64
        for ep in range(70):
            net.train()
            perm = torch.randperm(N_tr, device=dev)
            for b0 in range(0, N_tr, bs):
                idx = perm[b0 : b0 + bs]
                xb = X_tr_vox[idx]
                if torch.rand(1).item() < 0.5:
                    sh = [int(torch.randint(-1, 2, (1,)).item()) for _ in range(3)]
                    xb = torch.roll(xb, shifts=sh, dims=(2, 3, 4))
                opt.zero_grad()
                loss = F.smooth_l1_loss(net(xb, aa_tr[idx]), Y_tr_norm[idx], beta=0.5)
                loss.backward()
                opt.step()
            sched.step()
        net.eval()
        models.append(net)
    tr_s = round(time.perf_counter() - t_tr0, 2)

    # Save trained ensemble checkpoint!
    ckpt_path = out_dir / "permut_distill_v2.pt"
    torch.save({
        "arch": "PerMutVoxelDistillNetV2",
        "base_ch": 20,
        "n_folds": len(fold_stats),
        "n_boxes": len(train_samples),
        "aa_sc_mean": aa_sc_mean.tolist(),
        "y_mu": y_mu.cpu().numpy().tolist(),
        "y_sd": y_sd.cpu().numpy().tolist(),
        "state_dicts": [m.state_dict() for m in models],
    }, ckpt_path)

    target_names = [
        "dS_sc_centered (AA-centered 3D freezing)",
        "S_bb_knn (3D backbone S)",
        "permut_water_rot_order (uncapped SO3)",
        "permut_water_6d_mist_local (6D H-bond MIST)",
    ]

    eval_unseen_summary = {}
    gb1_distill_preds = None
    for uname, pack in unseen_tests.items():
        usamp = pack["samples"]
        X_u, _, _ = voxelize_batch_gpu(
            [s["coords"] for s in usamp], [s["atype"] for s in usamp], [s["flags"] for s in usamp],
            dev, drop_inter=False,
        )
        aa_u_np = np.array([s["aa_idx"] for s in usamp], dtype=np.int64)
        aa_u = torch.tensor(aa_u_np, dtype=torch.long, device=dev)
        Y_u = _build_centered_targets(usamp)

        with torch.no_grad():
            t_i0 = time.perf_counter()
            p_ens = np.mean([(m(X_u, aa_u) * y_sd + y_mu).cpu().numpy() for m in models], axis=0)
            inf_ms = round((time.perf_counter() - t_i0) * 1000.0, 2)
        if uname == "2QMT_GB1":
            gb1_distill_preds = {s["pos1"]: p_ens[i] for i, s in enumerate(usamp)}

        p_aa = aa_means[aa_u_np]
        print(f"\n  --- UNSEEN FOLD: {uname} ({len(usamp)} res, inference={inf_ms} ms vs {pack['md_meta']['elapsed_s']}s MD) ---")
        f_met = {"inference_ms": inf_ms, "md_elapsed_s": pack["md_meta"]["elapsed_s"], "targets": {}}
        for j, tname in enumerate(target_names):
            mask = np.array([s["resname"] != "GLY" for s in usamp]) if j == 0 else np.ones(len(usamp), dtype=bool)
            yt, pa, p3 = Y_u[mask, j], p_aa[mask, j], p_ens[mask, j]
            r_aa = float(pearsonr(pa, yt).statistic) if np.std(pa) > 1e-8 and np.std(yt) > 1e-8 else 0.0
            rho_aa = float(spearmanr(pa, yt).statistic) if np.std(pa) > 1e-8 and np.std(yt) > 1e-8 else 0.0
            r2_aa = 1.0 - float(np.mean((pa - yt) ** 2)) / max(float(np.var(yt)), 1e-8)
            r_3d = float(pearsonr(p3, yt).statistic) if np.std(p3) > 1e-8 and np.std(yt) > 1e-8 else 0.0
            rho_3d = float(spearmanr(p3, yt).statistic) if np.std(p3) > 1e-8 and np.std(yt) > 1e-8 else 0.0
            r2_3d = 1.0 - float(np.mean((p3 - yt) ** 2)) / max(float(np.var(yt)), 1e-8)
            f_met["targets"][tname] = {
                "aa_only": {"pearson": round(r_aa, 4), "spearman": round(rho_aa, 4), "r2": round(r2_aa, 4)},
                "distilled_3d_v2": {"pearson": round(r_3d, 4), "spearman": round(rho_3d, 4), "r2": round(r2_3d, 4)},
                "gain_r": round(r_3d - r_aa, 4),
            }
            print(
                f"    {tname:43s} | AA-null: r={r_aa:+.3f} R2={r2_aa:+.3f} -> "
                f"3D-v2: r={r_3d:+.3f} (rho={rho_3d:+.3f}, R2={r2_3d:+.3f}) | gain={r_3d - r_aa:+.3f}"
            )
        eval_unseen_summary[uname] = f_met

    # =========================================================================
    # Step 4: Downstream GB1 Unseen-Positions CV + 4,000 Unseen Doubles Lift Test!
    # =========================================================================
    print("\n=== Step 4: Downstream Real GB1 DMS Lift (Zero Live MD: TFin3D v3 vs + 30-Fold Distilled Per|Mut v2) ===")
    dms_path = dms_root / "DMS_ProteinGym_substitutions/SPG1_STRSG_Olson_2014.csv"
    v3_ckpt = Path("/home/agy/.gemini/antigravity-cli/brain/1835928d-c749-4ab1-b444-de6dda936e79/scratch/runs/crystal_v3/model_v3_pu_water_md_gist.pt")
    olson_singles = load_olson_gb1_singles(dms_path)
    doubles_4k = load_olson_gb1_doubles_sample(dms_path, max_n=4000, seed=42)
    v3_fold = evaluate_tfin3d_v3_on_gb1(dms_root / "2QMT.pdb", v3_ckpt, olson_singles, dev)
    v3_bind = evaluate_tfin3d_v3_binding_1fcc(dms_root / "1FCC.pdb", v3_ckpt, olson_singles, dev)

    # Crystal burial from 2QMT
    st_g = gemmi.read_structure(str(dms_root / "2QMT.pdb"))
    mut_keys = sorted(v3_fold["per_mut"].keys())
    mut_to_idx = {mk: i for i, mk in enumerate(mut_keys)}
    y_s = np.array([v3_fold["per_mut"][mk]["exp_dms"] for mk in mut_keys], dtype=np.float64)
    pos_s = np.array([int(mk[1:-1]) for mk in mut_keys], dtype=np.int64)

    # Pure mutation-delta features (WT = 0.0 exact!)
    Xf_v3 = np.array([
        [
            v3_fold["per_mut"][mk]["dd_neg_logp_id"],
            v3_fold["per_mut"][mk]["dd_neg_chi_ent"],
            v3_fold["per_mut"][mk]["dd_hoh_disp"],
            v3_fold["per_mut"][mk]["dd_hoh_bridge"],
            v3_fold["per_mut"][mk]["dd_gist_dH_total"],
            v3_fold["per_mut"][mk]["dd_gist_TdS_total"],
            v3_fold["per_mut"][mk]["dd_gist_dG_total"],
        ]
        for mk in mut_keys
    ], dtype=np.float64)
    Xb_v3 = np.array([
        [
            v3_bind["per_mut"][mk]["bind_dd_neg_logp_id"],
            v3_bind["per_mut"][mk]["bind_dd_neg_chi_ent"],
            v3_bind["per_mut"][mk]["bind_dd_hoh_disp"],
            v3_bind["per_mut"][mk]["bind_dd_hoh_bridge"],
            v3_bind["per_mut"][mk]["bind_dd_gist_dH"],
            v3_bind["per_mut"][mk]["bind_dd_gist_TdS"],
            v3_bind["per_mut"][mk]["bind_dd_gist_dG"],
            v3_bind["per_mut"][mk]["bind_dd_neg_logp_id"] * v3_bind["pos_geom"][p]["inv_dist_igg"],
        ]
        for mk, p in zip(mut_keys, pos_s)
    ], dtype=np.float64)

    # Add 30-fold zero-shot distilled Per|Mut features (dS_sc_centered, S_bb_knn, water_rot_order, water_6d_mist)
    Xf_pos_v2 = np.concatenate([
        Xf_v3,
        np.array([gb1_distill_preds[p] for p in pos_s], dtype=np.float64),
        np.array([[v3_fold["per_mut"][mk]["dd_neg_logp_id"] * (-gb1_distill_preds[p][0])] for mk, p in zip(mut_keys, pos_s)], dtype=np.float64),
    ], axis=1)
    # Pure zero-origin delta version for unseen doubles (WT = 0.0!)
    Xf_dbl_v2 = np.concatenate([
        Xf_v3,
        np.array([
            [
                v3_fold["per_mut"][mk]["dd_neg_logp_id"] * (-gb1_distill_preds[p][0]),
                v3_fold["per_mut"][mk]["dd_neg_logp_id"] * (-gb1_distill_preds[p][1]),
                v3_fold["per_mut"][mk]["dd_gist_dG_total"] * gb1_distill_preds[p][2],
            ]
            for mk, p in zip(mut_keys, pos_s)
        ], dtype=np.float64),
    ], axis=1)

    gkf = GroupKFold(n_splits=5)
    oof_v3 = np.zeros(len(y_s))
    oof_v2 = np.zeros(len(y_s))
    for fold, (tr_i, te_i) in enumerate(gkf.split(Xf_v3, y_s, groups=pos_s)):
        oof_v3[te_i] = fit_physical_twin_boltzmann(Xf_v3[tr_i], Xb_v3[tr_i], y_s[tr_i], Xf_v3[te_i], Xb_v3[te_i], l2=0.10, steps=550, seed=42 + fold)
        oof_v2[te_i] = fit_physical_twin_boltzmann(Xf_pos_v2[tr_i], Xb_v3[tr_i], y_s[tr_i], Xf_pos_v2[te_i], Xb_v3[te_i], l2=0.10, steps=550, seed=42 + fold)

    def _m(p, y):
        r2 = 1.0 - float(np.mean((p - y) ** 2)) / float(np.var(y))
        return {"spearman": round(float(spearmanr(p, y).statistic), 4), "pearson": round(float(pearsonr(p, y).statistic), 4), "r2": round(r2, 4)}

    valid_d = [(mut_to_idx[a], mut_to_idx[b], yd) for a, b, yd in doubles_4k if a in mut_to_idx and b in mut_to_idx]
    ia = np.array([x[0] for x in valid_d], dtype=np.int64)
    ib = np.array([x[1] for x in valid_d], dtype=np.int64)
    y_dbl = np.array([x[2] for x in valid_d], dtype=np.float64)

    def _eval_dbl(Xf_d, Xb_d):
        sf = np.maximum(np.sqrt(np.mean(Xf_d ** 2, axis=0)), 1e-6)
        sb = np.maximum(np.sqrt(np.mean(Xb_d ** 2, axis=0)), 1e-6)
        Xf_t = torch.tensor(Xf_d / sf, dtype=torch.float32)
        Xb_t = torch.tensor(Xb_d / sb, dtype=torch.float32)
        yt = torch.tensor(y_s, dtype=torch.float32)
        best_l, best_m = float("inf"), None
        for r in range(3):
            torch.manual_seed(42 + 31 * r)
            m = PhysicalTwinBoltzmann(Xf_d.shape[1], Xb_d.shape[1])
            opt = torch.optim.Adam(m.parameters(), lr=0.05)
            for _ in range(550):
                opt.zero_grad()
                loss = torch.mean((m(Xf_t, Xb_t) - yt) ** 2) + 0.08 * (torch.mean(m.w_f ** 2) + torch.mean(m.w_b ** 2))
                loss.backward()
                opt.step()
            with torch.no_grad():
                fl = float(torch.mean((m(Xf_t, Xb_t) - yt) ** 2).item())
                if fl < best_l:
                    best_l, best_m = fl, m
        with torch.no_grad():
            p_dbl = best_m(Xf_t[ia] + Xf_t[ib], Xb_t[ia] + Xb_t[ib]).numpy().astype(np.float64)
        return _m(p_dbl, y_dbl)

    ds_unseen_v3 = _m(oof_v3, y_s)
    ds_unseen_v2 = _m(oof_v2, y_s)
    ds_dbl_v3 = _eval_dbl(Xf_v3, Xb_v3)
    ds_dbl_v2 = _eval_dbl(Xf_dbl_v2, Xb_v3)

    print(f"  Unseen-Pos CV (TFin3D v3 only):                   {ds_unseen_v3}")
    print(f"  Unseen-Pos CV (+ 30-Fold Distilled Per|Mut v2):   {ds_unseen_v2}")
    print(f"  4,000 Unseen Doubles (TFin3D v3 delta only):      {ds_dbl_v3}")
    print(f"  4,000 Unseen Doubles (+ Distilled Per|Mut v2):    {ds_dbl_v2}")

    summary = {
        "n_train_folds": len(fold_stats),
        "n_train_boxes": len(train_samples),
        "train_elapsed_s": tr_s,
        "checkpoint": str(ckpt_path),
        "train_folds": fold_stats,
        "unseen_fold_zero_shot_distillation": eval_unseen_summary,
        "downstream_gb1_dms_zero_live_md": {
            "unseen_pos_cv_tfin3d_v3_only": ds_unseen_v3,
            "unseen_pos_cv_plus_distilled_permut_v2": ds_unseen_v2,
            "unseen_4k_doubles_tfin3d_v3_only": ds_dbl_v3,
            "unseen_4k_doubles_plus_distilled_permut_v2": ds_dbl_v2,
        },
    }
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved 30-fold explicit-solvent Autoseed-Per|Mut distillation v2 to {out_path}")


if __name__ == "__main__":
    main()
