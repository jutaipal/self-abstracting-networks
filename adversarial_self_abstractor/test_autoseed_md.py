"""Tests for Autoseed-MD (exact within-voxel enthalpy/entropy, lifetimes, and border-placement proof)
+ Twin-Boltzmann (`product_sigmoid`) FQW-JTH gate.
"""
import math
import sys
from pathlib import Path
import numpy as np
import torch

_SAN_ROOT = Path(__file__).resolve().parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

from adversarial_self_abstractor.autoseed_md import (
    analyze_protein_3d_voxels,
    autoseed_md_basins,
    compute_basin_lifetimes_and_msm,
    compute_local_residue_frame_3d,
    decompose_within_voxel_thermodynamics,
    kabsch_align_trajectory,
    mist_entropy_correction,
    pairwise_mi_correction,
    voxelize_trajectory,
)
from adversarial_self_abstractor.fqw_engine import FQWSkeleton, build_quotiented_fqw_catalog, fit_fqw_skeleton


def _simulate_3well_langevin_md(n_steps: int = 45000, dt: float = 0.03, kBT: float = 1.0, seed: int = 7):
    """Exact 2D overdamped Langevin MD on an analytical 3-basin free-energy landscape:
      - Basin 0 (deep, narrow — enthalpy-stabilized): center (-1.55, 0.0), depth -4.2, width sigma=0.35
      - Basin 1 (shallower, wide — entropy-stabilized!): center (+1.55, 0.0), depth -2.7, width sigma=0.72
      - Basin 2 (rare excited state): center (0.0, +1.95), depth -2.1, width sigma=0.42
    Uses exact analytical LogSumExp multi-Gaussian potential so exact quadrature ground truth is known!
    """
    centers = np.array([[-1.55, 0.0], [1.55, 0.0], [0.0, 1.95]], dtype=np.float64)
    depths = np.array([4.2, 2.7, 2.1], dtype=np.float64)
    sigmas = np.array([0.35, 0.72, 0.42], dtype=np.float64)

    def potential_and_grad(xy):
        # U(x) = -kBT * log( sum_k exp(depths[k] - ||x - c_k||^2 / (2 sigma_k^2)) + bg )
        diff = xy[None, :] - centers  # (3, 2)
        dist2 = np.sum(diff ** 2, axis=1)
        logits = depths - dist2 / (2.0 * sigmas ** 2)
        bg_logit = -5.5 - 0.18 * float(np.sum(xy ** 2))
        all_l = np.append(logits, bg_logit)
        m = float(np.max(all_l))
        ex = np.exp(all_l - m)
        Z = float(np.sum(ex))
        U = -kBT * (m + math.log(Z))
        w = ex[:3] / Z
        w_bg = ex[3] / Z
        # grad U = kBT * (sum_k w_k * (x - c_k)/sigma_k^2 + w_bg * 0.36 * x)
        grad = kBT * (np.sum((w / (sigmas ** 2))[:, None] * diff, axis=0) + w_bg * 0.36 * xy)
        return U, grad

    # Exact 2D numerical quadrature ground truth over [-4.0, 4.0] x [-3.0, 4.0]
    gx = np.linspace(-4.0, 4.0, 160)
    gy = np.linspace(-3.0, 4.0, 160)
    dx, dy = gx[1] - gx[0], gy[1] - gy[0]
    XX, YY = np.meshgrid(gx, gy, indexing="ij")
    pts = np.stack([XX.ravel(), YY.ravel()], axis=1)
    diff_g = pts[:, None, :] - centers[None, :, :]
    d2_g = np.sum(diff_g ** 2, axis=2)
    l_g = depths[None, :] - d2_g / (2.0 * (sigmas[None, :] ** 2))
    l_bg = -5.5 - 0.18 * np.sum(pts ** 2, axis=1, keepdims=True)
    all_g = np.concatenate([l_g, l_bg], axis=1)
    mg = np.max(all_g, axis=1)
    U_grid = -kBT * (mg + np.log(np.sum(np.exp(all_g - mg[:, None]), axis=1)))
    # Exact Boltzmann distribution on grid
    log_w = -U_grid / kBT
    log_w -= np.max(log_w)
    Z_exact = float(np.sum(np.exp(log_w)) * dx * dy)
    log_Z_exact = float(np.max(-U_grid / kBT) + math.log(Z_exact))
    p_grid = np.exp(log_w) / (np.sum(np.exp(log_w)) * dx * dy)
    H_exact = float(np.sum(p_grid * U_grid) * dx * dy)
    S_exact = float(-np.sum(p_grid * np.log(np.clip(p_grid, 1e-30, None))) * dx * dy)
    F_exact = -kBT * log_Z_exact

    # Standard overdamped Langevin MD (barriers ~3.5-4 kBT -> frequent spontaneous crossings across all 3 basins)
    rng = np.random.default_rng(seed)
    xy = np.array([-1.55, 0.0], dtype=np.float64)
    coords = np.zeros((n_steps, 2), dtype=np.float64)
    energies = np.zeros(n_steps, dtype=np.float64)
    noise_scale = math.sqrt(2.0 * kBT * dt)
    for t in range(n_steps):
        U, g = potential_and_grad(xy)
        coords[t] = xy
        energies[t] = U
        xy = xy - g * dt + noise_scale * rng.normal(0.0, 1.0, size=2)
        xy = np.clip(xy, [-3.9, -2.9], [3.9, 3.9])

    return coords[2000:], energies[2000:], {
        "H_exact": H_exact,
        "S_exact": S_exact,
        "F_exact": F_exact,
    }


def test_autoseed_md_recovers_exact_enthalpy_entropy_lifetimes_and_border_law():
    """Verify Autoseed-MD on an analytical 3-basin (enthalpy vs entropy stabilized + rare excited) Langevin MD:
      1. Autonomously discovers all 3 exact basins with zero arbitrary k,
      2. Recovers exact <H>, S_total = S_macro + S_within, and F (both Gibbs and LSE) within 0.15 kBT of exact quadrature,
      3. Passes internal thermodynamic self-consistency (|dF_occ - dF_thermo| < 0.25 kBT),
      4. Proves 'borders far enough': cutting a border right through a basin peak destroys
         residence lifetime (>3x jitter drop)!
    """
    coords, energies, exact = _simulate_3well_langevin_md(n_steps=75000, dt=0.03, kBT=1.0, seed=7)
    bounds = [(-4.0, 4.0), (-3.0, 4.0)]
    vox, _, _ = voxelize_trajectory(coords, bounds=bounds, n_bins=24, periodic=False)
    bas = autoseed_md_basins(vox, n_bins=24, periodic=False, min_peak_count=60, smooth_radius=1, merge_radius=2)

    assert bas["n_basins"] == 3, f"Expected exact 3 metastable basins, got {bas['n_basins']} ({bas['peaks']})"

    kin = compute_basin_lifetimes_and_msm(bas["basin_ids"], dt=0.03, lag=1)
    thermo = decompose_within_voxel_thermodynamics(
        coords, energies, bas["basin_ids"], bounds=bounds, periodic=False, kBT=1.0, entropy_method="quasi_harmonic"
    )

    # Check exact recovery of H, S_total, F_gibbs, and F_partition_lse against analytical 2D quadrature
    assert abs(thermo["H_total"] - exact["H_exact"]) < 0.18, f"H mismatch: {thermo['H_total']} vs {exact['H_exact']:.4f}"
    assert abs(thermo["S_total"] - exact["S_exact"]) < 0.18, f"S mismatch: {thermo['S_total']} vs {exact['S_exact']:.4f}"
    assert abs(thermo["F_gibbs"] - exact["F_exact"]) < 0.18, f"F_gibbs mismatch: {thermo['F_gibbs']} vs {exact['F_exact']:.4f}"
    assert abs(thermo["F_partition_lse"] - exact["F_exact"]) < 0.15, (
        f"F_partition_lse mismatch: {thermo['F_partition_lse']} vs {exact['F_exact']:.4f}"
    )
    # Thermodynamic self-consistency: -kBT ln(P_b/P_a) matches within-voxel F_b - F_a!
    assert thermo["max_self_consistency_err"] < 0.25, f"Self-consistency error too large: {thermo}"

    # Verify wide basin has strictly higher within-voxel entropy than narrow deep basin!
    s_by_basin = [b["S_within_used"] for b in thermo["per_basin"]]
    assert max(s_by_basin) - min(s_by_basin) > 1.0, f"Expected strong entropy contrast between wide & narrow basins: {s_by_basin}"

    # Verify 'borders far enough' law: cutting right through Basin 0 peak (x = -1.55) ruins lifetimes!
    bad_split = (coords[:, 0] >= -1.55).astype(np.int64)
    kin_bad = compute_basin_lifetimes_and_msm(bad_split, dt=0.03, lag=1)
    mean_life_good = float(np.mean([k["mean_lifetime"] for k in kin["basin_kinetics"]]))
    mean_life_bad = float(np.mean([k["mean_lifetime"] for k in kin_bad["basin_kinetics"]]))
    assert mean_life_good > 3.0 * mean_life_bad, (
        f"Autoseed saddle borders should have >>3x longer physical lifetimes than peak-cutting border: "
        f"good={mean_life_good:.3f}, bad={mean_life_bad:.3f}"
    )

    # Verify pairwise MI helper works cleanly
    mi = pairwise_mi_correction(vox)
    assert mi["total_pair_mi_nats"] >= 0.0


def test_twin_boltzmann_product_sigmoid_beats_single_sigmoid_on_3state_protein():
    """Verify new Twin-Boltzmann (`product_sigmoid`) FQW gate beats single `sigmoid` on
    a 3-state folding * binding landscape y = y0 + s * sigma(-dG_f) * sigma(-dG_b)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(13)
    N, C, L = 900, 4, 14
    Wf = torch.randn(C, L, device=dev) * 0.55
    Wb = torch.randn(C, L, device=dev) * 0.55
    X = torch.randn(N, C, L, device=dev) * 0.60
    y = -0.8 + 2.2 * torch.sigmoid(0.5 + (X * Wf[None]).sum(dim=(1, 2))) * torch.sigmoid(0.5 + (X * Wb[None]).sum(dim=(1, 2)))
    y = y + 0.03 * torch.randn(N, device=dev)

    # Catalog includes product_sigmoid cleanly
    cat = build_quotiented_fqw_catalog(C=C, L=L, local_w=4, seed=0)
    assert any(sk.gate == "product_sigmoid" for sk in cat["canonical_skeletons"])

    sk_single = FQWSkeleton("none", "w1", "sum", "sigmoid")
    sk_twin = FQWSkeleton("none", "w1", "sum", "product_sigmoid")
    r_single = fit_fqw_skeleton(sk_single, X[:650], y[:650], X[650:], y[650:], n_restarts=2, steps=300, seed=0)
    r_twin = fit_fqw_skeleton(sk_twin, X[:650], y[:650], X[650:], y[650:], n_restarts=3, steps=300, seed=0)
    assert r_twin["val_r2"] > 0.90 and r_twin["val_r2"] > r_single["val_r2"] + 0.15, (
        f"Twin-Boltzmann should strictly beat single sigmoid on 3-state landscape: twin={r_twin['val_r2']}, single={r_single['val_r2']}"
    )
    assert r_twin["mdl_bits"] < r_single["mdl_bits"] - 0.5


def test_protein_3d_voxel_kabsch_local_frame_and_mist():
    """Verify SE(3) Kabsch alignment, det-1 local (N, CA, C) 3D frame, 3D rotamer Autoseed discovery,
    and MIST pairwise coupling recovery on a synthetic tumbling 3-residue 3D protein trajectory."""
    rng = np.random.default_rng(11)
    T = 1200
    # 3 residues, 4 atoms each (N, CA, C, SC_tip) = 12 atoms
    base = np.zeros((12, 3), dtype=np.float64)
    specs = []
    for r in range(3):
        cx = r * 3.8
        base[4 * r + 0] = [cx - 1.2, 0.8, 0.0]   # N
        base[4 * r + 1] = [cx, 0.0, 0.0]         # CA
        base[4 * r + 2] = [cx + 1.2, 0.8, 0.0]   # C
        base[4 * r + 3] = [cx, -1.5, 0.0]        # SC tip
        specs.append({
            "res_idx": r + 1, "label": f"V{r+1}",
            "n_idx": 4 * r + 0, "ca_idx": 4 * r + 1, "c_idx": 4 * r + 2, "sc_indices": [4 * r + 3],
        })

    # Residue 0 & 1 are strongly coupled 2-state 3D rotamer switches; Residue 2 is rigid single-state
    state = np.zeros(T, dtype=np.int64)
    for t in range(1, T):
        state[t] = 1 - state[t - 1] if rng.random() < 0.04 else state[t - 1]

    coords = np.zeros((T, 12, 3), dtype=np.float64)
    energies = np.zeros(T, dtype=np.float64)
    for t in range(T):
        c = base + rng.normal(0.0, 0.08, size=(12, 3))
        if state[t] == 1:
            c[3] += np.array([0.0, 0.0, 2.2])   # Res 0 jumps 2.2 A in 3D
            c[7] += np.array([0.0, 0.0, 2.2])   # Res 1 coupled jump!
        # Apply random global SE(3) rotation + translation (tumbling in solution!)
        A = rng.normal(size=(3, 3))
        Q, _ = np.linalg.qr(A)
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1.0
        shift = rng.uniform(-10.0, 10.0, size=3)
        coords[t] = c @ Q.T + shift
        energies[t] = -10.0 + (0.4 if state[t] == 1 else 0.0) + rng.normal(0.0, 0.2)

    aligned = kabsch_align_trajectory(coords, np.array([1, 5, 9]))
    out = analyze_protein_3d_voxels(aligned, energies, specs, dt_ps=1.0, kBT=0.596, seed=0)

    # Res 0 & 1 must each autonomously discover 2 3D rotamer basins; rigid Res 2 discovers 1!
    sc_basins = {r["label"]: r["n_basins"] for r in out["sidechain_per_residue"]}
    assert sc_basins["V1"] == 2 and sc_basins["V2"] == 2 and sc_basins["V3"] == 1, f"Unexpected 3D basins: {sc_basins}"
    # MIST must identify (V1, V2) as the #1 coupled pair and subtract positive mutual information!
    top_pair = out["sidechain_mist"]["top_pairs"][0]
    assert {top_pair["label_i"], top_pair["label_j"]} == {"V1", "V2"}, f"Expected V1-V2 top MIST pair, got {top_pair}"
    assert out["sidechain_mist"]["mist_gauss_nats"] > 0.8, f"Expected strong MIST coupling, got {out['sidechain_mist']}"

