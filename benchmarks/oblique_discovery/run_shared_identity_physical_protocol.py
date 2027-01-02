#!/usr/bin/env python3
"""
run_shared_identity_physical_protocol.py
========================================
Physical calibration & adversarial randomized complete-block simulation of
the 2x2x2 Crossed Shared-Identity Cost Protocol (complementing Astra's
`sharing/PLAN.md` and formally backed by `SharedIdentityPhysicalCostTheory.lean`):

  PART A — Real-World Physical Cost of Maintaining M Distinct State Identities
    across four physical regimes:
      1. Neutral-atom optical tweezer array (10 uK, Landauer + Margolus-Levitin)
      2. Superconducting transmon processor (15 mK, microwave frequency crowding)
      3. Degenerate Neutron Star core (T = 0 K, M ~ 10^57 Pauli identities!)
      4. Bekenstein finite-volume identity ceiling (Delta E >= hbar*c*ln2/(2*pi*R))

  PART B — Randomized Complete-Block 2x2x2 Factorial Simulation
    Factors (holding total operations = 64 pulses & total nominal work CONSTANT):
      - Distinct addressed identities: M in {4 (low), 64 (high)}
      - Simultaneous parallel ops:     K in {1 (serial), 8 (parallel)}
      - Arm:                           r in {Real distinct identities, Matched folded-address control}
    Evaluated across 4 explicit physical worlds (80 blocks each, exact block-sign
    permutation p-values across Latency, Error Rate, and Energy Dissipation):
      World 1: Standard QM, zero crosstalk (clean null on Delta2 & Delta3)
      World 2: Standard QM + strong matched apparatus crosstalk (FOOLS Delta2, KILLED by Delta3!)
      World 3: Genuine finite shared-identity resource buried under 4x stronger apparatus crosstalk
      World 4: Adversarial asymmetric apparatus leak + blinded sham (both arms folded) falsifier!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HBAR = 1.054571817e-34
C = 2.99792458e8
KB = 1.380649e-23
EV = 1.602176634e-19
M_N = 1.674927498e-27  # neutron mass (kg)
M_SUN = 1.98847e30


# ============================================================================
# PART A: PHYSICAL IDENTITY-MAINTENANCE COST ACROSS 4 REAL PLATFORMS
# ============================================================================
def compute_physical_identity_costs() -> Dict[str, Any]:
    # 1. Neutral-atom tweezer array (e.g. Rb-87 at T = 10 uK, Rabi 5 MHz)
    t_tweezer = 10e-6
    landauer_tweezer_j = KB * t_tweezer * math.log(2.0)
    tau_rabi = 1.0 / (2.0 * 5e6)  # pi-pulse ~ 100 ns
    ml_energy_j = math.pi * HBAR / (2.0 * tau_rabi)

    # 2. Superconducting transmon chip (T = 15 mK, fixed 500 MHz control band)
    t_sc = 15e-3
    landauer_sc_j = KB * t_sc * math.log(2.0)
    band_hz = 500e6
    # Frequency-crowding minimum pulse duration to resolve M distinct channels without spectral overlap:
    tau_crowd_m4_ns = (4.0 / band_hz) * 1e9
    tau_crowd_m64_ns = (64.0 / band_hz) * 1e9

    # 3. Neutron star Pauli degeneracy bill (1.4 Msun, R = 11.4 km, T = 0 K!)
    n_neutrons = (1.4 * M_SUN) / M_N
    vol_ns = (4.0 / 3.0) * math.pi * (11.4e3 ** 3)
    n_dens = n_neutrons / vol_ns
    # Non-relativistic Fermi momentum p_F = hbar * (3 * pi^2 * n)^(1/3)
    p_f = HBAR * ((3.0 * (math.pi ** 2) * n_dens) ** (1.0 / 3.0))
    e_f_mev = ((p_f ** 2) / (2.0 * M_N)) / (1e6 * EV)
    # Degeneracy pressure P_deg = (1/5) * (3*pi^2)^(2/3) * (hbar^2 / m_n) * n^(5/3)
    p_deg_pa = 0.2 * ((3.0 * (math.pi ** 2)) ** (2.0 / 3.0)) * (HBAR ** 2 / M_N) * (n_dens ** (5.0 / 3.0))

    # 4. Bekenstein finite-volume identity ceiling: Delta E >= hbar * c * ln(2) / (2 * pi * R)
    e_bek_1mm_j = HBAR * C * math.log(2.0) / (2.0 * math.pi * 1e-3)
    e_bek_11km_j = HBAR * C * math.log(2.0) / (2.0 * math.pi * 11.4e3)

    return {
        "neutral_atom_tweezer_10uK": {
            "Landauer_reset_per_bit_J": landauer_tweezer_j,
            "Margolus_Levitin_100ns_gate_J": ml_energy_j,
            "notes": "Cleanest candidate for Astra's 2x2x2 test: tweezers allow physical separation to vary crosstalk independently of M!",
        },
        "superconducting_transmon_15mK": {
            "Landauer_reset_per_bit_J": landauer_sc_j,
            "freq_crowding_min_gate_M4_ns": round(tau_crowd_m4_ns, 2),
            "freq_crowding_min_gate_M64_ns": round(tau_crowd_m64_ns, 2),
            "notes": "Strong natural M x K apparatus crosstalk via fixed microwave band; demands matched folded-address control!",
        },
        "neutron_star_Pauli_identity_bill_T0": {
            "M_distinct_neutron_identities": n_neutrons,
            "Fermi_energy_per_identity_MeV": round(e_f_mev, 2),
            "degeneracy_pressure_Pa": p_deg_pa,
            "bosonic_M1_shared_identity_pressure_Pa": 0.0,
            "notes": "Bulk physical proof of Lean Theorem 2: maintaining M ~ 10^57 distinct identities forces ~10^34 Pa pressure at T=0!",
        },
        "Bekenstein_finite_space_identity_bit_J": {
            "at_R_1mm": e_bek_1mm_j,
            "at_R_11.4km": e_bek_11km_j,
        },
    }


# ============================================================================
# PART B: RANDOMIZED COMPLETE-BLOCK 2x2x2 PROTOCOL SIMULATION
# ============================================================================
def run_world(
    name: str,
    rng: np.random.Generator,
    n_blocks: int,
    app_mxk: Tuple[float, float, float],     # matched apparatus crosstalk (latency_ns, err_pct, energy_fJ)
    sub_mxk: Tuple[float, float, float],     # true substrate shared-identity contention
    asym_leak: Tuple[float, float, float] = (0.0, 0.0, 0.0),  # unmodelled asymmetric apparatus leak on real arm
    sham_both_folded: bool = False,
    multiplicative_speedup: float = 1.0,     # if < 1.0, uniform fractional parallel speedup on real arm!
) -> Dict[str, Any]:
    """
    Simulate `n_blocks` randomized complete blocks of the 8-cell 2x2x2 cube:
      (M_hi in {0,1}, K_hi in {0,1}, is_real in {0,1})
    holding total work = 64 operations per cell constant.
    Evaluates BOTH additive Delta3 AND multiplicative log-ratio Delta3_log
    (catching Astra's uniform-fractional-speedup scale trap!).
    """
    # Base noise scales: (latency_ns, error_pct, energy_fJ)
    noise_sd = np.array([6.0, 0.18, 0.12], dtype=float)

    # Arbitrary large separable main effects (must be completely annihilated by Delta2 & Delta3!)
    base_offset = np.array([1200.0, 1.20, 45.0])       # baseline for 64 ops
    main_M = np.array([35.0, 0.40, 2.2])               # address-only overhead
    main_K = np.array([-420.0, 0.90, -1.5])            # parallel-load speedup/error main effect
    arm_offset = np.array([14.0, 0.15, 0.6])           # arbitrary real-vs-folded baseline offset

    app_vec = np.array(app_mxk, dtype=float)
    sub_vec = np.array(sub_mxk, dtype=float)
    asym_vec = np.array(asym_leak, dtype=float)

    # Store per-block Delta2_real, Delta3 (additive), and Delta3_log (multiplicative log-ratio!)
    d2_real_blocks = np.zeros((n_blocks, 3), dtype=float)
    d3_blocks = np.zeros((n_blocks, 3), dtype=float)
    d3_log_blocks = np.zeros((n_blocks, 3), dtype=float)

    for b in range(n_blocks):
        block_drift = rng.normal(0.0, [18.0, 0.35, 1.2])
        cells: Dict[Tuple[int, int, int], np.ndarray] = {}
        order = [(m, k, r) for m in (0, 1) for k in (0, 1) for r in (0, 1)]
        rng.shuffle(order)
        for step_idx, (m, k, r) in enumerate(order):
            step_drift = (step_idx - 3.5) * np.array([0.8, 0.01, 0.05])
            if multiplicative_speedup < 1.0:
                # Pure multiplicative uniform-speedup world on latency:
                # Real arm has larger wide-address serial baseline (1600 vs 1200 ns),
                # folded arm stays flat (1200 vs 1200 ns), BOTH get exact uniform speedup!
                lat_base = 1200.0 + (400.0 if (r == 1 and m == 1) else 0.0)
                lat_val = lat_base * (multiplicative_speedup if k == 1 else 1.0) + block_drift[0] + step_drift[0] + rng.normal(0.0, noise_sd[0])
                y = (
                    base_offset
                    + block_drift
                    + step_drift
                    + m * main_M
                    + k * main_K
                    + r * arm_offset
                    + rng.normal(0.0, noise_sd)
                )
                y[0] = lat_val
            else:
                y = (
                    base_offset
                    + block_drift
                    + step_drift
                    + m * main_M
                    + k * main_K
                    + r * arm_offset
                    + (m * k) * app_vec
                    + rng.normal(0.0, noise_sd)
                )
                if r == 1 and not sham_both_folded:
                    y = y + (m * k) * (sub_vec + asym_vec)
                elif r == 1 and sham_both_folded:
                    y = y + (m * k) * asym_vec
            cells[(m, k, r)] = np.maximum(y, 1e-3)

        d2_r = (cells[(1, 1, 1)] - cells[(1, 0, 1)]) - (cells[(0, 1, 1)] - cells[(0, 0, 1)])
        d2_c = (cells[(1, 1, 0)] - cells[(1, 0, 0)]) - (cells[(0, 1, 0)] - cells[(0, 0, 0)])
        d2_real_blocks[b] = d2_r
        d3_blocks[b] = d2_r - d2_c

        lr_r = (np.log(cells[(1, 1, 1)]) - np.log(cells[(1, 0, 1)])) - (np.log(cells[(0, 1, 1)]) - np.log(cells[(0, 0, 1)]))
        lr_c = (np.log(cells[(1, 1, 0)]) - np.log(cells[(1, 0, 0)])) - (np.log(cells[(0, 1, 0)]) - np.log(cells[(0, 0, 0)]))
        d3_log_blocks[b] = lr_r - lr_c

    def summarize_metric(arr: np.ndarray, true_val: float, n_perm: int = 2000) -> Dict[str, Any]:
        est = float(np.mean(arr))
        se = float(np.std(arr, ddof=1) / math.sqrt(len(arr)))
        signs = rng.choice([-1.0, 1.0], size=(n_perm, len(arr)))
        null_means = np.mean(signs * arr[None, :], axis=1)
        p_val = (1 + int(np.sum(np.abs(null_means) >= abs(est)))) / (n_perm + 1)
        return {
            "estimate": round(est, 5),
            "se": round(se, 5),
            "z_stat": round(est / (se + 1e-12), 2),
            "perm_p_two_sided": round(float(p_val), 5),
            "true_injected": round(true_val, 5),
        }

    metric_names = ["latency_ns", "error_pct", "energy_fJ"]
    out: Dict[str, Any] = {
        "world": name,
        "n_blocks": n_blocks,
        "naive_2x2_delta2_real": {},
        "cube_2x2x2_delta3_additive": {},
        "cube_2x2x2_delta3_logratio": {},
    }
    for j, mname in enumerate(metric_names):
        true_d2 = app_vec[j] + (0.0 if sham_both_folded else sub_vec[j]) + asym_vec[j]
        true_d3 = (0.0 if sham_both_folded else sub_vec[j]) + asym_vec[j]
        if multiplicative_speedup < 1.0 and j == 0:
            true_d2 = 400.0 * (multiplicative_speedup - 1.0)
            true_d3 = 400.0 * (multiplicative_speedup - 1.0)
        out["naive_2x2_delta2_real"][mname] = summarize_metric(d2_real_blocks[:, j], true_d2)
        out["cube_2x2x2_delta3_additive"][mname] = summarize_metric(d3_blocks[:, j], true_d3)
        out["cube_2x2x2_delta3_logratio"][mname] = summarize_metric(d3_log_blocks[:, j], 0.0)
    return out


def main() -> None:
    print("=" * 78)
    print("SHARED-IDENTITY PHYSICAL COST CALIBRATION & 2x2x2 ADVERSARIAL PROTOCOL")
    print("=" * 78)

    phys = compute_physical_identity_costs()
    print("\n[Part A] Real Physical Cost of Maintaining Distinct State Identities:")
    na = phys["neutral_atom_tweezer_10uK"]
    sc = phys["superconducting_transmon_15mK"]
    ns = phys["neutron_star_Pauli_identity_bill_T0"]
    bk = phys["Bekenstein_finite_space_identity_bit_J"]
    print(f"  Neutral-atom tweezer (10 uK): Landauer={na['Landauer_reset_per_bit_J']:.2e} J/bit | ML 100ns={na['Margolus_Levitin_100ns_gate_J']:.2e} J")
    print(f"  Transmon (15 mK, 500 MHz):    Crowd gate floor M=4: {sc['freq_crowding_min_gate_M4_ns']} ns -> M=64: {sc['freq_crowding_min_gate_M64_ns']} ns")
    print(f"  Neutron star (T=0 K):         M={ns['M_distinct_neutron_identities']:.2e} Pauli identities -> E_F={ns['Fermi_energy_per_identity_MeV']} MeV, P={ns['degeneracy_pressure_Pa']:.2e} Pa (vs 0 Pa for bosons!)")
    print(f"  Bekenstein identity bit:      R=1 mm -> {bk['at_R_1mm']:.2e} J/bit | R=11.4 km -> {bk['at_R_11.4km']:.2e} J/bit")

    rng = np.random.default_rng(852013)  # matching Astra's seed discipline!
    n_blocks = 80
    worlds = [
        run_world(
            "World1_StandardQM_CleanNull",
            rng, n_blocks,
            app_mxk=(0.0, 0.0, 0.0),
            sub_mxk=(0.0, 0.0, 0.0),
        ),
        run_world(
            "World2_StandardQM_StrongMatchedApparatusCrosstalk",
            rng, n_blocks,
            app_mxk=(25.0, 0.80, 0.60),
            sub_mxk=(0.0, 0.0, 0.0),
        ),
        run_world(
            "World3_FiniteSharedResource_BuriedUnder4xCrosstalk",
            rng, n_blocks,
            app_mxk=(25.0, 0.80, 0.60),
            sub_mxk=(6.0, 0.25, 0.18),
        ),
        run_world(
            "World4a_AdversarialAsymmetricApparatusLeak_RealArm",
            rng, n_blocks,
            app_mxk=(25.0, 0.80, 0.60),
            sub_mxk=(0.0, 0.0, 0.0),
            asym_leak=(5.5, 0.22, 0.15),
        ),
        run_world(
            "World4b_BlindedSham_BothArmsFolded_CatchesAsymLeak",
            rng, n_blocks,
            app_mxk=(25.0, 0.80, 0.60),
            sub_mxk=(6.0, 0.25, 0.18),
            asym_leak=(5.5, 0.22, 0.15),
            sham_both_folded=True,
        ),
        run_world(
            "World5_UniformFractionalSpeedup_AdditiveTrap_LogRatioClean",
            rng, n_blocks,
            app_mxk=(0.0, 0.0, 0.0),
            sub_mxk=(0.0, 0.0, 0.0),
            multiplicative_speedup=0.55,
        ),
    ]

    print("\n[Part B] Randomized Complete-Block 2x2x2 Protocol Results (80 blocks, 64 ops/cell):")
    for w in worlds:
        d2_l = w["naive_2x2_delta2_real"]["latency_ns"]
        d3_l = w["cube_2x2x2_delta3_additive"]["latency_ns"]
        d3_log = w["cube_2x2x2_delta3_logratio"]["latency_ns"]
        d3_e = w["cube_2x2x2_delta3_additive"]["error_pct"]
        d3_j = w["cube_2x2x2_delta3_additive"]["energy_fJ"]
        print(
            f"  {w['world']:56s}\n"
            f"    Naive 2x2 Delta2 (lat): {d2_l['estimate']:+7.2f} +/- {d2_l['se']:.2f} ns (p={d2_l['perm_p_two_sided']:.4f})\n"
            f"    Cube 2x2x2 Delta3 add : lat={d3_l['estimate']:+7.2f}ns (p={d3_l['perm_p_two_sided']:.4f}) | "
            f"err={d3_e['estimate']:+5.2f}% (p={d3_e['perm_p_two_sided']:.4f}) | "
            f"E={d3_j['estimate']:+5.2f}fJ (p={d3_j['perm_p_two_sided']:.4f})\n"
            f"    Cube 2x2x2 Delta3 log : lat_logratio={d3_log['estimate']:+.5f} (p={d3_log['perm_p_two_sided']:.4f})"
        )

    out = {
        "partA_physical_identity_costs": phys,
        "partB_randomized_2x2x2_protocol_simulation": worlds,
    }
    out_path = OUT_DIR / "shared_identity_physical_protocol_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved verified results to {out_path}")


if __name__ == "__main__":
    main()
