#!/usr/bin/env python3
"""
compositional_physics_observables.py
====================================
Quantitative physical-scale verification and empirical discrimination ledger
accompanying the Lean 4 Compositional Physics Closure trilogy:

  1. StepwiseTimeEvolutionTheory.lean      (a19c26d8)
  2. InformationWindConservationTheory.lean (da67aa8c)
  3. CompositionalPhysicsClosureTheory.lean

Computes exact real-world physical scales (CODATA 2022 SI constants) for the
three decisive empirical observables that separate:
  - Fork A (Quantum coherent composition) vs. Fork B (Classical hidden-state),
  - Quantum-coherent QM-Gravity seam vs. Classical/collapsed gravity seam,
  - Pairwise Born-rule composition vs. F56 3-way hypergraph terms,
  - Radioactive-decay Landauer information wind vs. de Sitter horizon capacity,
  - Cross-representation compression (Delta_L_cross) & Sturmian substring
    collapse for shifted-pi / low-Kolmogorov geometric randomness tests.

Run: python3 adversarial_self_abstractor/proofs/compositional_physics_observables.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

# Exact CODATA 2022 / SI physical constants
HBAR = 1.054571817e-34       # J*s
G_NEWTON = 6.67430e-11       # m^3 kg^-1 s^-2
K_BOLTZMANN = 1.380649e-23   # J/K (exact SI)
C_LIGHT = 299792458.0        # m/s (exact SI)
L_PLANCK = math.sqrt(HBAR * G_NEWTON / (C_LIGHT ** 3))
T_CMB = 2.7255               # K (cosmic microwave background radiation sink)
T_ROOM = 300.0               # K (room-temperature laboratory detector)
H0_SI = 67.4e3 / 3.085677581491367e22  # s^-1 (Planck 2018 Hubble constant)
OMEGA_LAMBDA = 0.685         # Dark energy fraction


def compute_bmv_observables() -> dict:
    """
    Bose-Marletto-Vedral (BMV) tabletop gravity-mediated entanglement witness.
    Two micro-diamonds of mass m in spatial superposition, closest branch
    separation d, free-fall interaction time tau:
      Delta_phi = G * m^2 * tau / (hbar * d)
    Maximal Bell/CHSH witness achievable on the resulting bipartite state:
      S_Q(Delta_phi) = 2 * sqrt(1 + sin^2(Delta_phi / 2))
    Classical / non-entangling gravity seam bound:
      S_C <= 2.0  (det2C = 0 identically)
    """
    m = 1.0e-14        # kg (~10^-14 kg micro-diamond, radius ~0.9 um)
    d = 200.0e-6       # m (200 um closest branch separation, beats Casimir)
    tau = 2.5          # s (free-fall flight time)

    delta_phi = (G_NEWTON * m * m * tau) / (HBAR * d)
    # Concurrence of |++> -> (|00> + |01> + |10> + e^{i*delta_phi}|11>)/2
    concurrence = abs(math.sin(delta_phi / 2.0))
    chsh_quantum = 2.0 * math.sqrt(1.0 + concurrence ** 2)
    chsh_classical_max = 2.0

    # Time needed for exact CZ phase (Delta_phi = pi, maximal Bell state!)
    tau_exact_cz = (math.pi * HBAR * d) / (G_NEWTON * m * m)

    return {
        "mass_kg": m,
        "closest_separation_m": d,
        "flight_time_s": tau,
        "gravitational_entanglement_phase_rad": delta_phi,
        "concurrence": concurrence,
        "chsh_quantum_seam": chsh_quantum,
        "chsh_classical_seam_bound": chsh_classical_max,
        "violates_bell_bound": chsh_quantum > chsh_classical_max,
        "exact_cz_pi_flight_time_s": tau_exact_cz,
    }


def compute_stepwise_leggett_garg() -> dict:
    """
    Exact Leggett-Garg K3 and middle-measurement disturbance Delta comparing:
      - Fork A: exact Z[i] sqrt(NOT) gate U = (1/2)[[1+i, 1-i], [1-i, 1+i]]
      - Fork B: 4-state classical reversible cycle4 (non-invasive readout)
    """
    # Fork A: apply U once -> P(flip) = 0.5; twice uninterrupted -> P(flip) = 1.0
    # Twice with middle measurement -> P(flip) = 0.5
    p_s2_uninterrupted_A = 1.0
    p_s2_measured_A = 0.5
    delta_A = p_s2_uninterrupted_A - p_s2_measured_A

    # Fork B (cycle4, read4 = x >= 2):
    # From x=0 or x=1 (both read4=false), 2 steps ALWAYS flips to true (100%),
    # and reading read4 in the middle does not disturb x!
    p_s2_uninterrupted_B = 1.0
    p_s2_measured_B = 1.0
    delta_B = p_s2_uninterrupted_B - p_s2_measured_B

    # Standard optimal Leggett-Garg K3 = C12 + C23 - C13 for 3 equal steps
    # of rotation angle theta = pi/3 (cos(pi/3) = 0.5, cos(2pi/3) = -0.5):
    theta = math.pi / 3.0
    k3_fork_A = math.cos(theta) + math.cos(theta) - math.cos(2.0 * theta)
    k3_fork_B_bound = 1.0

    return {
        "middle_measurement_drop_fork_A": delta_A,
        "middle_measurement_drop_fork_B": delta_B,
        "leggett_garg_K3_fork_A": k3_fork_A,
        "leggett_garg_K3_fork_B_bound": k3_fork_B_bound,
        "violates_leggett_garg": k3_fork_A > k3_fork_B_bound,
    }


def compute_radioactive_information_wind() -> dict:
    """
    Exact information-wind accounting for a single C-14 decay timestamp
    (half-life 5730 yr) recorded at 1-nanosecond Geiger resolution,
    Landauer outflow heat, and comparison with the de Sitter cosmic horizon
    bit capacity S_dS = A_dS / (4 * l_P^2 * ln 2).
    """
    half_life_s = 5730.0 * 365.25 * 86400.0
    lam = math.log(2.0) / half_life_s
    dt_resolution_s = 1.0e-9  # 1 ns detector clock resolution

    # Differential entropy of Exp(lam) quantized at resolution dt:
    # H_bits = log2(e / (lam * dt))
    timestamp_bits = math.log2(math.e / (lam * dt_resolution_s))

    # Landauer minimum heat dumped to sink per erased decay record:
    e_landauer_room_J = timestamp_bits * K_BOLTZMANN * T_ROOM * math.log(2.0)
    e_landauer_cmb_J = timestamp_bits * K_BOLTZMANN * T_CMB * math.log(2.0)

    # Cosmic de Sitter horizon radius R_dS = c / (H0 * sqrt(Omega_Lambda))
    r_ds = C_LIGHT / (H0_SI * math.sqrt(OMEGA_LAMBDA))
    area_ds = 4.0 * math.pi * (r_ds ** 2)
    s_ds_nats = area_ds / (4.0 * (L_PLANCK ** 2))
    s_ds_bits = s_ds_nats / math.log(2.0)

    return {
        "c14_half_life_s": half_life_s,
        "detector_resolution_s": dt_resolution_s,
        "timestamp_bits_per_decay": timestamp_bits,
        "landauer_outflow_300K_J": e_landauer_room_J,
        "landauer_outflow_CMB_J": e_landauer_cmb_J,
        "de_sitter_horizon_radius_m": r_ds,
        "de_sitter_capacity_bits": s_ds_bits,
        "log10_de_sitter_capacity_bits": math.log10(s_ds_bits),
        "max_independent_c14_timestamps_before_cosmic_saturation": s_ds_bits / timestamp_bits,
    }


def compute_sorkin_triple_slit_check() -> dict:
    """
    Verify Born-rule I3 = 0 identically across complex amplitudes vs. an F56
    3-way hypergraph perturbation delta.
    """
    a, b, c = 1.0 + 0.5j, -0.7 + 1.2j, 0.3 - 0.9j

    def p_born(z: complex) -> float:
        return (z.real ** 2) + (z.imag ** 2)

    i3_born = (
        p_born(a + b + c)
        - p_born(a + b) - p_born(a + c) - p_born(b + c)
        + p_born(a) + p_born(b) + p_born(c) - p_born(0j)
    )
    i2_scale = p_born(a + b) - p_born(a) - p_born(b)

    # Synthetic F56 3-way hyperedge term delta = 1e-4 * Re(a*b*c)
    delta_f56 = 1.0e-4 * (a * b * c).real
    i3_with_f56 = i3_born + delta_f56

    return {
        "i3_born_exact_complex": i3_born,
        "i2_reference": i2_scale,
        "i3_over_i2_born": abs(i3_born) / abs(i2_scale),
        "i3_with_f56_hyperedge": i3_with_f56,
        "lab_upper_bound_sinha_et_al": 1.0e-5,
    }


def _pi_binary_bits(n_bits: int) -> str:
    """Exact binary fractional bits of pi via integer Machin-like arctan series."""
    extra = 64
    scale = 1 << (n_bits + extra)

    def arccot(x: int) -> int:
        x2 = x * x
        term = scale // x
        total = term
        k = 1
        while term > 0:
            term //= x2
            contrib = term // (2 * k + 1)
            if k % 2 == 1:
                total -= contrib
            else:
                total += contrib
            k += 1
        return total

    pi_scaled = 4 * (4 * arccot(5) - arccot(239))
    frac = pi_scaled - (3 << (n_bits + extra))
    bits_int = frac >> extra
    return format(bits_int, f"0{n_bits}b")


def compute_cross_representation_pi_shift_observable() -> dict:
    """
    Observable 5: Cross-Representation Compression Gain (Delta_L_cross)
    & Sturmian Irrational-Rotation Substring Collapse.

    Tests Jussi's hypothesis: a bit stream that looks statistically random in
    discrete base-2 coordinates (e.g., shifted binary digits of pi or a Weyl
    irrational circle shift) collapses to O(1) + log2(offset) bits in the dual
    geometric representation, yielding Delta_L_cross >> 40 bits (Kraft false-
    positive probability <= 2^-40 on genuine quantum randomness).
    """
    # 1. Exact shifted-pi demonstration: extract a 1000-bit stream from unknown
    #    secret offset k0 inside the first 20,000 binary digits of pi.
    n_stream = 1000
    secret_offset = 13729
    pi_bits = _pi_binary_bits(20000)
    observed_stream = pi_bits[secret_offset : secret_offset + n_stream]

    # Discrete-coordinate appearance: frequency & 8-mer diversity
    ones_frac = observed_stream.count("1") / n_stream
    pi_8mers = len({observed_stream[i : i + 8] for i in range(n_stream - 7)})

    # Cross-representation offset recovery using a 64-bit probe window
    recovered_offset = pi_bits.find(observed_stream[:64])
    exact_full_match = (
        recovered_offset >= 0
        and pi_bits[recovered_offset : recovered_offset + n_stream] == observed_stream
    )

    # Full-MDL ledger for Delta_L_cross (paying rule + unknown offset up to 10^12)
    l_rule_bits = 64.0           # short Machin/BBP rule description
    l_offset_bits = math.log2(1e12)  # ~39.86 bits to index any offset < 10^12
    target_significance_bits = 50.0  # Kraft p <= 2^-50 (~8.9e-16)
    min_bits_needed = math.ceil(l_rule_bits + l_offset_bits + target_significance_bits)
    delta_l_cross_on_1000 = n_stream - (l_rule_bits + l_offset_bits)

    # 2. Sturmian irrational circle shift: b_n = 1[{x0 + n * alpha} < alpha]
    alpha = math.sqrt(2.0) - 1.0
    x0 = 0.314159265
    sturmian = "".join(
        "1" if ((x0 + n * alpha) % 1.0) < alpha else "0" for n in range(n_stream)
    )
    sturmian_8mers = len({sturmian[i : i + 8] for i in range(n_stream - 7)})

    # 3. Earth motion / spatial-stride physical scales (Jussi's motion catch!):
    #    Planck 2018 Solar-System velocity relative to CMB rest frame: 369.82 km/s
    v_cmb_m_s = 369820.0
    v_earth_orbit_m_s = 29780.0
    stride_per_1ms_m = v_cmb_m_s * 1.0e-3   # ~369.8 m between 1 ms Geiger clicks!
    stride_per_1ns_m = v_cmb_m_s * 1.0e-9   # ~0.37 mm between 1 ns pulses
    lag_for_1m_aligned_detectors_s = 1.0 / v_cmb_m_s  # ~2.70 us lag along v_CMB

    return {
        "observable_name": "Delta_L_cross (cross-representation MDL gain) & k-mer collapse",
        "stream_length_bits": n_stream,
        "shifted_pi_ones_fraction": ones_frac,
        "shifted_pi_distinct_8mers_of_256": pi_8mers,
        "shifted_pi_secret_offset": secret_offset,
        "shifted_pi_recovered_offset": recovered_offset,
        "shifted_pi_exact_1000bit_prediction": exact_full_match,
        "assumed_rule_cost_bits": l_rule_bits,
        "unknown_offset_cost_bits_up_to_1e12": l_offset_bits,
        "min_stream_bits_for_p_le_2_minus_50": min_bits_needed,
        "delta_L_cross_bits_on_1000bit_pi_stream": delta_l_cross_on_1000,
        "kraft_false_positive_bound_at_50_bits": 2.0 ** (-50),
        "sturmian_sqrt2_distinct_8mers_of_256": sturmian_8mers,
        "sturmian_theoretical_exact_k_plus_1": 9,
        "earth_cmb_velocity_m_s": v_cmb_m_s,
        "earth_orbital_modulation_m_s": v_earth_orbit_m_s,
        "spatial_displacement_per_1ms_m": stride_per_1ms_m,
        "spatial_displacement_per_1ns_m": stride_per_1ns_m,
        "coaligned_1m_detector_lag_s": lag_for_1m_aligned_detectors_s,
        "experimental_confounders_and_remedies": [
            "Ensemble mixing: a macroscopic radioactive lump (~10^22 atoms) mixes unrelated per-atom offsets; test worldline-indexed rules on ONE single trapped ion/qubit interrogated repeatedly along its own proper time.",
            "Spatial stride from Earth motion (~370 km/s vs CMB): consecutive ticks 1 ms apart are ~370 m apart in CMB space, NOT adjacent digits! Test spatial-field rules via co-aligned two-detector time-lag cross-correlation C(dr, dt) at dr = v_CMB * dt (~2.70 us per meter) with annual +/-30 km/s sidereal modulation.",
        ],
        "honest_boundaries": [
            "Positive Delta_L_cross >= 50 bits on held-out quantum data falsifies true randomness (p <= 2^-50).",
            "Null result (Delta_L_cross <= 0) only bounds reachable (rule, offset, stride) tuples within search budget.",
            "On spacelike-separated entangled pairs (CHSH > 2), independent local pi-tapes are ruled out by Bell's theorem.",
        ],
    }


def main() -> None:
    report = {
        "1_bmv_gravity_seam": compute_bmv_observables(),
        "2_stepwise_leggett_garg": compute_stepwise_leggett_garg(),
        "3_radioactive_information_wind": compute_radioactive_information_wind(),
        "4_sorkin_triple_slit_f56": compute_sorkin_triple_slit_check(),
        "5_cross_representation_pi_shift": compute_cross_representation_pi_shift_observable(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
